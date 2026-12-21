"""
Q&A service — grounded answers over the patient's reports + medical references.

Flow:
  1. Follow-up questions ("and is that bad?") are rewritten into a standalone
     question using the chat history, so retrieval has something to search for.
  2. Hybrid retrieval from Store A (this patient's results) and Store B
     (MedlinePlus / WHO / CDC).
  3. EVIDENCE GATE: if no retrieved chunk is similar enough to the question,
     we abstain without calling the LLM at all.
  4. The LLM sees numbered evidence ([R1].. for report rows, [S1].. for
     references) and must answer only from it, citing ids. If the evidence does
     not contain the answer it must reply NOT_IN_CONTEXT, which we turn into a
     refusal.
  5. Citations are checked in code: ids that were not in the evidence are
     removed and reported. An answer is "grounded" only if it cites at least
     one real evidence chunk AND every number it states appears in the
     evidence it cites.
"""
from __future__ import annotations

import logging
import re
import time
from typing import List, Optional, Tuple

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from backend.config import get_settings
from backend.models.report import QAResponse, RetrievedChunk, SourceCitation
from backend.services import retrieval
from backend.services.llm_factory import get_llm
from backend.services.verification import _NUMBER, _numbers_in

logger = logging.getLogger(__name__)

HISTORY_TURNS = 3          # previous Q&A pairs sent to the LLM
NOT_IN_CONTEXT = "NOT_IN_CONTEXT"
DISCLAIMER = ("This is an educational explanation, not a diagnosis. "
              "Please discuss your results with your doctor.")
REFUSAL = ("I couldn't find information about that in your reports or in the medical "
           "references I have, so I won't guess. Try rephrasing, or ask your doctor.")

_SYSTEM_PROMPT = """\
You help a patient understand their lab results.

Use ONLY the numbered evidence below. Do not use outside knowledge.
- Evidence [R#] comes from the patient's own reports. Evidence [S#] comes from medical references.
- After every sentence that states a fact, cite the evidence id(s) it came from, e.g. [R2] or [S1][S3].
- Quote the patient's values exactly as written in the evidence. Do not calculate new numbers.
- Explain medical terms in plain language. Do not diagnose or recommend treatment.
- If the evidence does not contain the answer, reply with exactly: NOT_IN_CONTEXT
"""

_HUMAN_PROMPT = """\
Evidence:
{evidence}

Question: {question}"""

_REWRITE_PROMPT = """\
Rewrite the follow-up question so it can be understood without the conversation.
Keep it under 30 words. Output only the rewritten question.

Conversation:
{history}

Follow-up question: {question}"""


def _rewrite_query(question: str, history: List) -> Optional[str]:
    """Turn a follow-up into a standalone question (only when there is history)."""
    if not history:
        return None
    lines = [f"{'User' if m.role == 'user' else 'Assistant'}: {m.content[:300]}"
             for m in history[-2 * HISTORY_TURNS:]]
    try:
        out = (ChatPromptTemplate.from_messages([("human", _REWRITE_PROMPT)]) | get_llm()).invoke(
            {"history": "\n".join(lines), "question": question}).content.strip()
        return out if out and out.lower() != question.lower() else None
    except Exception as exc:
        logger.warning("Query rewrite failed (%s); using the original question", exc)
        return None


def _to_chunks(hits: List[retrieval.Hit], prefix: str, source_type: str) -> List[RetrievedChunk]:
    return [
        RetrievedChunk(
            id=f"{prefix}{i}",
            source_type=source_type,
            source_name=h.metadata.get("source_name", "Source"),
            source_url=h.metadata.get("source_url") or None,
            snippet=h.text,
            score=round(h.similarity, 4),
            metadata=h.metadata,
        )
        for i, h in enumerate(hits, start=1)
    ]


def _format_evidence(chunks: List[RetrievedChunk]) -> str:
    return "\n\n".join(f"[{c.id}] ({c.source_name})\n{c.snippet}" for c in chunks)


_CITE_GROUP = re.compile(r"\[\s*([RSrs]\s*\d+(?:\s*[,;]\s*[RSrs]?\s*\d+)*)\s*\]")


def check_citations(answer: str, valid_ids: set[str]) -> Tuple[str, List[str], List[str]]:
    """Normalise citation markers and drop ones that point at nothing.

    Accepts [R1], [r1], [R 1] and [R1, R2]; rewrites them as [R1][R2].
    Returns (cleaned answer, cited valid ids, invalid ids)."""
    valid: List[str] = []
    invalid: List[str] = []

    def fix(m: re.Match) -> str:
        out, prefix = [], "R"
        for part in re.split(r"[,;]", m.group(1)):
            part = part.strip().upper().replace(" ", "")
            if part[0].isdigit():               # "[R1, 2]" -> R2
                part = prefix + part
            prefix = part[0]
            (valid if part in valid_ids else invalid).append(part)
            if part in valid_ids:
                out.append(f"[{part}]")
        return "".join(out)

    answer = _CITE_GROUP.sub(fix, answer)
    return answer, list(dict.fromkeys(valid)), list(dict.fromkeys(invalid))


_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)
_UNIT_NEXT = re.compile(r"\s*(?:%|[a-zµμ]*/|mg\b|pg\b|fl\b)", re.IGNORECASE)


def unsupported_numbers(answer: str, evidence_texts: List[str]) -> List[float]:
    """Numbers stated in the answer that appear in none of the cited evidence.
    A cited answer that still invents a number is not grounded.
    List markers ("1.") and small counts ("2 reports") are not lab values, so
    they are ignored — but "3 mg/dL" is checked."""
    allowed = {round(n, 6) for t in evidence_texts for n in _numbers_in(t)}
    text = _LIST_MARKER.sub("", _CITE_GROUP.sub("", answer))
    bad: List[float] = []
    for m in _NUMBER.finditer(text):
        value = float(m.group().replace(",", ""))
        if value < 10 and "." not in m.group() and not _UNIT_NEXT.match(text, m.end()):
            continue
        if round(value, 6) not in allowed and value not in bad:
            bad.append(value)
    return bad


def _strip_citations(text: str) -> str:
    """Old answers carry [R#] ids from a previous turn's numbering — remove them."""
    return _CITE_GROUP.sub("", text)


def answer_question(question: str, patient_id: int, chat_history: Optional[List] = None,
                    mode: retrieval.Mode = "hybrid") -> QAResponse:
    t0 = time.monotonic()
    settings = get_settings()
    history = (chat_history or [])[-2 * HISTORY_TURNS:]

    rewritten = _rewrite_query(question, history)
    query = rewritten or question

    report_chunks = _to_chunks(
        retrieval.search_reports(query, patient_id, settings.retrieval_top_k, mode), "R", "report")
    reference_chunks = _to_chunks(
        retrieval.search_reference(query, settings.retrieval_top_k, mode), "S", "reference")
    evidence = report_chunks + reference_chunks
    top_similarity = max((c.score for c in evidence), default=0.0)

    def respond(answer: str, refused: bool, cited: List[str] = (), invalid: List[str] = (),
                unsupported: List[float] = ()):
        by_id = {c.id: c for c in evidence}
        citations = [SourceCitation(id=i, title=by_id[i].source_name, url=by_id[i].source_url,
                                    snippet=by_id[i].snippet[:300], score=by_id[i].score,
                                    source_type=by_id[i].source_type) for i in cited]
        return QAResponse(
            question=question, rewritten_query=rewritten,
            report_chunks=report_chunks, reference_chunks=reference_chunks,
            answer=answer, refused=refused,
            grounded=bool(cited) and not refused and not unsupported,
            unsupported_numbers=list(unsupported),
            source_citations=citations, invalid_citations=list(invalid),
            top_similarity=round(top_similarity, 4),
            latency_ms=int((time.monotonic() - t0) * 1000),
        )

    # ── Evidence gate: nothing relevant retrieved -> do not ask the LLM ──────
    if top_similarity < settings.min_evidence_similarity:
        logger.info("Abstaining: top similarity %.3f < %.3f", top_similarity,
                    settings.min_evidence_similarity)
        return respond(REFUSAL, refused=True)

    messages = []
    for m in history:
        messages.append(HumanMessage(m.content) if m.role == "user"
                        else AIMessage(_strip_citations(m.content)))
    prompt = ChatPromptTemplate.from_messages([
        ("system", _SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", _HUMAN_PROMPT),
    ])
    raw = (prompt | get_llm()).invoke({
        "evidence": _format_evidence(evidence), "question": query, "chat_history": messages,
    }).content.strip()

    if NOT_IN_CONTEXT in raw:
        return respond(REFUSAL, refused=True)

    answer, cited, invalid = check_citations(raw, {c.id for c in evidence})
    if invalid:
        logger.warning("Removed citations to evidence that was never retrieved: %s", invalid)
    by_id = {c.id: c for c in evidence}
    unsupported = unsupported_numbers(answer, [by_id[i].snippet for i in cited])
    if unsupported:
        logger.warning("Answer states numbers not found in its cited evidence: %s", unsupported)
    return respond(f"{answer}\n\n{DISCLAIMER}", refused=False, cited=cited, invalid=invalid,
                   unsupported=unsupported)
