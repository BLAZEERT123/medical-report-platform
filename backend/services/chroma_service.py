"""
Chroma vector store — storage side of retrieval.

Two collections:
  * Store A  "report_chunks"     — the patient's own results, ONE CHUNK PER TEST ROW
                                    plus one header chunk per report. Every chunk is
                                    tagged with patient_id so search can be scoped.
  * Store B  "reference_corpus"  — MedlinePlus / WHO / CDC articles, split on
                                    paragraph boundaries.

Only source data is indexed. The LLM-written summary is never indexed, so the
Q&A step can never "cite" text that an LLM made up earlier.
The ranking logic (dense + BM25 + fusion) lives in retrieval.py.
"""
from __future__ import annotations

import logging
import re
import time
from datetime import datetime
from typing import List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from backend.config import get_settings
from backend.models.report import ReportData, TestResult
from backend.services.llm_factory import get_embeddings
from backend.services.normalize import DESCRIPTIONS, fmt_num

logger = logging.getLogger(__name__)
_client: Optional[chromadb.ClientAPI] = None


def _get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=str(get_settings().chroma_path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
    return _client


def get_collection(name: str):
    return _get_client().get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


def report_collection():
    return get_collection(get_settings().report_collection)


def reference_collection():
    return get_collection(get_settings().reference_collection)


def _with_retry(fn, *args, retries: int = 3):
    """Retry embedding calls with exponential backoff (network APIs fail transiently)."""
    for attempt in range(retries):
        try:
            return fn(*args)
        except Exception as exc:
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt
            logger.warning("Embedding failed (%s), retrying in %ds", exc, wait)
            time.sleep(wait)


def embed_texts(texts: List[str]) -> List[List[float]]:
    return _with_retry(get_embeddings().embed_documents, texts)


def embed_query(query: str) -> List[float]:
    return _with_retry(get_embeddings().embed_query, query)


# ── Chunk builders ───────────────────────────────────────────────────────────

def human_date(iso: str) -> str:
    """'2026-03-14' -> '14 March 2026 (2026-03-14)' so "in March 2026" can match."""
    try:
        d = datetime.strptime(iso, "%Y-%m-%d")
        return f"{d.day} {d.strftime('%B %Y')} ({iso})"
    except (TypeError, ValueError):
        return iso or "unknown date"


def row_chunk_text(t: TestResult, report: ReportData) -> str:
    """One self-contained sentence per result, so a single chunk answers
    'what is my X?' without depending on neighbouring rows. The plain-English
    description lets lay questions ("cells that help my blood clot") match."""
    name = t.name if not t.canonical_name or t.canonical_name.lower() == t.name.lower() \
        else f"{t.canonical_name} ({t.name})"
    about = DESCRIPTIONS.get(t.canonical_name or "")
    about = f" [{about}]" if about else ""
    ref = f", reference range {t.reference_range}" if t.reference_range else ""
    return (f"{name}{about}: {fmt_num(t.value)} {t.unit}{ref}. Status: {t.status.value}. "
            f"From {report.report_type.value} report dated {human_date(report.report_date)}"
            f"{', ' + report.lab_name if report.lab_name and report.lab_name != 'Unknown' else ''}.")


def report_header_text(report: ReportData) -> str:
    flagged = [t for t in report.tests if t.status.value in ("BORDERLINE", "ABNORMAL", "CRITICAL")
               and t.verified is not False]
    flagged_txt = ", ".join(f"{t.canonical_name or t.name} ({t.status.value})" for t in flagged)
    return (f"{report.report_type.value} report dated {human_date(report.report_date)}"
            f"{' from ' + report.lab_name if report.lab_name and report.lab_name != 'Unknown' else ''}"
            f"{', ordered by ' + report.doctor if report.doctor and report.doctor != 'Unknown' else ''}. "
            f"{len(report.tests)} tests. "
            f"Out-of-range results: {flagged_txt if flagged else 'none'}.")


def split_paragraphs(text: str, max_chars: int = 900) -> List[str]:
    """Split on blank lines, then pack neighbouring paragraphs up to max_chars.
    Keeps sentences and lists intact instead of cutting every N characters."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[str] = []
    current = ""
    for p in paras:
        while len(p) > max_chars:  # a single huge paragraph: cut at a sentence end
            cut = p.rfind(". ", 0, max_chars)
            cut = cut + 1 if cut > 0 else max_chars
            if current:
                chunks.append(current)
                current = ""
            chunks.append(p[:cut].strip())
            p = p[cut:].strip()
        if current and len(current) + len(p) + 2 > max_chars:
            chunks.append(current)
            current = p
        else:
            current = f"{current}\n\n{p}" if current else p
    if current:
        chunks.append(current)
    return chunks


# ── Indexing ─────────────────────────────────────────────────────────────────

def index_report(report: ReportData, report_id: int, patient_id: int) -> int:
    """Index one header chunk + one chunk per test row into Store A."""
    source = f"Your {report.report_type.value} report ({report.report_date or 'date unknown'})"
    base = {"patient_id": patient_id, "report_id": report_id,
            "report_date": report.report_date or "", "report_month": (report.report_date or "")[:7],
            "report_type": report.report_type.value,
            "source_name": source}
    texts = [report_header_text(report)]
    metas = [{**base, "kind": "header", "test": ""}]
    for t in report.tests:
        if t.verified is False:   # never make an unverified number searchable
            continue
        texts.append(row_chunk_text(t, report))
        metas.append({**base, "kind": "test", "test": t.canonical_name or t.name,
                      "status": t.status.value})
    ids = [f"r{report_id}_{i}" for i in range(len(texts))]
    report_collection().upsert(ids=ids, documents=texts, metadatas=metas,
                               embeddings=embed_texts(texts))
    logger.info("Indexed %d chunks for report %d (patient %d)", len(texts), report_id, patient_id)
    return len(texts)


def delete_report_chunks(report_id: int) -> None:
    report_collection().delete(where={"report_id": report_id})


def index_trends(patient_id: int, sentences: dict[str, str]) -> int:
    """Replace this patient's trend chunks ({test name: sentence}) after each upload."""
    col = report_collection()
    names = list(sentences)
    texts = [sentences[n] for n in names]
    embeddings = embed_texts(texts) if texts else []   # compute BEFORE deleting old chunks
    col.delete(where={"$and": [{"patient_id": patient_id}, {"kind": "trend"}]})
    if not texts:
        return 0
    col.upsert(
        ids=[f"p{patient_id}_trend_{i}" for i in range(len(texts))],
        documents=texts,
        metadatas=[{"patient_id": patient_id, "kind": "trend", "test": n,
                    "source_name": f"Your {n} trend (computed)", "report_id": -1}
                   for n in names],
        embeddings=embeddings,
    )
    return len(texts)


def index_reference_article(text: str, title: str, source_url: str, article_id: str) -> int:
    """Index one reference article into Store B, split on paragraph boundaries."""
    chunks = split_paragraphs(text)
    source = f"MedlinePlus: {title}" if "medlineplus" in source_url else title
    # Prefix each chunk with its title so a chunk still makes sense on its own
    docs = [f"{title}\n{c}" for c in chunks]
    reference_collection().upsert(
        ids=[f"ref_{article_id}_{i}" for i in range(len(docs))],
        documents=docs,
        metadatas=[{"title": title, "source_url": source_url, "article_id": article_id,
                    "source_name": source, "chunk_index": i} for i in range(len(docs))],
        embeddings=embed_texts(docs),
    )
    return len(docs)


def get_store_stats() -> dict:
    return {"report_chunks": report_collection().count(),
            "reference_corpus": reference_collection().count()}
