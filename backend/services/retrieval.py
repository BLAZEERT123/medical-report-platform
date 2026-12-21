"""
Hybrid retrieval: dense vectors + BM25 keywords, merged with Reciprocal Rank Fusion.

Why both?
  * Dense (embedding) search understands meaning: "sugar levels" ~ "glucose".
  * BM25 (keyword) search nails exact tokens that embeddings blur: "HbA1c",
    "MCHC", "SGPT", "TSH".
Each method returns a ranked list; RRF merges them using only the RANKS
(score = sum of 1 / (60 + rank)), so we never have to compare a cosine
similarity with a BM25 score — they live on different scales.

The result also carries each chunk's cosine similarity to the question.
The Q&A step uses the best similarity to decide whether there is enough
evidence to answer at all (abstention).
"""
from __future__ import annotations

import calendar
import logging
import re
from datetime import date
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional

import numpy as np
from rank_bm25 import BM25Okapi

from backend.services import chroma_service
from backend.utils.timing import timed

logger = logging.getLogger(__name__)

Mode = Literal["dense", "bm25", "hybrid"]
RRF_K = 60            # standard constant from the original RRF paper
CANDIDATES = 20       # how many results each method contributes before fusion

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "my", "me", "i", "it", "its", "of",
    "to", "in", "on", "for", "and", "or", "what", "which", "how", "why", "when", "does",
    "do", "did", "should", "can", "this", "that", "with", "about", "your", "you", "from",
}


@dataclass
class Hit:
    id: str
    text: str
    metadata: dict
    similarity: float   # cosine similarity to the query (0..1), for the evidence gate
    score: float        # fused rank score (only meaningful for ordering)


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokens; keeps lab codes like 'hba1c' intact."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


def rrf_fuse(rankings: List[List[str]], k: int = RRF_K) -> Dict[str, float]:
    """Reciprocal Rank Fusion: each list votes 1/(k + rank) for its items."""
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def _cosine(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
    d = doc_vecs / (np.linalg.norm(doc_vecs, axis=1, keepdims=True) + 1e-12)
    return d @ q


def search(collection, query: str, top_k: int = 5, mode: Mode = "hybrid",
           where: Optional[dict] = None) -> List[Hit]:
    """Rank the chunks of one collection (optionally filtered, e.g. by patient)."""
    total = collection.count()
    if total == 0:
        return []
    query_vec = chroma_service.embed_query(query)
    rankings: List[List[str]] = []
    texts: Dict[str, str] = {}
    metas: Dict[str, dict] = {}

    # ── Dense: Chroma's HNSW index, filtered by metadata ─────────────────────
    if mode in ("dense", "hybrid"):
        res = collection.query(query_embeddings=[query_vec], n_results=min(CANDIDATES, total),
                               where=where, include=["documents", "metadatas"])
        rankings.append(res["ids"][0])
        texts.update(zip(res["ids"][0], res["documents"][0]))
        metas.update(zip(res["ids"][0], res["metadatas"][0]))

    # ── BM25: keyword scores over the same filtered chunk set ────────────────
    # BM25 needs every candidate document to compute term rarity (IDF); with a few
    # hundred chunks per patient this is fast. At large scale you would use a
    # dedicated keyword index (e.g. Elasticsearch) instead.
    if mode in ("bm25", "hybrid"):
        q_tokens = tokenize(query)
        data = collection.get(where=where, include=["documents", "metadatas"])
        if q_tokens and data["ids"]:
            bm_scores = BM25Okapi([tokenize(d) for d in data["documents"]]).get_scores(q_tokens)
            order = [i for i in np.argsort(-bm_scores)[:CANDIDATES] if bm_scores[i] > 0]
            rankings.append([data["ids"][i] for i in order])
            texts.update(zip(data["ids"], data["documents"]))
            metas.update(zip(data["ids"], data["metadatas"]))

    fused = rrf_fuse(rankings)
    best = sorted(fused, key=fused.get, reverse=True)[:top_k]
    if not best:
        return []

    # Cosine similarity of each final hit to the question (used by the evidence gate)
    vecs = collection.get(ids=best, include=["embeddings"])
    by_id = dict(zip(vecs["ids"], vecs["embeddings"]))
    sims = _cosine(np.asarray(query_vec, dtype=np.float32),
                   np.asarray([by_id[d] for d in best], dtype=np.float32))
    return [Hit(id=d, text=texts[d], metadata=metas[d], similarity=float(s), score=fused[d])
            for d, s in zip(best, sims)]


# ── Query intent ─────────────────────────────────────────────────────────────
# Similarity search cannot understand time: "most recent" is not a meaning that
# embeddings or keywords capture, and chunks of the same test from different
# dates look almost identical. So we read three simple intents from the question
# and apply them as metadata filters / re-ordering rules on top of the search.

_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTHS.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})
_MONTHS["sept"] = 9
_MONTH_NAMES = "|".join(sorted(_MONTHS, key=len, reverse=True))
_MONTH_YEAR = re.compile(rf"\b({_MONTH_NAMES})\.?,?\s+(\d{{4}})\b")
# A month WITHOUT a year needs "in/from/of/during" before it, so "may" the verb is ignored
_MONTH_ONLY = re.compile(rf"\b(?:in|from|of|during)\s+({_MONTH_NAMES})\b(?!\.?,?\s+\d{{4}})")
_RELATIVE_MONTH = re.compile(r"\b(this|last|previous)\s+month\b")
# "last" means latest, except in time spans ("last year", "last 3 months", "last 3 reports")
_LATEST = re.compile(r"\b(latest|most recent|recent|current|currently|now|newest|"
                     r"last(?!\s+(?:\d+|few|couple|weeks?|months?|years?)\b))\b")
_TREND = re.compile(r"\b(trend|trends|over time|change|changed|changing|rising|risen|falling|"
                    r"increas\w*|decreas\w*|better or worse|improv\w*|worsen\w*|progress\w*|"
                    r"history|across|compared?|comparison|than before|previous|earlier|"
                    r"up or down|go(?:ne|ing)? (?:up|down)|come down)\b")


@dataclass
class Intent:
    month: Optional[str] = None   # "2026-03" when the question points at one month
    latest: bool = False          # "latest", "most recent", "now", ...
    trend: bool = False           # "over time", "rising", "compared to before", ...


def _today() -> date:
    """Separate function so the evals can fix "today" and stay reproducible."""
    return date.today()


def _shift_month(d: date, back: int) -> str:
    y, m = divmod(d.year * 12 + d.month - 1 - back, 12)
    return f"{y}-{m + 1:02d}"


def parse_intent(query: str, today: Optional[date] = None) -> Intent:
    q = query.lower()
    today = today or _today()
    month = None
    if m := _MONTH_YEAR.search(q):
        month = f"{m.group(2)}-{_MONTHS[m.group(1)]:02d}"
    elif m := _RELATIVE_MONTH.search(q):
        month = _shift_month(today, 0 if m.group(1) == "this" else 1)
    elif m := _MONTH_ONLY.search(q):
        mon = _MONTHS[m.group(1)]
        if re.search(r"\blast year\b", q):
            year = today.year - 1
        elif re.search(r"\bthis year\b", q):
            year = today.year
        else:                                 # most recent past occurrence of that month
            year = today.year if mon <= today.month else today.year - 1
        month = f"{year}-{mon:02d}"
    return Intent(month=month, latest=bool(_LATEST.search(q)), trend=bool(_TREND.search(q)))


def _use_newest_rows(hits: List[Hit], collection, patient_id: int) -> List[Hit]:
    """For "latest" questions: replace every retrieved test row with the patient's
    actual newest row for that test. We look the newest one up directly, because with
    many reports it may not be among the search results — and presenting an older
    value as the latest would be a wrong answer, not just a weaker one."""
    rows = collection.get(where={"$and": [{"patient_id": patient_id}, {"kind": "test"}]},
                          include=["documents", "metadatas"])
    newest: Dict[str, tuple] = {}
    for doc_id, text, meta in zip(rows["ids"], rows["documents"], rows["metadatas"]):
        key = (meta.get("report_date", ""), meta.get("report_id", 0))
        if meta["test"] not in newest or key > newest[meta["test"]][0]:
            newest[meta["test"]] = (key, doc_id, text, meta)

    result: List[Hit] = []
    seen = set()
    for h in hits:
        if h.metadata.get("kind") == "test":
            test = h.metadata["test"]
            if test in seen:
                continue
            seen.add(test)
            _, doc_id, text, meta = newest[test]
            h = Hit(id=doc_id, text=text, metadata=meta, similarity=h.similarity, score=h.score)
        result.append(h)
    return result


@timed("search_reports")
def search_reports(query: str, patient_id: int, top_k: int = 5, mode: Mode = "hybrid",
                   use_intent: bool = True) -> List[Hit]:
    """Search only this patient's report chunks, then apply time/trend intent."""
    col = chroma_service.report_collection()
    patient = {"patient_id": patient_id}
    if not use_intent:
        return search(col, query, top_k, mode, where=patient)

    intent = parse_intent(query)
    pool = max(top_k * 3, 15)   # over-fetch so the rules below have candidates to work with
    hits: List[Hit] = []
    # A month filter only makes sense for a question about that one month — not for
    # "March vs now" comparisons or trend questions, which need every report.
    if intent.month and not intent.latest and not intent.trend:
        hits = search(col, query, pool, mode,
                      where={"$and": [patient, {"report_month": intent.month}]})
    if not hits:
        hits = search(col, query, pool, mode, where=patient)
    if intent.latest and not intent.month:
        hits = _use_newest_rows(hits, col, patient_id)
    if intent.trend:            # computed trend facts first (stable sort keeps search order)
        hits = sorted(hits, key=lambda h: h.metadata.get("kind") != "trend")
    return hits[:top_k]


@timed("search_reference")
def search_reference(query: str, top_k: int = 5, mode: Mode = "hybrid") -> List[Hit]:
    return search(chroma_service.reference_collection(), query, top_k, mode)
