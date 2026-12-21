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

import logging
import re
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


@timed("search_reports")
def search_reports(query: str, patient_id: int, top_k: int = 5, mode: Mode = "hybrid") -> List[Hit]:
    """Search only this patient's report chunks."""
    return search(chroma_service.report_collection(), query, top_k, mode,
                  where={"patient_id": patient_id})


@timed("search_reference")
def search_reference(query: str, top_k: int = 5, mode: Mode = "hybrid") -> List[Hit]:
    return search(chroma_service.reference_collection(), query, top_k, mode)
