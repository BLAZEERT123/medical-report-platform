"""
Retrieval Precision@5 Evaluation Script
========================================
Measures how many of the top-5 retrieved chunks are actually relevant
for 15 realistic clinical questions.

Relevance is determined by keyword matching — each query has a set of
"must-contain" keywords that a relevant chunk should mention.

Run (from project root):
    python scripts/eval_retrieval.py

Output:
    Per-query breakdown + Average Precision@5 across all 15 queries.
    Suitable for use as a resume metric.

Prerequisites:
    - ChromaDB vector stores must already be indexed
      (run scripts/generate_sample_reports.py and scripts/index_reference_corpus.py first,
       then upload at least one report via the frontend or API).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.services.chroma_service import retrieve_from_reports, retrieve_from_reference

# ── Test queries with relevance keywords ──────────────────────────────────────
# Each entry: (query_text, [keywords — at least one must appear in a chunk for it to count as relevant])
QUERIES: list[tuple[str, list[str]]] = [
    # CBC / anemia queries
    ("What does low hemoglobin mean?",
     ["hemoglobin", "anemia", "hb", "iron", "red blood"]),
    ("Why is my MCV low?",
     ["mcv", "microcytic", "iron", "thalassemia"]),
    ("What causes low platelets?",
     ["platelet", "thrombocytopenia", "plt", "bleeding"]),
    ("What is a normal WBC count?",
     ["wbc", "white blood", "leukocyte", "normal"]),
    ("Explain neutrophils and lymphocytes",
     ["neutrophil", "lymphocyte", "differential", "white blood"]),

    # Metabolic / diabetes queries
    ("What does HbA1c of 8.4% mean?",
     ["hba1c", "glycated", "diabetes", "glucose", "glycemic"]),
    ("What is fasting glucose and what is normal?",
     ["glucose", "fasting", "normal", "mg/dl", "diabetes"]),
    ("Why is my creatinine elevated?",
     ["creatinine", "kidney", "renal", "egfr", "bun"]),
    ("What does eGFR measure?",
     ["egfr", "kidney", "renal", "filtration", "creatinine"]),
    ("What is a normal potassium level?",
     ["potassium", "electrolyte", "normal", "meq"]),

    # Lipid panel queries
    ("What does high LDL cholesterol mean?",
     ["ldl", "cholesterol", "cardiovascular", "statin", "risk"]),
    ("Why is HDL called good cholesterol?",
     ["hdl", "cholesterol", "good", "cardiovascular", "heart"]),
    ("What are normal triglyceride levels?",
     ["triglyceride", "normal", "lipid", "cardiovascular"]),

    # General clinical queries
    ("What is a CRITICAL flag on my report?",
     ["critical", "urgent", "abnormal", "flag", "value"]),
    ("How do I track my HbA1c over time?",
     ["hba1c", "trend", "diabetes", "over time", "glycated"]),
]

TOP_K = 5


def precision_at_k(retrieved_chunks, relevance_keywords: list[str]) -> tuple[float, int, int]:
    """
    Compute precision@k for one query.
    A chunk is relevant if it contains at least one of the relevance keywords (case-insensitive).
    Returns (precision, relevant_count, total_retrieved).
    """
    relevant = 0
    for chunk in retrieved_chunks[:TOP_K]:
        text = chunk.snippet.lower()
        if any(kw.lower() in text for kw in relevance_keywords):
            relevant += 1
    total = min(len(retrieved_chunks), TOP_K)
    if total == 0:
        return 0.0, 0, 0
    return relevant / total, relevant, total


def run_eval() -> None:
    print("=" * 65)
    print(f"  MedIntel — Retrieval Precision@{TOP_K} Evaluation")
    print("  Queries: 15 | Source: ChromaDB (reports + reference)")
    print("=" * 65)

    all_precisions: list[float] = []

    for i, (query, keywords) in enumerate(QUERIES, 1):
        # Retrieve from both stores combined
        report_chunks = retrieve_from_reports(query, top_k=TOP_K)
        ref_chunks = retrieve_from_reference(query, top_k=TOP_K)

        # Merge and take top-K by score
        all_chunks = sorted(
            report_chunks + ref_chunks,
            key=lambda c: c.score,
            reverse=True,
        )[:TOP_K]

        prec, rel, total = precision_at_k(all_chunks, keywords)
        all_precisions.append(prec)

        status = "OK" if prec >= 0.6 else "~" if prec >= 0.4 else "X"
        print(f"  Q{i:02d} [{status}] P@{TOP_K}={prec:.2f} ({rel}/{total} relevant) - {query[:55]}")

    print("-" * 65)
    avg = sum(all_precisions) / len(all_precisions) if all_precisions else 0.0
    print(f"\n  Average Precision@{TOP_K}: {avg * 100:.1f}%  (n={len(QUERIES)} queries)")
    print(f"\n  >> Resume bullet:")
    print(f"    ~{avg * 100:.0f}% precision@5 on {len(QUERIES)} realistic clinical queries")
    print("    across a hybrid RAG system (personal reports + medical references)")
    print()


if __name__ == "__main__":
    run_eval()
