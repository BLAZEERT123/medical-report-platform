"""
Latency Benchmark Script
=========================
Runs 20 vector-search queries against the live ChromaDB stores and
reports p50 / p95 latency per operation.

No LLM calls. Fully offline.

Run (from project root):
    python scripts/eval_latency.py

Output:
    Latency table (p50, p95, mean) for:
      - vector_search_reports
      - vector_search_reference
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# Import services — the @timed decorators will record into the collector
from backend.services.chroma_service import retrieve_from_reports, retrieve_from_reference
from backend.utils.timing import collector

# 20 realistic queries used for latency measurement
BENCHMARK_QUERIES = [
    "What does low hemoglobin mean?",
    "Why is my HbA1c elevated?",
    "Explain high LDL cholesterol",
    "What are normal platelet levels?",
    "Why is creatinine high in kidney disease?",
    "What does eGFR measure?",
    "How is iron deficiency anemia diagnosed?",
    "What causes high WBC count?",
    "Explain borderline glucose results",
    "What is the normal range for potassium?",
    "What does MCHC indicate?",
    "Explain low MCH values",
    "What is microcytic anemia?",
    "Why is sodium important in blood tests?",
    "What does high triglycerides mean?",
    "Explain HbA1c trend over multiple visits",
    "What is a normal fasting glucose level?",
    "How does the liver affect albumin levels?",
    "What is the difference between LDL and HDL?",
    "Why should I monitor my INR levels?",
]


def percentile(data: list[float], p: float) -> float:
    if not data:
        return 0.0
    sorted_data = sorted(data)
    idx = max(0, int(len(sorted_data) * p / 100) - 1)
    return round(sorted_data[idx], 1)


def run_benchmark() -> None:
    print("=" * 65)
    print("  MedIntel — Latency Benchmark")
    print(f"  Queries: {len(BENCHMARK_QUERIES)} | Operations: vector search (reports + reference)")
    print("=" * 65)
    print()

    collector.reset()

    report_times: list[float] = []
    ref_times: list[float] = []

    for i, query in enumerate(BENCHMARK_QUERIES, 1):
        # Time each call manually here too for display
        t0 = time.perf_counter()
        retrieve_from_reports(query, top_k=5)
        report_ms = (time.perf_counter() - t0) * 1000
        report_times.append(report_ms)

        t1 = time.perf_counter()
        retrieve_from_reference(query, top_k=5)
        ref_ms = (time.perf_counter() - t1) * 1000
        ref_times.append(ref_ms)

        print(f"  [{i:02d}/{len(BENCHMARK_QUERIES)}] reports={report_ms:.0f}ms  reference={ref_ms:.0f}ms  — {query[:45]}")

    print()
    print("-" * 65)
    print(f"  {'Operation':<28} {'p50':>8} {'p95':>8} {'mean':>8} {'min':>8} {'max':>8}")
    print(f"  {'-'*28} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")

    def row(label: str, times: list[float]) -> None:
        p50 = percentile(times, 50)
        p95 = percentile(times, 95)
        mean = round(sum(times) / len(times), 1) if times else 0
        mn = round(min(times), 1) if times else 0
        mx = round(max(times), 1) if times else 0
        print(f"  {label:<28} {p50:>7.0f}ms {p95:>7.0f}ms {mean:>7.0f}ms {mn:>7.0f}ms {mx:>7.0f}ms")

    row("vector_search_reports", report_times)
    row("vector_search_reference", ref_times)

    combined = [r + s for r, s in zip(report_times, ref_times)]
    row("combined (reports+ref)", combined)

    p50_rep = percentile(report_times, 50)
    p95_rep = percentile(report_times, 95)
    p50_ref = percentile(ref_times, 50)
    p95_ref = percentile(ref_times, 95)

    print()
    print("  >> Resume bullet:")
    print(f"    Median vector-search latency {p50_rep:.0f}ms (p95 {p95_rep:.0f}ms) for report store,")
    print(f"    {p50_ref:.0f}ms (p95 {p95_ref:.0f}ms) for reference corpus,")
    print(f"    measured across {len(BENCHMARK_QUERIES)} realistic clinical queries")
    print()


if __name__ == "__main__":
    run_benchmark()
