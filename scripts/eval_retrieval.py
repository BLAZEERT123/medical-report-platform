"""
Retrieval evaluation: dense vs BM25 vs hybrid (RRF).

For every answerable question in eval/dataset/qa_questions.json we know the ONE
chunk that answers it (e.g. "HbA1c row of the 2026-03-14 report", or the
patient's HbA1c trend chunk). We search the patient's index with each method
and record where that gold chunk lands.

Metrics:
  Recall@k — share of questions whose gold chunk is in the top k results
  MRR      — mean of 1/rank of the gold chunk (0 if not in the top 10)

No LLM calls: this isolates the quality of the search step.
Run: python scripts/eval_retrieval.py
"""
from __future__ import annotations

import argparse
import statistics
import time
from collections import defaultdict

import eval_common as ec  # noqa: E402  (sets up paths + isolated index)
from backend.services import retrieval

# (label, search mode, apply query-intent rules)
CONFIGS = [
    ("dense", "dense", False),
    ("bm25", "bm25", False),
    ("hybrid", "hybrid", False),
    ("hybrid+intent", "hybrid", True),
]
MODES = tuple(c[0] for c in CONFIGS)
K_MAX = 10


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="qa_questions.json",
                        help="question file in eval/dataset/ (e.g. qa_heldout.json)")
    args = parser.parse_args()
    gt = ec.load_ground_truth()
    questions = [q for q in ec.load_questions(args.questions) if q["type"] in ("value", "trend")]
    pids = ec.patient_ids(gt)

    print("Building isolated eval index from ground truth...")
    ec.build_eval_index(gt)

    ranks: dict[str, list] = {m: [] for m in MODES}
    by_type: dict[str, dict[str, list]] = defaultdict(lambda: {m: [] for m in MODES})
    latency: dict[str, list] = {m: [] for m in MODES}
    misses: list[dict] = []

    for q in questions:
        gold_date = ec.gold_report_date(q, gt)
        for mode, search_mode, use_intent in CONFIGS:
            t0 = time.perf_counter()
            hits = retrieval.search_reports(q["question"], pids[q["patient_key"]], K_MAX,
                                            search_mode, use_intent=use_intent)
            latency[mode].append((time.perf_counter() - t0) * 1000)
            rank = next((i for i, h in enumerate(hits, 1) if ec.is_gold(h.metadata, q, gold_date)),
                        None)
            ranks[mode].append(rank)
            by_type[q["type"]][mode].append(rank)
            if mode == "hybrid+intent" and (rank is None or rank > 3):
                misses.append({"id": q["id"], "question": q["question"], "rank": rank,
                               "top3": [h.text[:90] for h in hits[:3]]})

    def summarize(rs: list) -> dict:
        n = len(rs)
        return {
            "n": n,
            "recall@1": round(sum(r is not None and r <= 1 for r in rs) / n, 3),
            "recall@3": round(sum(r is not None and r <= 3 for r in rs) / n, 3),
            "recall@5": round(sum(r is not None and r <= 5 for r in rs) / n, 3),
            "mrr": round(sum(1 / r for r in rs if r) / n, 3),
        }

    results = {
        "questions": len(questions),
        "overall": {m: summarize(ranks[m]) for m in MODES},
        "by_question_type": {t: {m: summarize(v[m]) for m in MODES} for t, v in by_type.items()},
        "latency_ms_p50": {m: round(statistics.median(latency[m]), 1) for m in MODES},
        "final_config_misses_outside_top3": misses,
    }
    suffix = "" if args.questions == "qa_questions.json" else "_" + args.questions.split(".")[0]
    path = ec.save_results("retrieval" + suffix, results)

    print(f"\nRetrieval on {len(questions)} answerable questions (patient-scoped search)\n")
    print(f"{'method':<14} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'MRR':>6} {'p50 ms':>8}")
    for m in MODES:
        s = results["overall"][m]
        print(f"{m:<14} {s['recall@1']:>6.1%} {s['recall@3']:>6.1%} {s['recall@5']:>6.1%} "
              f"{s['mrr']:>6.3f} {results['latency_ms_p50'][m]:>8.1f}")
    for t, v in results["by_question_type"].items():
        print(f"\n  {t} questions (n={v['hybrid']['n']}): " + ", ".join(
            f"{m} R@3={v[m]['recall@3']:.1%}" for m in MODES))
    print(f"\nhybrid+intent misses outside top-3: {len(misses)}  ->  details in {path}")


if __name__ == "__main__":
    main()
