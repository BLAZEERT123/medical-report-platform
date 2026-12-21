"""
End-to-end Q&A evaluation: grounded answers and abstention.

Part 1 — Evidence-gate sweep (no LLM): for each question, the best similarity
between the question and any retrieved chunk. For a range of thresholds we
measure how many answerable questions would pass the gate and how many
unanswerable ones would be blocked. This is how min_evidence_similarity in
backend/config.py was chosen.

Part 2 — Full pipeline (LLM): every question goes through qa_service exactly as
the API runs it. Scored automatically:
  answerable:   answered (not refused), grounded (>=1 valid citation),
                cited the gold chunk, and quoted the correct value
  unanswerable: refused
  all:          citations to evidence that was never retrieved (should be 0)

LLM responses are cached in eval/results/qa_cache.json so re-runs are free.
Run: python scripts/eval_qa.py [--limit N]
"""
from __future__ import annotations

import argparse
import time

import eval_common as ec  # noqa: E402
from backend.config import get_settings
from backend.services import qa_service, retrieval
from backend.services.verification import _numbers_in

THRESHOLDS = [round(0.05 * i, 2) for i in range(2, 13)]   # 0.10 .. 0.60


def top_similarity(question: str, pid: int, k: int) -> float:
    hits = retrieval.search_reports(question, pid, k) + retrieval.search_reference(question, k)
    return max((h.similarity for h in hits), default=0.0)


def gold_values(q: dict, gt: list[dict]) -> list[float]:
    """Numbers a correct answer must contain (as printed on the gold report)."""
    name = q["gold"]["canonical_name"]
    rows = sorted(((r["report_date"], t["value"]) for r in gt if r["patient_key"] == q["patient_key"]
                   for t in r["tests"] if t["canonical_name"] == name))
    if q["type"] == "trend":
        return [rows[-1][1]] if rows else []           # at least the latest value
    date = ec.gold_report_date(q, gt)
    return [v for d, v in rows if d == date]


def ask(q: dict, pid: int, cache: ec.LLMCache) -> dict:
    s = get_settings()
    key = cache.key(ec.code_fingerprint(), s.llm_model, str(pid), q["question"])
    hit = cache.get(key)
    if hit:
        return hit
    for attempt in range(4):
        try:
            resp = qa_service.answer_question(q["question"], pid).model_dump()
            cache.put(key, resp)
            time.sleep(2)   # stay under free-tier rate limits
            return resp
        except Exception as exc:
            wait = 20 * (attempt + 1)
            print(f"   LLM error ({str(exc)[:80]}), retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Q&A failed for {q['id']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions")
    parser.add_argument("--questions", default="qa_questions.json",
                        help="question file in eval/dataset/ (e.g. qa_heldout.json)")
    parser.add_argument("--sweep-only", action="store_true", help="only Part 1 (no LLM calls)")
    args = parser.parse_args()

    gt = ec.load_ground_truth()
    questions = ec.load_questions(args.questions)[: args.limit or None]
    pids = ec.patient_ids(gt)
    k = get_settings().retrieval_top_k

    print("Building isolated eval index...")
    ec.build_eval_index(gt)
    print(f"Reference chunks: {ec.ensure_reference_index()}")

    # ── Part 1: gate sweep ───────────────────────────────────────────────────
    sims = [(q, top_similarity(q["question"], pids[q["patient_key"]], k)) for q in questions]
    ans = [s for q, s in sims if q["type"] != "unanswerable"]
    una = [s for q, s in sims if q["type"] == "unanswerable"]
    sweep = []
    for t in THRESHOLDS:
        sweep.append({"threshold": t,
                      "answerable_passed": round(sum(s >= t for s in ans) / max(len(ans), 1), 3),
                      "unanswerable_blocked": round(sum(s < t for s in una) / max(len(una), 1), 3)})
    print("\nEvidence-gate sweep (no LLM)")
    print(f"{'threshold':>9} {'answerable passed':>18} {'unanswerable blocked':>21}")
    for row in sweep:
        mark = "  <- configured" if abs(row["threshold"] - get_settings().min_evidence_similarity) < 1e-9 else ""
        print(f"{row['threshold']:>9.2f} {row['answerable_passed']:>18.1%} "
              f"{row['unanswerable_blocked']:>21.1%}{mark}")

    if args.sweep_only:
        return

    # ── Part 2: full pipeline ────────────────────────────────────────────────
    cache = ec.LLMCache("qa")
    rows = []
    print(f"\nRunning {len(questions)} questions through the full Q&A pipeline...")
    for i, q in enumerate(questions, 1):
        pid = pids[q["patient_key"]]
        r = ask(q, pid, cache)
        row = {"id": q["id"], "type": q["type"], "question": q["question"],
               "refused": r["refused"], "grounded": r["grounded"],
               "invalid_citations": len(r["invalid_citations"]),
               "top_similarity": r["top_similarity"], "answer": r["answer"]}
        if q["type"] != "unanswerable":
            gold_date = ec.gold_report_date(q, gt)
            evidence = {c["id"]: c for c in r["report_chunks"]}
            cited = [c["id"] for c in r["source_citations"]]
            row["cited_gold"] = any(cid in evidence and ec.is_gold(evidence[cid]["metadata"], q, gold_date)
                                    for cid in cited)
            nums = _numbers_in(r["answer"])
            row["value_correct"] = (not r["refused"]) and all(
                any(abs(n - v) <= 1e-6 * max(1, abs(v)) for n in nums) for v in gold_values(q, gt))
        rows.append(row)
        if i % 10 == 0:
            print(f"  {i}/{len(questions)}")

    A = [r for r in rows if r["type"] != "unanswerable"]
    U = [r for r in rows if r["type"] == "unanswerable"]
    pct = lambda xs: round(sum(xs) / len(xs), 3) if xs else None  # noqa: E731
    summary = {
        "model": get_settings().llm_model,
        "gate_threshold": get_settings().min_evidence_similarity,
        "answerable": {
            "n": len(A),
            "answered": pct([not r["refused"] for r in A]),
            "grounded": pct([r["grounded"] for r in A]),
            "cited_gold_evidence": pct([r["cited_gold"] for r in A]),
            "correct_value_in_answer": pct([r["value_correct"] for r in A]),
        },
        "unanswerable": {"n": len(U), "refused": pct([r["refused"] for r in U])},
        "invalid_citations_total": sum(r["invalid_citations"] for r in rows),
    }
    suffix = "" if args.questions == "qa_questions.json" else "_" + args.questions.split(".")[0]
    path = ec.save_results("qa" + suffix, {"summary": summary, "gate_sweep": sweep, "rows": rows})

    a, u = summary["answerable"], summary["unanswerable"]
    print(f"\nAnswerable questions (n={a['n']}): answered {a['answered']:.1%}, grounded "
          f"{a['grounded']:.1%}, cited gold evidence {a['cited_gold_evidence']:.1%}, "
          f"correct value quoted {a['correct_value_in_answer']:.1%}")
    if u["n"]:
        print(f"Unanswerable questions (n={u['n']}): refused {u['refused']:.1%}")
    print(f"Citations to never-retrieved evidence: {summary['invalid_citations_total']}")
    print(f"Details: {path}")


if __name__ == "__main__":
    main()
