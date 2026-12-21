"""
Extraction evaluation: how accurately does upload turn a report into numbers?

Each ground-truth report exists twice:
  * clean digital PDF      -> text comes from pypdf (no OCR)
  * degraded "phone photo" -> text comes from Tesseract OCR
Both go through the real pipeline: text extraction -> LLM structured extraction
-> source verification -> normalization. We then compare with ground truth.

Metrics per variant:
  test recall          ground-truth tests that were extracted at all
  value accuracy       extracted tests whose value exactly matches
  unit / range acc.    printed unit and reference range match (normalized)
  extra tests          extracted tests that are not in the report (hallucinated rows)
  date / type acc.     report date and report type correct
Verification quality (the safety net):
  wrong values caught  wrong extracted values marked verified=False (higher = safer)
  false alarms         correct values marked verified=False (lower = less noise)

LLM outputs are cached in eval/results/extraction_cache.json.
Run: python scripts/eval_extraction.py [--variant pdf|scan|both] [--limit N] [--fresh-photos]
"""
from __future__ import annotations

import argparse
import json
import time

import eval_common as ec  # noqa: E402
from backend.config import get_settings
from backend.models.report import ReportData
from backend.services import extraction_service, ocr_service
from backend.services.flagging_service import flag_report
from backend.services.normalize import _clean_name, clean_unit, match_analyte
from backend.services.verification import verify_report


def _key(name: str) -> str:
    a = match_analyte(name)
    return a.name if a else _clean_name(name)


def _same_value(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-6 * max(1.0, abs(b))


def _norm_range(s: str) -> str:
    return "".join(ch for ch in (s or "").lower().replace("–", "-").replace(",", "")
                   if not ch.isspace())


def extract(path, variant: str, cache: ec.LLMCache) -> tuple[ReportData, float]:
    """Run the real upload pipeline steps on one file (LLM output cached)."""
    data = path.read_bytes()
    ocr = ocr_service.extract_text_from_file(data, path.name)
    # Key on the extraction code + model + text. Verification and flagging run AFTER
    # the cache, so changing them re-scores without new LLM calls.
    key = cache.key(ec.file_fingerprint("backend/services/extraction_service.py",
                                        "backend/services/llm_factory.py",
                                        "backend/models/report.py"),
                    get_settings().llm_model, ocr.text)
    cached = cache.get(key)
    if cached:
        report = ReportData.model_validate(cached)
    else:
        for attempt in range(4):
            try:
                report = extraction_service.extract_structured_data(ocr.text)
                break
            except Exception as exc:
                wait = 20 * (attempt + 1)
                print(f"   LLM error ({str(exc)[:80]}), retrying in {wait}s")
                time.sleep(wait)
        else:
            raise RuntimeError(f"extraction failed for {path.name}")
        cache.put(key, json.loads(report.model_dump_json()))
        time.sleep(2)
    return flag_report(verify_report(report, ocr.text)), ocr.confidence


def make_fresh_photos(gt: list[dict]) -> None:
    """The OCR clean-up was tuned on the dataset's own scans. This makes a second set
    with different tilt, blur, noise and lighting, for an untuned measurement."""
    from scripts.generate_eval_dataset import render_scan
    folder = ec.RESULTS / "fresh_photos"
    folder.mkdir(exist_ok=True)
    for i, r in enumerate(gt):
        path = folder / f"{r['report_id']}.jpg"
        if not path.exists():
            render_scan(ec.DATASET / r["files"]["pdf"], path, 9000 + i,
                        get_settings().poppler_path or None)
        r["files"]["fresh"] = str(path)      # absolute path, so DATASET / path == path


def score(gt: dict, pred: ReportData) -> dict:
    gt_tests = {_key(t["printed_name"]): t for t in gt["tests"]}
    pred_tests = {}
    for t in pred.tests:
        pred_tests.setdefault(_key(t.name), t)

    s = dict(gt_tests=len(gt_tests), found=0, value_ok=0, unit_ok=0, range_ok=0,
             extra=sum(k not in gt_tests for k in pred_tests),
             wrong_values=0, wrong_caught=0, right_values=0, right_flagged_unverified=0,
             date_ok=pred.report_date == gt["report_date"],
             type_ok=pred.report_type.value == gt["report_type"], errors=[])
    for k, g in gt_tests.items():
        p = pred_tests.get(k)
        if p is None:
            s["errors"].append(f"missing {g['printed_name']}")
            continue
        s["found"] += 1
        ok = _same_value(p.value, g["value"])
        s["value_ok"] += ok
        s["unit_ok"] += clean_unit(p.unit) == clean_unit(g["unit"])
        s["range_ok"] += _norm_range(p.reference_range) == _norm_range(g["reference_range"])
        if ok:
            s["right_values"] += 1
            s["right_flagged_unverified"] += p.verified is False
        else:
            s["wrong_values"] += 1
            s["wrong_caught"] += p.verified is False
            s["errors"].append(f"{g['printed_name']}: got {p.value:g}, expected {g['value']:g}"
                               f" (verified={p.verified})")
    return s


def aggregate(scores: list[dict], confidences: list[float]) -> dict:
    tot = lambda k: sum(s[k] for s in scores)  # noqa: E731
    ratio = lambda a, b: round(a / b, 3) if b else None  # noqa: E731
    return {
        "reports": len(scores),
        "gt_tests": tot("gt_tests"),
        "test_recall": ratio(tot("found"), tot("gt_tests")),
        "value_accuracy": ratio(tot("value_ok"), tot("found")),
        "end_to_end_value_accuracy": ratio(tot("value_ok"), tot("gt_tests")),
        "unit_accuracy": ratio(tot("unit_ok"), tot("found")),
        "range_accuracy": ratio(tot("range_ok"), tot("found")),
        "extra_tests": tot("extra"),
        "date_accuracy": ratio(sum(s["date_ok"] for s in scores), len(scores)),
        "type_accuracy": ratio(sum(s["type_ok"] for s in scores), len(scores)),
        "wrong_values": tot("wrong_values"),
        "wrong_values_caught_by_verification": ratio(tot("wrong_caught"), tot("wrong_values")),
        "correct_values_flagged_unverified": ratio(tot("right_flagged_unverified"),
                                                    tot("right_values")),
        "mean_ocr_confidence": round(sum(confidences) / len(confidences), 1) if confidences else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["pdf", "scan", "both"], default="both")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--fresh-photos", action="store_true",
                        help="re-degrade every PDF with new random seeds (photos never used for tuning)")
    args = parser.parse_args()

    gt = ec.load_ground_truth()[: args.limit or None]
    variants = ["pdf", "scan"] if args.variant == "both" else [args.variant]
    if args.fresh_photos:
        variants = ["fresh"]
        make_fresh_photos(gt)
    cache = ec.LLMCache("extraction")
    results, details = {}, {}

    for v in variants:
        scores, confs = [], []
        print(f"\n[{v}] {len(gt)} reports")
        for i, r in enumerate(gt, 1):
            path = ec.DATASET / r["files"][v]
            pred, conf = extract(path, v, cache)
            s = score(r, pred)
            scores.append(s)
            confs.append(conf)
            details[f"{r['report_id']}:{v}"] = s["errors"]
            if i % 5 == 0:
                print(f"  {i}/{len(gt)}")
        results[v] = aggregate(scores, confs)

    path = ec.save_results("extraction_fresh_photos" if args.fresh_photos else "extraction", {"model": get_settings().llm_model,
                                          "results": results, "errors": details})
    print(f"\n{'metric':<40}" + "".join(f"{v:>12}" for v in variants))
    for metric in results[variants[0]]:
        cells = []
        for v in variants:
            val = results[v][metric]
            cells.append(f"{val:>12.1%}" if isinstance(val, float) and val <= 1 and "confidence" not in metric
                         else f"{val!s:>12}")
        print(f"{metric:<40}" + "".join(cells))
    print(f"\nPer-report errors: {path}")


if __name__ == "__main__":
    main()
