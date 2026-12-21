"""
Shared helpers for the evaluation scripts.

The evals never touch the app's own database or search index: they build a
separate index under eval/results/ from the ground-truth dataset
(eval/dataset/ground_truth.json, made by scripts/generate_eval_dataset.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "eval" / "dataset"
RESULTS = ROOT / "eval" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# Point the backend at an isolated eval index BEFORE backend.config is imported.
# Assigned unconditionally: the eval deletes and rebuilds collections, so it must
# never point at the app's real index even if the shell exports these variables.
os.environ["CHROMA_PERSIST_DIR"] = str(RESULTS / "chroma")
os.environ["SQLITE_DB_PATH"] = str(RESULTS / "eval.db")
sys.path.insert(0, str(ROOT))

from backend.models.report import ReportData, ReportType, TestResult  # noqa: E402
from backend.services import chroma_service, retrieval  # noqa: E402
from backend.services.flagging_service import flag_report  # noqa: E402
from backend.services.trends import compute_trends, trend_sentence  # noqa: E402


# The question sets were written for this date ("last month" = November 2026).
retrieval._today = lambda: date(2026, 12, 21)


def load_ground_truth() -> list[dict]:
    return json.loads((DATASET / "ground_truth.json").read_text(encoding="utf-8"))


def load_questions(filename: str = "qa_questions.json") -> list[dict]:
    return json.loads((DATASET / filename).read_text(encoding="utf-8"))


def patient_ids(gt: list[dict]) -> dict[str, int]:
    keys = sorted({r["patient_key"] for r in gt})
    return {k: i for i, k in enumerate(keys, start=1)}


def gt_to_report(r: dict) -> ReportData:
    """Ground-truth report -> flagged ReportData (as if extraction were perfect)."""
    report = ReportData(
        patient=r["patient_name_printed"], report_date=r["report_date"],
        report_type=ReportType(r["report_type"]), lab_name=r["lab_name"], doctor=r["doctor"],
        tests=[TestResult(name=t["printed_name"], value=t["value"], unit=t["unit"],
                          reference_range=t["reference_range"], verified=True)
               for t in r["tests"]],
    )
    return flag_report(report)


def history_rows(report_id: int, report: ReportData) -> list[dict]:
    """Same shape as store_service.get_test_history rows."""
    return [dict(report_id=report_id, report_date=report.report_date, test_name=t.name,
                 canonical_name=t.canonical_name, value=t.value, unit=t.unit,
                 value_std=t.value_std, unit_std=t.unit_std, reference_range=t.reference_range,
                 status=t.status.value, verified=t.verified) for t in report.tests]


def build_eval_index(gt: list[dict]) -> dict:
    """Index every ground-truth report (+ computed trends) into the eval collection.
    Returns {report_id(str) -> numeric id} for lookups."""
    client = chroma_service._get_client()
    name = chroma_service.get_settings().report_collection
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)

    pids = patient_ids(gt)
    numeric = {}
    history: dict[int, list[dict]] = {}
    for i, r in enumerate(sorted(gt, key=lambda r: (r["report_date"], r["report_id"])), start=1):
        report = gt_to_report(r)
        pid = pids[r["patient_key"]]
        chroma_service.index_report(report, i, pid)
        history.setdefault(pid, []).extend(history_rows(i, report))
        numeric[r["report_id"]] = i
    for pid, rows in history.items():
        trends = compute_trends(rows)
        chroma_service.index_trends(pid, {t["test"]: trend_sentence(t) for t in trends})
    return numeric


def ensure_reference_index() -> int:
    """(Re)build the eval reference collection from the cached MedlinePlus pages.
    Always rebuilt, so a change in chunking or embedding model can't leave it stale."""
    from scripts.index_reference_corpus import PAGES, fetch
    client = chroma_service._get_client()
    name = chroma_service.get_settings().reference_collection
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    for page_id, path in PAGES:
        doc = fetch(page_id, path, refresh=False)
        if doc and len(doc["text"]) >= 200:
            chroma_service.index_reference_article(doc["text"], doc["title"], doc["url"], page_id)
    return chroma_service.reference_collection().count()


def file_fingerprint(*relative_paths: str) -> str:
    h = hashlib.sha256()
    for rp in relative_paths:
        h.update((ROOT / rp).read_bytes())
    return h.hexdigest()[:16]


def code_fingerprint() -> str:
    """Hash of the backend source + settings. Part of every LLM cache key, so any
    change to prompts, retrieval or parsing forces fresh answers instead of reusing
    results produced by older code."""
    h = hashlib.sha256()
    for path in sorted((ROOT / "backend").rglob("*.py")):
        h.update(path.read_bytes())
    h.update(chroma_service.get_settings().model_dump_json(
        exclude={"gemini_api_key", "openai_api_key", "anthropic_api_key"}).encode())
    return h.hexdigest()[:16]


def gold_report_date(q: dict, gt: list[dict]) -> str | None:
    """For a 'value' question without a date, the gold is the patient's latest
    report that contains that test."""
    if q["gold"].get("report_date"):
        return q["gold"]["report_date"]
    dates = [r["report_date"] for r in gt if r["patient_key"] == q["patient_key"]
             and any(t["canonical_name"] == q["gold"]["canonical_name"] for t in r["tests"])]
    return max(dates) if dates else None


def is_gold(meta: dict, q: dict, gold_date: str | None) -> bool:
    """Does a retrieved chunk's metadata match the question's gold evidence?"""
    name = q["gold"]["canonical_name"]
    if q["type"] == "trend":
        return meta.get("kind") == "trend" and meta.get("test") == name
    return (meta.get("kind") == "test" and meta.get("test") == name
            and meta.get("report_date") == gold_date)


class LLMCache:
    """Disk cache for LLM responses, keyed by (model, input text)."""

    def __init__(self, name: str):
        self.path = RESULTS / f"{name}_cache.json"
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()

    def get(self, key: str):
        return self.data.get(key)

    def put(self, key: str, value) -> None:
        self.data[key] = value
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")


def save_results(name: str, payload: dict) -> Path:
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
