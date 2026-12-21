"""
Doctor-visit brief: a one-page summary a patient can take to an appointment.

Split of work:
  * Python assembles every fact — out-of-range results from the latest report
    and the computed trends. These numbers are copied, never generated.
  * The LLM writes only one thing: a short list of questions the patient could
    ask, based strictly on those facts. If the LLM call fails, the brief is
    still returned without questions.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import List

from langchain_core.prompts import ChatPromptTemplate

from backend.services import store_service
from backend.services.llm_factory import get_llm
from backend.services.normalize import fmt_num
from backend.services.trends import compute_trends, trend_sentence

logger = logging.getLogger(__name__)

_FLAGGED = ("CRITICAL", "ABNORMAL", "BORDERLINE")

_QUESTIONS_PROMPT = """\
A patient is preparing for a doctor's visit. Based ONLY on the facts below, write
3 to 5 short questions they could ask their doctor. One question per line, no
numbering, no advice, no diagnosis, no new numbers.

Facts:
{facts}"""


def build_brief(patient_id: int) -> dict:
    patient = store_service.get_patient(patient_id)
    reports = store_service.list_reports(patient_id)
    if not reports:
        return {"patient": patient["name"], "has_data": False, "findings": [], "trends": [],
                "questions": [], "generated_at": _now()}

    dated = [r for r in reports if r["report_date"]] or reports   # unknown dates never count as latest
    latest = max(dated, key=lambda r: (r["report_date"] or "", r["id"]))
    report = store_service.get_report_by_id(latest["id"])
    findings = [
        {"test": t.canonical_name or t.name, "value": t.value, "unit": t.unit,
         "reference_range": t.reference_range, "status": t.status.value,
         "verified": t.verified}
        for t in report.tests if t.status.value in _FLAGGED and t.verified is not False
    ]
    order = {s: i for i, s in enumerate(_FLAGGED)}
    findings.sort(key=lambda f: order[f["status"]])

    trends = [t for t in compute_trends(store_service.get_test_history(patient_id))
              if len(t["points"]) >= 2]

    facts: List[str] = [f"{f['test']}: {fmt_num(f['value'])} {f['unit']} (reference {f['reference_range']}), "
                        f"{f['status']}" for f in findings]
    facts += [trend_sentence(t) for t in trends if t["direction"] != "stable" or t["status_changed"]]

    questions: List[str] = []
    if facts:
        try:
            raw = (ChatPromptTemplate.from_messages([("human", _QUESTIONS_PROMPT)]) | get_llm()) \
                .invoke({"facts": "\n".join(facts)}).content
            questions = [q.strip(" -•*\t") for q in raw.splitlines() if q.strip(" -•*\t")][:5]
        except Exception as exc:
            logger.warning("Brief questions unavailable: %s", exc)

    return {
        "patient": patient["name"],
        "has_data": True,
        "latest_report": {"id": latest["id"], "date": latest["report_date"],
                          "type": latest["report_type"], "lab": latest["lab_name"]},
        "reports_on_file": len(reports),
        "findings": findings,
        "trends": trends,
        "questions": questions,
        "generated_at": _now(),
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
