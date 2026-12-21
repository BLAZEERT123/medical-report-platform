"""
Summary service — a plain-language walk-through of one report.

The LLM is only a narrator here. Everything it may say is handed to it:
  * each result with the status Python computed (NORMAL/BORDERLINE/...)
  * what each test measures (the catalog's plain-English description)
It is told not to add causes, conditions, diagnoses or advice. Questions like
"why could this be low?" go through the grounded Q&A instead, where every
statement must cite a MedlinePlus source.

Values that failed source verification are not given to the LLM at all.
"""
from __future__ import annotations

import logging
from typing import List

from langchain_core.prompts import ChatPromptTemplate

from backend.models.report import ReportData, TestResult
from backend.services.llm_factory import get_llm
from backend.services.normalize import DESCRIPTIONS, fmt_num

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You explain a lab report to a patient in plain, calm language.

Use ONLY the facts given. For each result you may say: its name, what the test
measures (from the description given), the value, the reference range, and the
status exactly as given. Mention out-of-range results first, then briefly say
which results were normal.

Do NOT: name possible causes, conditions or diseases; predict anything; suggest
treatment, diet or lifestyle changes; change or recalculate any number; or call
a result more or less serious than its given status.

Write short plain-text paragraphs. No markdown, no headings, no bullet points.
End with: "Please discuss these results with your doctor."
"""

_HUMAN_PROMPT = """\
Patient: {patient}
Report: {report_type}, dated {report_date}

Results (status computed by the lab-range rules):
{results}"""


def _format_results(tests: List[TestResult]) -> str:
    lines = []
    for t in tests:
        name = t.canonical_name or t.name
        about = DESCRIPTIONS.get(t.canonical_name or "", "")
        lines.append(f"- {name}: {fmt_num(t.value)} {t.unit} (reference {t.reference_range or 'not given'})"
                     f" -> {t.status.value}" + (f"; measures: {about}" if about else ""))
    return "\n".join(lines)


def generate_summary(report: ReportData) -> str:
    """Narrate the already-flagged, verified results of one report."""
    tests = [t for t in report.tests if t.verified is not False]
    if not tests:
        return "No results could be confirmed against the report text, so no summary was written."
    prompt = ChatPromptTemplate.from_messages([("system", _SYSTEM_PROMPT), ("human", _HUMAN_PROMPT)])
    response = (prompt | get_llm()).invoke({
        "patient": report.patient,
        "report_type": report.report_type.value,
        "report_date": report.report_date or "unknown date",
        "results": _format_results(tests),
    })
    return response.content.strip()
