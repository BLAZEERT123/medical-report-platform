"""
Rule-based flagging service.
The LLM never decides what is NORMAL/BORDERLINE/ABNORMAL/CRITICAL.
All decisions are made here using pure Python comparisons against reference ranges.
"""
from __future__ import annotations

import logging
import re
from typing import Optional, Tuple

from backend.models.report import ReportData, TestResult, TestStatus
from backend.services.normalize import match_analyte, to_standard_unit

logger = logging.getLogger(__name__)

# Within what fraction of the boundary do we call something BORDERLINE?
BORDERLINE_MARGIN = 0.10  # 10% of the boundary value (low or high)


def _parse_range(ref_range: str) -> Tuple[Optional[float], Optional[float]]:
    """
    Parse a reference range string into (low, high).
    Handles formats:
      "13-17"            → (13.0, 17.0)
      "13.0 - 17.0"      → (13.0, 17.0)
      "13.0 - 17.0 g/dL" → (13.0, 17.0)  ← units stripped
      "70 to 110"        → (70.0, 110.0)  ← word separator
      "< 100"            → (None, 100.0)
      "<100 mg/dL"       → (None, 100.0)  ← units stripped
      "> 40"             → (40.0, None)
      ">=3.5"            → (3.5, None)
      "0.5-1.5"          → (0.5, 1.5)
    Returns (None, None) if parsing fails.
    """
    if not ref_range:
        return None, None

    # Normalise: strip leading/trailing whitespace, collapse internal spaces
    ref = ref_range.strip()

    # Strip any trailing unit text (e.g. "g/dL", "mg/dL", "mEq/L", "mmol/L", "%", "IU/L")
    # Keep only the leading numeric / operator portion.
    ref = re.sub(r"\s*[A-Za-z%/][A-Za-z%/\d.]*$", "", ref).strip()

    # Drop thousands separators: "1,50,000 - 4,10,000" -> "150000 - 410000"
    ref = re.sub(r"(?<=\d),(?=\d)", "", ref)

    # Normalise all dash variants (en‑dash, em‑dash, figure‑dash, minus sign) → ASCII hyphen
    ref = re.sub(r"[\u2012\u2013\u2014\u2015\u2212]", "-", ref)

    # Bounded range: "13 - 17", "13-17", "70 to 110", "70 TO 110"
    m = re.match(r"^([\d.]+)\s*(?:-|to)\s*([\d.]+)$", ref, re.IGNORECASE)
    if m:
        return float(m.group(1)), float(m.group(2))

    # Upper bound: < or <=
    m = re.match(r"^[<≤]=?\s*([\d.]+)$", ref)
    if m:
        return None, float(m.group(1))

    # Lower bound: > or >=
    m = re.match(r"^[>≥]=?\s*([\d.]+)$", ref)
    if m:
        return float(m.group(1)), None

    logger.debug("Could not parse reference range: '%s'", ref_range)
    return None, None


def _is_critical(test: TestResult, ref_low: Optional[float], ref_high: Optional[float]) -> bool:
    """Check the value against absolute critical limits from the test catalog.

    Two safety rules:
      1. A value inside the lab's own stated range is never CRITICAL —
         the lab's range takes precedence (e.g. paediatric ranges).
      2. Limits are stored in standard units. If we cannot convert the value
         (unknown test or unknown unit) we do NOT apply them — a wrong unit
         would otherwise turn Hb 125 g/L into a false CRITICAL. The lab-range
         flag (ABNORMAL/BORDERLINE) still applies.
    """
    in_low = ref_low is None or test.value >= ref_low
    in_high = ref_high is None or test.value <= ref_high
    if (ref_low is not None or ref_high is not None) and in_low and in_high:
        return False

    analyte = match_analyte(test.name)
    if analyte is None:
        return False
    value_std = to_standard_unit(analyte, test.value, test.unit)
    if value_std is None:
        return False
    if analyte.critical_low is not None and value_std < analyte.critical_low:
        return True
    if analyte.critical_high is not None and value_std > analyte.critical_high:
        return True
    return False


def flag_test(test: TestResult) -> TestResult:
    """
    Assign a TestStatus to a single TestResult based on its reference_range.
    Returns a new TestResult (immutable).

    Borderline logic: a value is BORDERLINE if it is outside the reference range
    but within BORDERLINE_MARGIN (10%) of the nearest boundary value.
    For example, range 13-17 → low=13. Margin = 13 * 10% = 1.3.
    Values in [11.7, 13) are BORDERLINE; values < 11.7 are ABNORMAL.

    Critical logic: absolute critical thresholds only fire when the value is
    ALREADY outside the report's own stated reference range. A value that the
    lab itself considers normal is never flagged as CRITICAL.
    """
    low, high = _parse_range(test.reference_range)

    # Check absolute critical thresholds, passing the report's own range so that
    # values within the lab's stated normal range are never marked CRITICAL.
    if _is_critical(test, low, high):
        return test.model_copy(update={"status": TestStatus.CRITICAL})

    if low is None and high is None:
        # Cannot determine — leave as UNKNOWN
        return test.model_copy(update={"status": TestStatus.UNKNOWN})

    # Determine status: compute margin from the *boundary value* (not range width)
    if low is not None and test.value < low:
        # Below the lower bound — BORDERLINE if within 10% of the low boundary
        margin = low * BORDERLINE_MARGIN
        status = TestStatus.BORDERLINE if test.value >= (low - margin) else TestStatus.ABNORMAL
    elif high is not None and test.value > high:
        # Above the upper bound — BORDERLINE if within 10% of the high boundary
        margin = high * BORDERLINE_MARGIN
        status = TestStatus.BORDERLINE if test.value <= (high + margin) else TestStatus.ABNORMAL
    else:
        status = TestStatus.NORMAL

    return test.model_copy(update={"status": status})


def normalize_test(test: TestResult) -> TestResult:
    """Attach the canonical name and the value in standard units (if known)."""
    analyte = match_analyte(test.name)
    if analyte is None:
        return test
    return test.model_copy(update={
        "canonical_name": analyte.name,
        "value_std": to_standard_unit(analyte, test.value, test.unit),
        "unit_std": analyte.std_unit,
    })


def flag_report(report: ReportData) -> ReportData:
    """Normalize names/units, then flag every test. Returns a new ReportData."""
    flagged_tests = [flag_test(normalize_test(t)) for t in report.tests]
    return report.model_copy(update={"tests": flagged_tests})


def has_critical_values(report: ReportData) -> bool:
    """Return True if any test in the report is flagged CRITICAL."""
    return any(t.status == TestStatus.CRITICAL for t in report.tests)
