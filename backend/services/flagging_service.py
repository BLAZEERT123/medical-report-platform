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


_NUM = r"-?\d+(?:\.\d+)?"
_RANGE = re.compile(
    rf"(?P<low>{_NUM})\s*(?:-|to)\s*(?P<high>{_NUM})"
    rf"|(?:<=?|≤|upto|up to|less than|below)\s*(?P<max>{_NUM})"
    rf"|(?:>=?|≥|more than|above|greater than)\s*(?P<min>{_NUM})", re.IGNORECASE)
_NORMAL_LABEL = re.compile(r"\b(?:normal|desirable|optimal|reference|sufficien\w+|non[- ]?diabetic)\b", re.I)
_NOT_NORMAL_LABEL = re.compile(r"\b(?:near|above|borderline|high|low|in)\b", re.I)


def parse_range(ref_range: str) -> Tuple[Optional[float], Optional[float]]:
    """
    Parse a reference range string into (low, high), or (None, None).

      "13-17", "M: 13-17", "4.0-11.0 10^3/uL", "1,50,000 - 4,10,000" -> (low, high)
      "< 100", "<=5.7 %", "Upto 40"                                  -> (None, high)
      "> 40", ">=3.5", "more than 60"                                -> (low, None)

    Some reports print several bands: "Desirable <200, Borderline 200-239".
    Then we use the ONE band labelled normal/desirable/..., and if that is not
    clear-cut we return (None, None): no flag is better than a wrong flag.
    """
    if not ref_range:
        return None, None
    ref = re.sub(r"(?<=\d),(?=\d)", "", ref_range)              # 1,50,000 -> 150000
    ref = re.sub(r"[\u2012\u2013\u2014\u2015\u2212]", "-", ref)   # unicode dashes -> "-"

    bands = list(_RANGE.finditer(ref))
    if len(bands) > 1:
        labelled = []
        for i, m in enumerate(bands):
            before = ref[bands[i - 1].end() if i else 0:m.start()]
            label = re.split(r"[,;|\n]", before)[-1]             # text right before this band
            if i == 0 and not label.strip():
                return None, None                                # labels come after the numbers
            if _NORMAL_LABEL.search(label) and not _NOT_NORMAL_LABEL.search(label):
                labelled.append(m)
        bands = labelled
    if len(bands) != 1:
        logger.debug("No single clear reference range in: '%s'", ref_range)
        return None, None

    m = bands[0]
    if m["low"] is not None:
        low, high = float(m["low"]), float(m["high"])
        return (low, high) if low <= high else (None, None)
    if m["max"] is not None:
        return None, float(m["max"])
    return float(m["min"]), None


_parse_range = parse_range   # backwards-compatible name


def _is_critical(test: TestResult, ref_low: Optional[float], ref_high: Optional[float]) -> bool:
    """Check the value against absolute critical limits from the test catalog.

    Safety rules:
      1. A value inside the lab's own stated range is never CRITICAL — the lab's
         range takes precedence (e.g. paediatric ranges). Only applied when the
         range was found in the source text: a misread range must not hide a
         critical value.
      2. Limits are stored in standard units. If we cannot convert the value
         (unknown test/unit) or the report text contradicts the unit, we do
         NOT apply them — a wrong unit would otherwise turn Hb 125 g/L into a
         false CRITICAL. The lab-range flag (ABNORMAL/BORDERLINE) still applies.
    """
    in_low = ref_low is None or test.value >= ref_low
    in_high = ref_high is None or test.value <= ref_high
    has_range = ref_low is not None or ref_high is not None
    if has_range and in_low and in_high and test.range_verified is not False:
        return False

    analyte = match_analyte(test.name)
    if analyte is None or test.unit_verified is False:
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
