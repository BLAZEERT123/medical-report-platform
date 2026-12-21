"""
Source verification of LLM-extracted values.

The LLM reads OCR text and returns numbers. LLMs can misread or invent numbers,
and every later step (flags, trends, answers) trusts them. So after extraction
we check each test against the source text in plain Python.

For every line that names the test, we look at its SEGMENT: the text after the
test's name and before the next test's name on that line (two-column reports
put two tests on one line). If the segment has no numbers at all, the row was
split by OCR and we use the next line instead.

  value verified  the extracted value appears in the segment MORE times than it
                  appears among the reference-range bounds — so an LLM that copied
                  the range bound ("13.0" from "13.0 - 17.0") as the result fails
  range verified  both range bounds appear in the segment
  unit verified   the unit text appears in the segment

How the results are used:
  * unverified value -> shown with a warning, left out of trends and search
  * unverified unit  -> no absolute critical limit is applied (unit may be wrong)
  * unverified range -> the "inside the lab's range is never critical" exemption
                        is not applied (range may be wrong)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from backend.models.report import ReportData, TestResult
from backend.services.flagging_service import parse_range
from backend.services.normalize import CATALOG, Analyte, _clean_name, match_analyte

# A number not preceded by a letter or "^": counts "7.4", "9.2g/dL", "2,50,000";
# skips the 1 in "HbA1c" and the 3 in "10^3"; a number right before "^" is an
# exponent base ("10^3/uL") and is skipped too.
_NUMBER = re.compile(r"(?<![A-Za-z\d.,^])\d[\d,]*(?:\.\d+)?(?![\d^])")


def _numbers_in(text: str) -> List[float]:
    out = []
    for tok in _NUMBER.findall(text):
        try:
            out.append(float(tok.replace(",", "")))  # "2,50,000" and "250,000" -> 250000
        except ValueError:
            continue
    return out


def _flat(text: str) -> str:
    """Lowercase, punctuation -> spaces, SAME LENGTH as the input so match
    positions can be used to slice the original line."""
    return re.sub(r"[^a-z0-9]", " ", text.lower())


def _alias_pattern(alias: str) -> re.Pattern:
    words = alias.split()
    return re.compile(r"(?<![a-z0-9])" + r"\s+".join(map(re.escape, words)) + r"(?![a-z0-9])")


_CATALOG_PATTERNS: List[Tuple[re.Pattern, Analyte]] = sorted(
    ((_alias_pattern(a), an) for an in CATALOG for a in an.aliases),
    key=lambda x: -len(x[0].pattern),
)


@dataclass
class _Mention:
    start: int
    end: int
    analyte: Optional[Analyte]
    ours: bool


def _mentions(line: str, test: TestResult, analyte: Optional[Analyte]) -> List[_Mention]:
    """All test-name mentions on a line; longer names win where they overlap
    ("glycated haemoglobin" beats the "haemoglobin" inside it)."""
    flat = _flat(line)
    found: List[_Mention] = []

    def add(pattern: re.Pattern, an: Optional[Analyte], ours: bool) -> None:
        for m in pattern.finditer(flat):
            if all(m.end() <= f.start or m.start() >= f.end for f in found):
                found.append(_Mention(m.start(), m.end(), an, ours))

    for pattern, an in _CATALOG_PATTERNS:            # longest aliases first
        add(pattern, an, analyte is not None and an is analyte)
    if analyte is None:                              # test not in the catalog: use its own name
        for v in sorted({_clean_name(test.name), _clean_name(test.name.split("(")[0])},
                        key=len, reverse=True):
            if v:
                add(_alias_pattern(v), None, True)
    return sorted(found, key=lambda f: f.start)


def _norm_unit(text: str) -> str:
    """Spelling-insensitive unit text: 'µ'/'μ' -> 'u', '³' -> '3', no spaces or '^'."""
    t = text.lower().replace("µ", "u").replace("μ", "u").replace("³", "3")
    return re.sub(r"[\s^]", "", t)


def check_test(test: TestResult, lines: List[str]) -> Tuple[bool, bool, bool]:
    """Return (value_verified, unit_verified, range_verified) for one test."""
    analyte = match_analyte(test.name)
    low, high = parse_range(test.reference_range)
    bounds = [b for b in (low, high) if b is not None]
    unit = _norm_unit(test.unit)
    same = lambda a, b: abs(a - b) <= 1e-9 * max(1.0, abs(b))  # noqa: E731

    value_ok = unit_ok = range_ok = False
    for i, line in enumerate(lines):
        mentions = _mentions(line, test, analyte)
        for j, m in enumerate(mentions):
            if not m.ours:
                continue
            seg_end = mentions[j + 1].start if j + 1 < len(mentions) else len(line)
            segment = line[m.end:seg_end]
            numbers = _numbers_in(segment)
            if not numbers and j == len(mentions) - 1 and i + 1 < len(lines):
                segment = lines[i + 1]               # row split across two lines
                numbers = _numbers_in(segment)
            hits = sum(same(n, test.value) for n in numbers)
            in_range = sum(same(b, test.value) for b in bounds)
            value_ok |= hits > in_range
            range_ok |= bool(bounds) and all(any(same(n, b) for n in numbers) for b in bounds)
            unit_ok |= bool(unit) and unit in _norm_unit(segment)
    return value_ok, unit_ok or not unit, range_ok   # a unitless test (INR) has nothing to check


def verify_report(report: ReportData, source_text: str) -> ReportData:
    """Set verified / unit_verified / range_verified on every test."""
    lines = [l for l in source_text.splitlines() if l.strip()]
    tests = []
    for t in report.tests:
        v, u, r = check_test(t, lines)
        tests.append(t.model_copy(update={"verified": v, "unit_verified": u, "range_verified": r}))
    return report.model_copy(update={"tests": tests})
