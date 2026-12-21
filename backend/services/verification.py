"""
Source verification of LLM-extracted values.

The LLM reads OCR text and returns numbers. LLMs can misread or invent numbers,
and every later step (flags, trends, answers) trusts them. So after extraction
we check each test against the source text in plain Python.

For every line that names the test, we look at its SEGMENT: the text after the
test's name and before the next test's name on that line (two-column reports
put two tests on one line). If the name's line has no numbers, the row is spread
over several lines (some PDFs put every cell on its own line), so we read on for
up to 4 lines, stopping at the next test's name.

  value verified  the extracted value appears in the segment MORE times than it
                  appears among the printed range bounds — so an LLM that copied
                  the range bound ("13.0" from "13.0 - 17.0") as the result fails
  range verified  both range bounds appear in the segment
  unit            compared by MEANING, not spelling ("mmol/L" = "mEq/L" for
                  potassium). True = matches the paper. If the paper prints a
                  different known unit, the paper wins and the unit is corrected.
                  None = no recognisable unit printed there, nothing to compare.

How the results are used:
  * unverified value -> shown with a warning, left out of trends and search
  * contradicted unit that cannot be corrected (False) -> no critical limit applied
  * unverified range -> the "inside the lab's range is never critical" exemption
                        is not applied (range may be wrong)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from backend.models.report import ReportData, TestResult
from backend.services.flagging_service import parse_range
from backend.services.normalize import CATALOG, Analyte, _clean_name, clean_unit, match_analyte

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


# Different tests whose names contain a catalog name. Listed so that a VLDL row
# can never verify a Total Cholesterol value.
_LOOKALIKES = [_alias_pattern(a) for a in (
    "non hdl cholesterol", "vldl cholesterol", "non hdl", "vldl", "indirect bilirubin",
    "bilirubin indirect", "direct bilirubin", "bilirubin direct")]


@dataclass
class _Mention:
    start: int
    end: int
    analyte: Optional[Analyte]
    ours: bool


def _own_patterns(name: str) -> List[re.Pattern]:
    """Patterns for a test's name exactly as extracted, with and without its brackets."""
    names = {_clean_name(name), _clean_name(name.split("(")[0])} - {""}
    return [_alias_pattern(n) for n in sorted(names, key=len, reverse=True)]


def _mentions(line: str, test: TestResult, analyte: Optional[Analyte],
              other_names: List[str]) -> List[_Mention]:
    """All test-name mentions on a line; earlier/longer names win where they overlap
    ("glycated haemoglobin" beats the "haemoglobin" inside it)."""
    flat = _flat(line)
    found: List[_Mention] = []

    def add(pattern: re.Pattern, an: Optional[Analyte], ours: bool) -> None:
        for m in pattern.finditer(flat):
            if m.end() - m.start() <= 2 and line[m.end():].lstrip().startswith("/"):
                continue                             # the K in "K/uL" is a unit, not potassium
            if all(m.end() <= f.start or m.start() >= f.end for f in found):
                found.append(_Mention(m.start(), m.end(), an, ours))

    # Names from this report first, longest first, then the general catalog
    named = [(p, True) for p in _own_patterns(test.name)]
    named += [(p, False) for n in other_names for p in _own_patterns(n)]
    for pattern, ours in sorted(named, key=lambda x: (-len(x[0].pattern), not x[1])):
        add(pattern, None, ours)
    for pattern in _LOOKALIKES:
        add(pattern, None, False)
    for pattern, an in _CATALOG_PATTERNS:            # longest aliases first
        add(pattern, an, analyte is not None and an is analyte)
    return sorted(found, key=lambda f: f.start)


def _printed_units(segment: str) -> List[str]:
    """Unit-like words in a segment, as printed: "9.2g/dL 13-17" -> ["g/dL", ...]."""
    words = [re.sub(r"^[\d.,]+(?=[A-Za-zµμ%/])", "", w).strip("|()[]:;,.") for w in segment.split()]
    words = [w for w in words if w]
    return words + [a + b for a, b in zip(words, words[1:])]      # "10^3 /uL" printed with a space


def _check_unit(test: TestResult, analyte: Optional[Analyte],
                printed: List[str]) -> Tuple[Optional[bool], str]:
    """Compare the LLM's unit with the printed ones. Returns (verified, unit to use)."""
    if clean_unit(test.unit) in {clean_unit(w) for w in printed}:
        return True, test.unit
    if analyte is None:
        return None, test.unit
    known = {w: analyte.factors[clean_unit(w)] for w in printed if clean_unit(w) in analyte.factors}
    if not known:
        return None, test.unit
    if analyte.factors.get(clean_unit(test.unit)) in known.values():
        return True, test.unit                       # other spelling, same meaning
    if len(set(known.values())) == 1:
        return True, next(iter(known))               # the paper wins over the LLM
    return False, test.unit


def _segment(lines: List[str], i: int, start: int, end: Optional[int], is_mention) -> str:
    """Text belonging to a test name found on line i (see module docstring)."""
    segment = lines[i][start:end]
    if end is not None or _numbers_in(segment):
        return segment
    for line in lines[i + 1:i + 5]:
        if is_mention(line):
            break
        segment += " " + line
    return segment


def check_test(test: TestResult, lines: List[str], other_names: List[str]) -> dict:
    """Fields to update on one test: verified, unit, unit_verified, range_verified."""
    analyte = match_analyte(test.name)
    bounds = [b for b in parse_range(test.reference_range) if b is not None]
    same = lambda a, b: abs(a - b) <= 1e-9 * max(1.0, abs(b))  # noqa: E731

    value_ok = range_ok = False
    printed: List[str] = []
    for i, line in enumerate(lines):
        mentions = _mentions(line, test, analyte, other_names)
        for j, m in enumerate(mentions):
            if not m.ours:
                continue
            end = mentions[j + 1].start if j + 1 < len(mentions) else None
            segment = _segment(lines, i, m.end, end,
                               lambda l: bool(_mentions(l, test, analyte, other_names)))
            numbers = _numbers_in(segment)

            this_range_ok = bool(bounds) and all(any(same(n, b) for n in numbers) for b in bounds)
            range_ok |= this_range_ok
            printed_bounds = {b for b in parse_range(segment) if b is not None}
            if this_range_ok:
                printed_bounds |= set(bounds)
            hits = sum(same(n, test.value) for n in numbers)
            as_bound = sum(same(b, test.value) for b in printed_bounds)
            if hits > as_bound:
                value_ok = True
                printed += _printed_units(segment)   # unit must come from the row with our value

    unit_ok, unit = _check_unit(test, analyte, printed)
    return {"verified": value_ok, "unit": unit, "unit_verified": unit_ok, "range_verified": range_ok}


def verify_report(report: ReportData, source_text: str) -> ReportData:
    """Set verified / unit_verified / range_verified on every test."""
    lines = [l for l in source_text.splitlines() if l.strip()]
    tests = []
    for t in report.tests:
        others = [o.name for o in report.tests if o is not t and o.name != t.name]
        tests.append(t.model_copy(update=check_test(t, lines, others)))
    return report.model_copy(update={"tests": tests})
