"""
Source verification of LLM-extracted values.

The LLM reads OCR text and returns numbers. LLMs can misread or invent numbers,
and every later step (flags, trends, answers) trusts them. So after extraction
we check each value against the source text in plain Python:

  verified = the same number appears on a line that names the test
             (using any known synonym), or on the line right after it —
             OCR often splits one table row across two lines.

Unverified values are kept but shown with a warning, and they are left out of
trends and the search index, so a misread number can never spread.
"""
from __future__ import annotations

import re
from typing import List, Optional

from backend.models.report import ReportData, TestResult
from backend.services.normalize import CATALOG, Analyte, _clean_name, match_analyte

# A number not preceded by a letter: "7.4", "9.2g/dL", "2,50,000" count; the 1 in "HbA1c" does not.
_NUMBER = re.compile(r"(?<![A-Za-z\d.,])\d[\d,]*(?:\.\d+)?")


def _numbers_in(line: str) -> List[float]:
    out = []
    for tok in _NUMBER.findall(line):
        try:
            out.append(float(tok.replace(",", "")))  # "2,50,000" and "250,000" -> 250000
        except ValueError:
            continue
    return out


def _name_variants(test: TestResult) -> List[str]:
    """The printed name plus all catalog synonyms, cleaned for matching."""
    variants = {_clean_name(test.name)}
    m = re.match(r"^(.*?)\((.*?)\)", test.name)
    if m:
        variants |= {_clean_name(m.group(1)), _clean_name(m.group(2))}
    analyte = match_analyte(test.name)
    if analyte:
        variants |= set(analyte.aliases)
    return [v for v in variants if v]


def _mentions(clean_line: str, variant: str) -> bool:
    # whole-word match so "hb" does not match inside "hba1c"
    return re.search(rf"(?<![a-z0-9]){re.escape(variant)}(?![a-z0-9])", clean_line) is not None


def _line_owner(clean_line: str) -> Optional[Analyte]:
    """The catalog test a line is about = the one with the LONGEST synonym on it.
    "Glycated Haemoglobin 7.4" contains "haemoglobin", but the longer match
    "glycated haemoglobin" wins, so the line belongs to HbA1c, not Hemoglobin."""
    best, best_len = None, 0
    for analyte in CATALOG:
        for alias in analyte.aliases:
            if len(alias) > best_len and _mentions(clean_line, alias):
                best, best_len = analyte, len(alias)
    return best


def verify_test(test: TestResult, lines: List[str]) -> bool:
    clean_lines = [_clean_name(l) for l in lines]
    variants = _name_variants(test)
    analyte = match_analyte(test.name)
    for i, cl in enumerate(clean_lines):
        if any(_mentions(cl, v) for v in variants):
            owner = _line_owner(cl)
            if analyte is not None and owner is not None and owner is not analyte:
                continue  # this line is about a different (more specific) test
            numbers = _numbers_in(lines[i])
            if not numbers and i + 1 < len(lines):
                numbers = _numbers_in(lines[i + 1])   # row split across two lines
            if any(abs(n - test.value) <= 1e-9 * max(1.0, abs(test.value)) for n in numbers):
                return True
    return False


def verify_report(report: ReportData, source_text: str) -> ReportData:
    """Set `verified` on every test by checking it against the source text."""
    lines = [l for l in source_text.splitlines() if l.strip()]
    tests = [t.model_copy(update={"verified": verify_test(t, lines)}) for t in report.tests]
    return report.model_copy(update={"tests": tests})
