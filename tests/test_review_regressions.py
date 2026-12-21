"""Regression tests for issues found in the independent code review.
Each test uses the reviewer's failing input."""
import pytest

from backend.models.report import ReportData, ReportType, TestResult, TestStatus
from backend.services.flagging_service import flag_report, parse_range
from backend.services.normalize import clean_unit, match_analyte
from backend.services.verification import verify_report


def _run(source: str, *tests: TestResult) -> list[TestResult]:
    report = ReportData(patient="A", report_date="2026-01-01", report_type=ReportType.CBC,
                        tests=list(tests))
    return flag_report(verify_report(report, source)).tests


def _t(name, value, unit, ref):
    return TestResult(name=name, value=value, unit=unit, reference_range=ref)


# ── Verification: range bounds and exponents must not "verify" a wrong value ──

@pytest.mark.parametrize("source,test,expected", [
    ("Hemoglobin 12.5 g/dL 13.0 - 17.0", _t("Hemoglobin", 12.5, "g/dL", "13.0-17.0"), True),
    ("Hemoglobin 12.5 g/dL 13.0 - 17.0", _t("Hemoglobin", 13.0, "g/dL", "13.0-17.0"), False),
    ("Hemoglobin 12.5 g/dL 13.0 - 17.0", _t("Hemoglobin", 17.0, "g/dL", "13.0-17.0"), False),
    ("Hemoglobin 13.0 g/dL 13.0 - 17.0", _t("Hemoglobin", 13.0, "g/dL", "13.0-17.0"), True),
    ("WBC 7.2 10^3/uL 4.0-11.0", _t("WBC", 7.2, "10^3/uL", "4.0-11.0"), True),
    ("WBC 7.2 10^3/uL 4.0-11.0", _t("WBC", 3, "10^3/uL", "4.0-11.0"), False),
    ("WBC 7.2 10^3/uL 4.0-11.0", _t("WBC", 10, "10^3/uL", "4.0-11.0"), False),
    # two tests on one OCR line: each value belongs to the name before it
    ("Hemoglobin 12.5   WBC 7.2", _t("Hemoglobin", 7.2, "g/dL", ""), False),
    ("Hemoglobin 12.5   WBC 7.2", _t("Hemoglobin", 12.5, "g/dL", ""), True),
    ("Hemoglobin 12.5   WBC 7.2", _t("WBC", 7.2, "10^3/uL", ""), True),
])
def test_value_verification(source, test, expected):
    assert _run(source, test)[0].verified is expected


# ── Wrong unit / wrong range from the LLM must not create or hide CRITICAL ──

def test_wrong_unit_does_not_create_false_critical():
    [t] = _run("Hemoglobin 12.5 g/dL 13.0 - 17.0", _t("Hemoglobin", 12.5, "g/L", "13.0-17.0"))
    assert t.unit == "g/dL" and t.status == TestStatus.BORDERLINE   # printed unit wins


def test_misread_range_does_not_hide_critical():
    [t] = _run("Potassium 7.2 mmol/L 3.5 - 5.1", _t("Potassium", 7.2, "mmol/L", "3.5-8.1"))
    assert t.range_verified is False and t.status == TestStatus.CRITICAL


def test_correct_unit_and_range_still_flag_critical():
    [t] = _run("Potassium 7.2 mmol/L 3.5 - 5.1", _t("Potassium", 7.2, "mmol/L", "3.5-5.1"))
    assert (t.verified, t.unit_verified, t.range_verified) == (True, True, True)
    assert t.status == TestStatus.CRITICAL


# ── Range parsing ──

@pytest.mark.parametrize("ref,expected", [
    ("4.0-11.0 10^3/uL", (4.0, 11.0)),
    ("150-410 x10^3/uL", (150.0, 410.0)),
    ("M: 13-17", (13.0, 17.0)),
    ("13 - 17 (male)", (13.0, 17.0)),
    ("Normal: <200", (None, 200.0)),
    ("Upto 40", (None, 40.0)),
    ("-2 to 2", (-2.0, 2.0)),
    ("1.5.2-3", (None, None)),          # malformed: no crash
])
def test_parse_range(ref, expected):
    assert parse_range(ref) == expected


def test_mg_percent_is_mg_per_dl():
    assert clean_unit("mg%") == "mg/dl"
    [t] = _run("Glucose 30 mg% 70 - 110", _t("Glucose", 30, "mg%", "70-110"))
    assert t.status == TestStatus.CRITICAL


def test_conflicting_name_parts_are_not_guessed():
    # "Hemoglobin (HbA1c)" — outside says Hemoglobin, bracket says HbA1c
    assert match_analyte("Hemoglobin (HbA1c)") is None
    assert match_analyte("Haemoglobin (Hb)").name == "Hemoglobin"
    assert match_analyte("Glycated Haemoglobin (HbA1c)").name == "HbA1c"


# ── Trends ──

def _row(date, name, value, unit, rid, verified=True):
    from backend.services.flagging_service import normalize_test
    t = normalize_test(TestResult(name=name, value=value, unit=unit, reference_range=""))
    return dict(report_id=rid, report_date=date, test_name=name, canonical_name=t.canonical_name,
                value=value, unit=unit, value_std=t.value_std, unit_std=t.unit_std,
                reference_range="", status="NORMAL", verified=verified)


def test_one_unconvertible_row_does_not_drop_the_trend():
    from backend.services.trends import compute_trends
    [t] = compute_trends([_row("2026-01-01", "Hb", 13, "g/dL", 1),
                          _row("2026-02-01", "Hb", 12, "g/dL", 2),
                          _row("2026-03-01", "Hb", 11, "gm per dl", 3)])
    assert [p["value"] for p in t["points"]] == [13, 12]


def test_small_values_survive_and_zero_baseline_has_no_percent():
    from backend.services.trends import compute_trends, trend_sentence
    [t] = compute_trends([_row("2026-01-01", "TSH", 0.004, "uIU/mL", 1),
                          _row("2026-02-01", "TSH", 5.0, "uIU/mL", 2)])
    assert t["first_value"] == 0.004 and t["direction"] == "up"
    [z] = compute_trends([_row("2026-01-01", "Rare Marker", 0, "x", 1),
                          _row("2026-02-01", "rare  marker", 2, "x", 2)])   # grouped by name
    assert z["pct_change"] is None and z["direction"] == "up"
    assert "%" not in trend_sentence(z)


@pytest.mark.parametrize("raw,expected", [
    ("2026-03-14", "2026-03-14"), ("05/03/2026", "2026-03-05"), ("20-Mar-2026", "2026-03-20"),
    ("20 March 2026", "2026-03-20"), ("Unknown", None), ("", None), (None, None),
])
def test_report_dates_are_valid_or_none(raw, expected):
    assert ReportData(patient="A", report_date=raw, report_type=ReportType.CBC,
                      tests=[]).report_date == expected


# ── Query intent ──

@pytest.mark.parametrize("q,month,latest,trend", [
    ("What was my HbA1c in March 2026?", "2026-03", False, False),
    ("platelet count in november last year", "2025-11", False, False),
    ("what was my glucose last month", "2026-11", False, False),
    ("cholesterol in may?", "2026-05", False, False),
    ("sept 2025 hb", "2025-09", False, False),
    ("How is my blood sugar over the last 3 months?", None, False, False),
    ("You may have anemia", None, False, False),
    ("how is my sugar now compared to before", None, True, True),
])
def test_parse_intent_edge_cases(q, month, latest, trend):
    from datetime import date
    from backend.services.retrieval import parse_intent
    i = parse_intent(q, today=date(2026, 12, 21))
    assert (i.month, i.latest, i.trend) == (month, latest, trend)


# ── Citations ──

def test_citation_formats_and_invented_numbers():
    from backend.services.qa_service import check_citations, unsupported_numbers
    answer, valid, invalid = check_citations("Low [R1, R2]. Iron [r3]. Also [S9].", {"R1", "R2", "R3"})
    assert valid == ["R1", "R2", "R3"] and invalid == ["S9"] and "[R1][R2]" in answer
    assert unsupported_numbers("Hb 12 [R1]. Your glucose of 400 is high.",
                               ["Hemoglobin: 12 g/dL"]) == [400.0]


# ── Second review: N1 (units, aliases, look-alike names) ──

@pytest.mark.parametrize("source,test", [
    ("Potassium 7.2 mEq/L 3.5-5.1", _t("Potassium", 7.2, "mmol/L", "3.5-5.1")),
    ("Platelet Count 0.15 Lakhs/cumm 1.5-4.1", _t("Platelet Count", 0.15, "lakh/cumm", "1.5-4.1")),
    ("WBC 45.0 K/uL 4.0-11.0", _t("WBC", 45.0, "K/uL", "4.0-11.0")),
    ("Hemoglobin 5.0 g/dL 13-17", _t("Hemoglobin", 5.0, "g/L", "13-17")),       # LLM unit wrong
    ("Potassium 7.2 rnEq|L 3.5-5.1", _t("Potassium", 7.2, "mmol/L", "3.5-5.1")),  # OCR broke the unit
])
def test_real_criticals_are_not_hidden_by_unit_checks(source, test):
    [t] = _run(source, test)
    assert t.verified and t.status == TestStatus.CRITICAL


def test_mg_dl_does_not_verify_g_dl():
    [t] = _run("Creatinine 1.1 mg/dL 0.6-1.2", _t("Creatinine", 1.1, "g/dL", "0.6-1.2"))
    assert t.unit == "mg/dL"


@pytest.mark.parametrize("name,value", [
    ("Direct Bilirubin", 0.9), ("VLDL Cholesterol", 45), ("Non-HDL Cholesterol", 190)])
def test_unknown_tests_containing_a_known_name_verify(name, value):
    [t] = _run(f"{name} {value} mg/dL", _t(name, value, "mg/dL", ""))
    assert t.verified is True and t.canonical_name is None


def test_lookalike_row_does_not_verify_the_known_test():
    [t] = _run("VLDL Cholesterol 45 mg/dL", _t("Total Cholesterol", 45, "mg/dL", ""))
    assert t.verified is False


def test_value_equal_to_unprinted_bound_verifies():
    [t] = _run("WBC 4.0 10^3/uL", _t("WBC", 4.0, "10^3/uL", "4.0-11.0"))
    assert t.verified is True


# ── N2: several bands in one reference range ──

@pytest.mark.parametrize("ref,expected", [
    ("Desirable <200, Borderline 200-239, High >=240", (None, 200.0)),
    ("Normal: <5.7, Prediabetes: 5.7-6.4, Diabetes: >=6.5", (None, 5.7)),
    ("Optimal <100, Near optimal 100-129", (None, 100.0)),
    ("Deficient <20, Insufficient 20-30, Sufficient 30-100", (30.0, 100.0)),
    ("<200 Desirable 200-239 Borderline", (None, None)),
    ("2-3 yrs: 11-14", (None, None)),
    ("M: 13-17 F: 12-15", (None, None)),
])
def test_multi_band_ranges(ref, expected):
    assert parse_range(ref) == expected


# ── N3, N4, N5 ──

@pytest.mark.parametrize("q,latest", [
    ("my fasting glucose last time they checked?", True), ("last 3 reports hb", False),
    ("last report hb", True), ("hb over the last year", False)])
def test_last_means_latest_only_for_one_report(q, latest):
    from backend.services.retrieval import parse_intent
    assert parse_intent(q).latest is latest


def test_list_markers_and_counts_are_not_invented_numbers():
    from backend.services.qa_service import unsupported_numbers
    ev = ["Hemoglobin: 12.5 g/dL, reference range 13-17"]
    assert unsupported_numbers("1. Hb is 12.5 g/dL [R1]\n2. Range 13-17 [R1], low in 2 reports", ev) == []
    assert unsupported_numbers("Creatinine is 3 mg/dL [R1]", ev) == [3.0]


def test_trend_text_has_no_exponents_or_lost_digits():
    from backend.services.trends import compute_trends, trend_sentence
    [t] = compute_trends([_row("2026-01-01", "Rare", 150000, "x", 1), _row("2026-02-01", "Rare", 1234.5, "x", 2)])
    text = trend_sentence(t)
    assert "150000 on" in text and "1234.5 on" in text and "e+" not in text


# ── PDFs that put every table cell on its own line (found by the extraction eval) ──

CELLS = """Haemoglobin
(Hb)
120 - 155
64
g/L
Mystery Marker
5 - 9
7
U
Vitamin D (25-Hydroxy)
30.0 - 100.0
17.8
ng/mL"""


@pytest.mark.parametrize("value,expected", [(64, True), (120, False), (7, False)])
def test_one_cell_per_line(value, expected):
    out = _run(CELLS, _t("Haemoglobin (Hb)", value, "g/L", "120 - 155"),
               _t("Mystery Marker", 7, "U", "5 - 9"),
               _t("Vitamin D (25-Hydroxy)", 17.8, "ng/mL", "30.0 - 100.0"))
    assert out[0].verified is expected
    assert out[1].verified and out[2].verified


def test_provider_outage_is_not_blamed_on_the_file():
    from backend.utils.errors import is_provider_busy
    assert is_provider_busy(ValueError("Structured extraction failed: Read timed out. (read timeout=30.0)"))
    assert is_provider_busy(ValueError("429 POST ... You exceeded your current quota"))
    assert not is_provider_busy(ValueError("LLM did not return valid JSON"))


def test_a_hung_llm_call_is_retried_once(monkeypatch):
    import requests
    from langchain_core.runnables import RunnableLambda
    from backend.services import llm_factory
    calls = []

    def flaky(_):
        calls.append(1)
        if len(calls) == 1:
            raise requests.exceptions.ReadTimeout("hung")
        return "ok"

    monkeypatch.setattr(llm_factory, "_build_llm", lambda: RunnableLambda(flaky))
    llm_factory.get_llm.cache_clear()
    try:
        assert llm_factory.get_llm().invoke("hi") == "ok" and len(calls) == 2
    finally:
        llm_factory.get_llm.cache_clear()


def test_latest_uses_the_newest_row_even_if_search_missed_it():
    """Live-use bug: the July value was not in the search results, so April's was called latest."""
    from backend.services.retrieval import Hit, _use_newest_rows

    def meta(date, rid, test="Hemoglobin"):
        return {"kind": "test", "test": test, "report_date": date, "report_id": rid, "patient_id": 1}

    class FakeCollection:
        def get(self, where, include):
            assert {"patient_id": 1} in where["$and"]
            return {"ids": ["apr", "jul", "jan"], "documents": ["8.6", "12.4", "9.3"],
                    "metadatas": [meta("2026-04-02", 2), meta("2026-07-15", 3), meta("2026-01-14", 1)]}

    header = Hit("h", "CBC report", {"kind": "header"}, 0.5, 0.1)
    hits = [Hit("apr", "8.6", meta("2026-04-02", 2), 0.6, 0.3), header,
            Hit("jan", "9.3", meta("2026-01-14", 1), 0.6, 0.2)]
    out = _use_newest_rows(hits, FakeCollection(), 1)
    assert [h.id for h in out] == ["jul", "h"]
