"""Unit tests for the pure-Python parts of retrieval, Q&A grounding, verification and trends."""
from backend.models.report import ReportData, ReportType, TestResult, TestStatus
from backend.services.chroma_service import split_paragraphs, row_chunk_text
from backend.services.qa_service import check_citations
from backend.services.retrieval import rrf_fuse, tokenize
from backend.services.trends import compute_trends, trend_sentence
from backend.services.verification import verify_report


# ── Retrieval ────────────────────────────────────────────────────────────────

def test_tokenize_keeps_lab_codes_and_drops_stopwords():
    assert tokenize("What is my HbA1c and TSH?") == ["hba1c", "tsh"]


def test_rrf_rewards_agreement_between_rankers():
    dense = ["a", "b", "c"]
    bm25 = ["c", "a", "d"]
    scores = rrf_fuse([dense, bm25])
    ranked = sorted(scores, key=scores.get, reverse=True)
    assert ranked[0] == "a"                       # 1st + 2nd beats anything else
    assert scores["c"] > scores["b"]              # found by both > found by one
    assert set(ranked) == {"a", "b", "c", "d"}


def test_rrf_single_list_keeps_order():
    scores = rrf_fuse([["x", "y", "z"]])
    assert sorted(scores, key=scores.get, reverse=True) == ["x", "y", "z"]


def test_split_paragraphs_never_exceeds_limit_and_keeps_text():
    text = "Intro paragraph.\n\n" + ("Long sentence here. " * 80) + "\n\nShort tail."
    chunks = split_paragraphs(text, max_chars=300)
    assert all(len(c) <= 300 for c in chunks)
    assert "Intro paragraph." in chunks[0] and "Short tail." in chunks[-1]


def test_row_chunk_text_is_self_contained():
    report = ReportData(patient="A", report_date="2026-03-10", report_type=ReportType.CBC,
                        lab_name="City Lab", tests=[])
    t = TestResult(name="Hb", value=9.2, unit="g/dL", reference_range="13-17",
                   status=TestStatus.ABNORMAL, canonical_name="Hemoglobin")
    assert row_chunk_text(t, report) == (
        "Hemoglobin (Hb) [oxygen-carrying protein in red blood cells; low levels mean anemia]: "
        "9.2 g/dL, reference range 13-17. Status: ABNORMAL. "
        "From CBC report dated 10 March 2026 (2026-03-10), City Lab.")


def test_parse_intent():
    from backend.services.retrieval import parse_intent
    assert parse_intent("What was my HbA1c in March 2026?").month == "2026-03"
    assert parse_intent("my most recent WBC").latest is True
    assert parse_intent("Is my urea getting better or worse?").trend is True
    i = parse_intent("Am I anaemic?")
    assert (i.month, i.latest, i.trend) == (None, False, False)


# ── Citation checking ────────────────────────────────────────────────────────

def test_check_citations_removes_ids_that_were_never_retrieved():
    answer, valid, invalid = check_citations("Your Hb is low [R1]. Iron helps [S9][S1].",
                                             {"R1", "S1", "S2"})
    assert valid == ["R1", "S1"] and invalid == ["S9"]
    assert "[S9]" not in answer and "[R1]" in answer


def test_check_citations_with_no_citations():
    assert check_citations("No sources here.", {"R1"})[1] == []


# ── Source verification ──────────────────────────────────────────────────────

SOURCE = """CITY DIAGNOSTICS
Haemoglobin (Hb)        9.2     g/dL     13.0 - 17.0
Platelet Count          2,50,000  /cumm  1,50,000 - 4,10,000
Glycated Haemoglobin
(HbA1c)                 7.4     %        < 5.7
"""


def _report(*tests):
    return ReportData(patient="A", report_date="2026-01-01", report_type=ReportType.CBC,
                      tests=list(tests))


def test_verification_accepts_values_present_in_source():
    r = verify_report(_report(
        TestResult(name="Hemoglobin", value=9.2, unit="g/dL", reference_range="13-17"),
        TestResult(name="Platelet Count", value=250000, unit="/cumm", reference_range="x"),
        TestResult(name="HbA1c", value=7.4, unit="%", reference_range="<5.7"),  # split across 2 lines
    ), SOURCE)
    assert [t.verified for t in r.tests] == [True, True, True]


def test_verification_rejects_misread_or_invented_values():
    r = verify_report(_report(
        TestResult(name="Hemoglobin", value=19.2, unit="g/dL", reference_range="13-17"),  # misread
        TestResult(name="Creatinine", value=1.1, unit="mg/dL", reference_range="0.6-1.2"),  # not in report
    ), SOURCE)
    assert [t.verified for t in r.tests] == [False, False]


def test_verification_short_alias_does_not_match_inside_longer_word():
    # "Hb" must not be satisfied by the "HbA1c" line's 7.4
    r = verify_report(_report(TestResult(name="Hb", value=7.4, unit="g/dL", reference_range="")),
                      "HbA1c 7.4 %\nHb 12.0 g/dL")
    assert r.tests[0].verified is False


def test_verification_line_belongs_to_most_specific_test():
    # A Hemoglobin value must not be "verified" by the Glycated Haemoglobin (HbA1c) line
    r = verify_report(_report(TestResult(name="Hemoglobin", value=7.4, unit="g/dL",
                                         reference_range="")), SOURCE)
    assert r.tests[0].verified is False


# ── Trends ───────────────────────────────────────────────────────────────────

def _row(date, name, canonical, value, unit, value_std, unit_std, status, report_id, verified=True):
    return dict(report_id=report_id, report_date=date, test_name=name, canonical_name=canonical,
                value=value, unit=unit, value_std=value_std, unit_std=unit_std,
                reference_range="", status=status, verified=verified)


def test_trends_merge_synonyms_and_units_across_labs():
    history = [
        _row("2026-01-10", "Haemoglobin", "Hemoglobin", 125, "g/L", 12.5, "g/dL", "BORDERLINE", 1),
        _row("2026-04-10", "Hb", "Hemoglobin", 10.0, "g/dL", 10.0, "g/dL", "ABNORMAL", 2),
    ]
    [t] = compute_trends(history)
    assert t["test"] == "Hemoglobin" and t["unit"] == "g/dL"
    assert (t["first_value"], t["latest_value"], t["change"]) == (12.5, 10.0, -2.5)
    assert t["pct_change"] == -20.0 and t["direction"] == "down" and t["days"] == 90
    assert t["status_changed"] is True
    assert "12.5 on 2026-01-10" in trend_sentence(t) and "-20.0%" in trend_sentence(t)


def test_trends_skip_unverified_values_and_flag_small_changes_as_stable():
    history = [
        _row("2026-01-01", "TSH", "TSH", 2.00, "uIU/mL", 2.00, "uIU/mL", "NORMAL", 1),
        _row("2026-02-01", "TSH", "TSH", 99.0, "uIU/mL", 99.0, "uIU/mL", "ABNORMAL", 2, verified=False),
        _row("2026-03-01", "TSH", "TSH", 2.06, "uIU/mL", 2.06, "uIU/mL", "NORMAL", 3),
    ]
    [t] = compute_trends(history)
    assert len(t["points"]) == 2 and t["direction"] == "stable"


def test_trends_do_not_mix_unconvertible_units():
    history = [
        _row("2026-01-01", "Marker", None, 5, "foo", None, None, "NORMAL", 1),
        _row("2026-02-01", "Marker", None, 50, "bar", None, None, "NORMAL", 2),
    ]
    assert compute_trends(history) == []
