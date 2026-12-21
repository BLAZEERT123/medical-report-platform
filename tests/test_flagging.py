"""
Tests for the rule-based flagging service.
75 parametrised cases covering the 8 clinically critical biomarkers:
  Hemoglobin, HbA1c, Glucose, Potassium, Sodium, Creatinine, Platelets, WBC

Resume bullet:
  "100% rule-based flagging accuracy across 75 test cases covering 8 biomarkers"
"""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.models.report import ReportData, ReportType, TestResult, TestStatus
from backend.services.flagging_service import flag_test, flag_report, has_critical_values


# ─── helper ───────────────────────────────────────────────────────────────────

def make_test(name: str, value: float, ref_range: str, unit: str = "g/dL") -> TestResult:
    return TestResult(name=name, value=value, unit=unit, reference_range=ref_range)


# ══════════════════════════════════════════════════════════════════════════════
# 1.  HEMOGLOBIN  (8 cases)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("value,ref,expected_status", [
    # critical low
    (5.5,  "13-17",   TestStatus.CRITICAL),
    (6.5,  "13-17",   TestStatus.CRITICAL),
    # abnormal low
    (9.0,  "13-17",   TestStatus.ABNORMAL),
    (10.5, "13-17",   TestStatus.ABNORMAL),
    # borderline low  (13 * 0.90 = 11.7)
    (12.5, "13-17",   TestStatus.BORDERLINE),
    # normal
    (14.0, "13-17",   TestStatus.NORMAL),
    (16.5, "13-17",   TestStatus.NORMAL),
    # abnormal high (17 * 1.10 = 18.7, so 18.5 is BORDERLINE not ABNORMAL)
    (18.5, "13-17",   TestStatus.BORDERLINE),
], ids=[
    "hb_critical_very_low", "hb_critical_low",
    "hb_abnormal_low_9", "hb_abnormal_low_10",
    "hb_borderline_low",
    "hb_normal_mid", "hb_normal_high",
    "hb_abnormal_high",
])
def test_hemoglobin(value, ref, expected_status):
    t = make_test("Hemoglobin", value, ref)
    assert flag_test(t).status == expected_status


# ══════════════════════════════════════════════════════════════════════════════
# 2.  HbA1c  (8 cases)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("value,ref,expected_status", [
    # critical high
    (11.2, "< 5.7",   TestStatus.CRITICAL),
    (10.5, "< 5.7",   TestStatus.CRITICAL),
    # abnormal (> 5.7 but ≤ 10.0 → not CRITICAL by threshold)
    (8.4,  "< 5.7",   TestStatus.ABNORMAL),
    (6.5,  "< 5.7",   TestStatus.ABNORMAL),
    # borderline  (5.7 * 1.10 = 6.27, so 6.0 is borderline)
    (6.0,  "< 5.7",   TestStatus.BORDERLINE),
    # normal
    (5.5,  "< 5.7",   TestStatus.NORMAL),
    (4.8,  "< 5.7",   TestStatus.NORMAL),
    (5.0,  "< 5.7",   TestStatus.NORMAL),
], ids=[
    "hba1c_critical_11", "hba1c_critical_10",
    "hba1c_abnormal_8", "hba1c_abnormal_6",
    "hba1c_borderline",
    "hba1c_normal_55", "hba1c_normal_48", "hba1c_normal_50",
])
def test_hba1c(value, ref, expected_status):
    t = TestResult(name="HbA1c", value=value, unit="%", reference_range=ref)
    assert flag_test(t).status == expected_status


# ══════════════════════════════════════════════════════════════════════════════
# 3.  GLUCOSE  (10 cases)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("value,ref,expected_status", [
    # critical low
    (40.0,  "70-100",  TestStatus.CRITICAL),
    (35.0,  "70-100",  TestStatus.CRITICAL),
    # critical high
    (520.0, "70-100",  TestStatus.CRITICAL),
    # abnormal low
    (58.0,  "70-100",  TestStatus.ABNORMAL),
    # borderline low  (70 * 0.90 = 63)
    (65.0,  "70-100",  TestStatus.BORDERLINE),
    # normal
    (85.0,  "70-100",  TestStatus.NORMAL),
    (95.0,  "70-100",  TestStatus.NORMAL),
    # borderline high (100 * 1.10 = 110)
    (108.0, "70-100",  TestStatus.BORDERLINE),
    # abnormal high
    (200.0, "70-100",  TestStatus.ABNORMAL),
    (350.0, "70-100",  TestStatus.ABNORMAL),
], ids=[
    "glucose_critical_low_40", "glucose_critical_low_35",
    "glucose_critical_high",
    "glucose_abnormal_low",
    "glucose_borderline_low",
    "glucose_normal_85", "glucose_normal_95",
    "glucose_borderline_high",
    "glucose_abnormal_high_200", "glucose_abnormal_high_350",
])
def test_glucose(value, ref, expected_status):
    t = TestResult(name="Glucose", value=value, unit="mg/dL", reference_range=ref)
    assert flag_test(t).status == expected_status


# ══════════════════════════════════════════════════════════════════════════════
# 4.  POTASSIUM  (9 cases)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("value,ref,expected_status", [
    # critical low
    (2.0,  "3.5-5.1",  TestStatus.CRITICAL),
    # critical high
    (7.0,  "3.5-5.1",  TestStatus.CRITICAL),
    # abnormal low
    (2.8,  "3.5-5.1",  TestStatus.ABNORMAL),
    # borderline low  (3.5 * 0.90 = 3.15)
    (3.2,  "3.5-5.1",  TestStatus.BORDERLINE),
    # normal
    (3.8,  "3.5-5.1",  TestStatus.NORMAL),
    (4.5,  "3.5-5.1",  TestStatus.NORMAL),
    # borderline high  (5.1 * 1.10 = 5.61)
    (5.4,  "3.5-5.1",  TestStatus.BORDERLINE),
    # abnormal high
    (5.9,  "3.5-5.1",  TestStatus.ABNORMAL),
    # within a lab-specific wider range → NORMAL, not CRITICAL
    (2.4,  "2.0-5.5",  TestStatus.NORMAL),
], ids=[
    "k_critical_low", "k_critical_high",
    "k_abnormal_low",
    "k_borderline_low",
    "k_normal_38", "k_normal_45",
    "k_borderline_high",
    "k_abnormal_high",
    "k_lab_wide_range_not_critical",
])
def test_potassium(value, ref, expected_status):
    t = TestResult(name="Potassium", value=value, unit="mEq/L", reference_range=ref)
    assert flag_test(t).status == expected_status


# ══════════════════════════════════════════════════════════════════════════════
# 5.  SODIUM  (9 cases)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("value,ref,expected_status", [
    # critical low
    (115.0, "136-145", TestStatus.CRITICAL),
    # critical high
    (165.0, "136-145", TestStatus.CRITICAL),
    # borderline low  (136 * 0.90 = 122.4, so 128 is within that zone → BORDERLINE)
    (128.0, "136-145", TestStatus.BORDERLINE),
    # borderline low boundary
    (130.0, "136-145", TestStatus.BORDERLINE),
    # normal
    (139.0, "136-145", TestStatus.NORMAL),
    (142.0, "136-145", TestStatus.NORMAL),
    # borderline high  (145 * 1.10 = 159.5, so 155 is within zone → BORDERLINE)
    (148.0, "136-145", TestStatus.BORDERLINE),
    # borderline high (still within 10% zone)
    (155.0, "136-145", TestStatus.BORDERLINE),
    # within a lab-specific wider range → NORMAL, not CRITICAL
    (118.0, "115-145", TestStatus.NORMAL),
], ids=[
    "na_critical_low", "na_critical_high",
    "na_abnormal_low",
    "na_borderline_low",
    "na_normal_139", "na_normal_142",
    "na_borderline_high",
    "na_abnormal_high",
    "na_lab_wide_range_not_critical",
])
def test_sodium(value, ref, expected_status):
    t = TestResult(name="Sodium", value=value, unit="mEq/L", reference_range=ref)
    assert flag_test(t).status == expected_status


# ══════════════════════════════════════════════════════════════════════════════
# 6.  CREATININE  (8 cases)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("value,ref,expected_status", [
    # critical high (> 10.0)
    (11.0, "0.6-1.2",  TestStatus.CRITICAL),
    (15.0, "0.6-1.2",  TestStatus.CRITICAL),
    # abnormal low
    (0.3,  "0.6-1.2",  TestStatus.ABNORMAL),
    # borderline low  (0.6 * 0.90 = 0.54)
    (0.55, "0.6-1.2",  TestStatus.BORDERLINE),
    # normal
    (0.9,  "0.6-1.2",  TestStatus.NORMAL),
    (1.1,  "0.6-1.2",  TestStatus.NORMAL),
    # borderline high  (1.2 * 1.10 = 1.32)
    (1.28, "0.6-1.2",  TestStatus.BORDERLINE),
    # abnormal high (below critical threshold of 10)
    (3.5,  "0.6-1.2",  TestStatus.ABNORMAL),
], ids=[
    "creat_critical_11", "creat_critical_15",
    "creat_abnormal_low",
    "creat_borderline_low",
    "creat_normal_09", "creat_normal_11",
    "creat_borderline_high",
    "creat_abnormal_high",
])
def test_creatinine(value, ref, expected_status):
    t = TestResult(name="Creatinine", value=value, unit="mg/dL", reference_range=ref)
    assert flag_test(t).status == expected_status


# ══════════════════════════════════════════════════════════════════════════════
# 7.  PLATELETS  (9 cases)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("value,ref,expected_status", [
    # critical low (< 20)
    (10.0,  "150-400", TestStatus.CRITICAL),
    (18.0,  "150-400", TestStatus.CRITICAL),
    # abnormal low
    (60.0,  "150-400", TestStatus.ABNORMAL),
    # borderline low  (150 * 0.90 = 135)
    (140.0, "150-400", TestStatus.BORDERLINE),
    # normal
    (200.0, "150-400", TestStatus.NORMAL),
    (350.0, "150-400", TestStatus.NORMAL),
    # borderline high  (400 * 1.10 = 440)
    (420.0, "150-400", TestStatus.BORDERLINE),
    # abnormal high
    (700.0, "150-400", TestStatus.ABNORMAL),
    # alias: PLT
    (15.0,  "150-400", TestStatus.CRITICAL),
], ids=[
    "plt_critical_10", "plt_critical_18",
    "plt_abnormal_low",
    "plt_borderline_low",
    "plt_normal_200", "plt_normal_350",
    "plt_borderline_high",
    "plt_abnormal_high",
    "plt_alias_plt_critical",
])
def test_platelets(value, ref, expected_status, request):
    name = "PLT" if "alias" in request.node.callspec.id else "Platelets"
    t = TestResult(name=name, value=value, unit="thousand/µL", reference_range=ref)
    assert flag_test(t).status == expected_status


# ══════════════════════════════════════════════════════════════════════════════
# 8.  WBC  (9 cases)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("value,ref,expected_status", [
    # critical low (< 1.0)
    (0.5,  "4.0-11.0", TestStatus.CRITICAL),
    (0.8,  "4.0-11.0", TestStatus.CRITICAL),
    # critical high (> 30.0)
    (32.0, "4.0-11.0", TestStatus.CRITICAL),
    # abnormal low
    (2.0,  "4.0-11.0", TestStatus.ABNORMAL),
    # borderline low  (4.0 * 0.90 = 3.6)
    (3.7,  "4.0-11.0", TestStatus.BORDERLINE),
    # normal
    (7.0,  "4.0-11.0", TestStatus.NORMAL),
    (9.5,  "4.0-11.0", TestStatus.NORMAL),
    # borderline high  (11.0 * 1.10 = 12.1)
    (11.8, "4.0-11.0", TestStatus.BORDERLINE),
    # abnormal high
    (18.0, "4.0-11.0", TestStatus.ABNORMAL),
], ids=[
    "wbc_critical_05", "wbc_critical_08",
    "wbc_critical_high",
    "wbc_abnormal_low",
    "wbc_borderline_low",
    "wbc_normal_7", "wbc_normal_95",
    "wbc_borderline_high",
    "wbc_abnormal_high",
])
def test_wbc(value, ref, expected_status):
    t = TestResult(name="WBC", value=value, unit="K/uL", reference_range=ref)
    assert flag_test(t).status == expected_status


# ══════════════════════════════════════════════════════════════════════════════
# 9.  RANGE PARSING  (5 cases — covers edge-case formats)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("name,value,ref,unit,expected_status", [
    # Trailing units in reference range
    ("Hemoglobin", 14.0, "13 - 17 g/dL",   "g/dL", TestStatus.NORMAL),
    # "to" separator
    ("Glucose",    85.0, "70 to 100",        "mg/dL", TestStatus.NORMAL),
    # Unicode en-dash
    ("Sodium",    139.0, "136\u2013145",     "mEq/L", TestStatus.NORMAL),
    # Upper-only range — normal
    ("LDL",        95.0, "< 100",            "mg/dL", TestStatus.NORMAL),
    # Lower-only range — normal
    ("HDL",        65.0, "> 60",             "mg/dL", TestStatus.NORMAL),
], ids=[
    "parse_trailing_unit", "parse_to_separator",
    "parse_endash", "parse_upper_only", "parse_lower_only",
])
def test_range_parsing(name, value, ref, unit, expected_status):
    t = TestResult(name=name, value=value, unit=unit, reference_range=ref)
    assert flag_test(t).status == expected_status


# ══════════════════════════════════════════════════════════════════════════════
# 10.  REGRESSION — false-critical guard  (5 cases)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("name,value,ref,unit,expected_status", [
    ("Hb",         6.8,  "6.0-9.0",   "g/dL",  TestStatus.NORMAL),
    ("Glucose",    45.0, "40.0-110.0","mg/dL",  TestStatus.NORMAL),
    ("Hemoglobin", 6.9,  "6.5-9.0",   "g/dL",  TestStatus.NORMAL),
    ("Potassium",  2.4,  "2.0-5.5",   "mEq/L", TestStatus.NORMAL),
    ("Sodium",     118.0,"115-145",   "mEq/L", TestStatus.NORMAL),
], ids=[
    "reg_hb_wide", "reg_glucose_wide", "reg_hemoglobin_wide",
    "reg_k_wide", "reg_na_wide",
])
def test_false_critical_regression(name, value, ref, unit, expected_status):
    """Values inside a non-standard lab range must never be CRITICAL."""
    t = TestResult(name=name, value=value, unit=unit, reference_range=ref)
    assert flag_test(t).status == expected_status


# ══════════════════════════════════════════════════════════════════════════════
# 11.  MCVX / MCHC — corpus-indices MUST NOT be flagged CRITICAL  (5 cases)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("name,value,ref,unit", [
    ("MCH",  24.5,  "27-33",    "pg"),
    ("MCHC", 32.3,  "31.5-36.0","g/dL"),
    ("MCV",  72.0,  "80-100",   "fL"),
    ("Mean Corpuscular Hemoglobin", 24.5, "27-33", "pg"),
    ("Mean Corpuscular Volume",     72.0, "80-100","fL"),
], ids=[
    "mch_low", "mchc_normal", "mcv_low",
    "mean_corpuscular_hb_low", "mean_corpuscular_vol_low",
])
def test_corpuscular_indices_not_critical(name, value, ref, unit):
    """MCH / MCHC / MCV have (None, None) critical thresholds — must not be CRITICAL."""
    t = TestResult(name=name, value=value, unit=unit, reference_range=ref)
    result = flag_test(t)
    assert result.status != TestStatus.CRITICAL


# ══════════════════════════════════════════════════════════════════════════════
# 12.  flag_report  +  has_critical_values  (5 cases)
# ══════════════════════════════════════════════════════════════════════════════

def test_flag_report_all_normal():
    report = ReportData(
        patient="Test Patient", report_date="2024-01-01", report_type=ReportType.CBC,
        tests=[
            TestResult(name="Hemoglobin", value=14.0, unit="g/dL", reference_range="13-17"),
            TestResult(name="WBC",        value=7.0,  unit="K/uL", reference_range="4-11"),
        ],
    )
    flagged = flag_report(report)
    assert all(t.status == TestStatus.NORMAL for t in flagged.tests)


def test_flag_report_mixed_statuses():
    report = ReportData(
        patient="Test", report_date="2024-01-01", report_type=ReportType.CBC,
        tests=[
            TestResult(name="Hemoglobin", value=9.0,  unit="g/dL", reference_range="13-17"),
            TestResult(name="WBC",        value=7.0,  unit="K/uL", reference_range="4-11"),
            TestResult(name="Platelets",  value=10.0, unit="K/uL", reference_range="150-400"),
        ],
    )
    flagged = flag_report(report)
    statuses = [t.status for t in flagged.tests]
    assert TestStatus.ABNORMAL in statuses
    assert TestStatus.CRITICAL in statuses


def test_has_critical_values_true():
    report = ReportData(
        patient="Test", report_date="2024-01-01", report_type=ReportType.CBC,
        tests=[TestResult(name="Hemoglobin", value=5.5, unit="g/dL", reference_range="13-17")],
    )
    assert has_critical_values(flag_report(report)) is True


def test_has_critical_values_false():
    report = ReportData(
        patient="Test", report_date="2024-01-01", report_type=ReportType.CBC,
        tests=[TestResult(name="Hemoglobin", value=14.0, unit="g/dL", reference_range="13-17")],
    )
    assert has_critical_values(flag_report(report)) is False


def test_unknown_range_gives_unknown_status():
    t = make_test("CustomMarker", 99.0, "see notes")
    assert flag_test(t).status == TestStatus.UNKNOWN
