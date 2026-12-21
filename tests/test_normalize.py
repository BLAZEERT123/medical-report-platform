"""Tests for test-name / unit normalization and the unit-safe critical checks."""
import pytest

from backend.models.report import TestResult, TestStatus
from backend.services.flagging_service import flag_test, normalize_test
from backend.services.normalize import clean_unit, match_analyte, to_standard_unit


@pytest.mark.parametrize("raw,expected", [
    ("Hb", "Hemoglobin"),
    ("HGB", "Hemoglobin"),
    ("Haemoglobin (Hb)", "Hemoglobin"),
    ("Total Leucocyte Count (TLC)", "WBC"),
    ("Platelet Count", "Platelets"),
    ("Glucose, Fasting", "Fasting Glucose"),
    ("FBS", "Fasting Glucose"),
    ("SGPT", "ALT"),
    ("Glycated Hemoglobin (HbA1c)", "HbA1c"),
    ("Mean Corpuscular Hemoglobin", "MCH"),          # must NOT become Hemoglobin
    ("Mean Corpuscular Hemoglobin Concentration", "MCHC"),
])
def test_match_analyte_synonyms(raw, expected):
    assert match_analyte(raw).name == expected


@pytest.mark.parametrize("raw", ["Some Rare Marker", "", "Hemoglobin Electrophoresis"])
def test_unknown_tests_are_not_guessed(raw):
    assert match_analyte(raw) is None


@pytest.mark.parametrize("raw,expected", [
    ("thousand/µL", "10^3/ul"),
    ("K/uL", "10^3/ul"),
    ("x10^3/µL", "10^3/ul"),
    ("cells/cumm", "/ul"),
    ("Lakhs/cumm", "10^5/ul"),
    ("mill/cumm", "10^6/ul"),
    ("gm/dL", "g/dl"),
    ("µIU/mL", "uiu/ml"),
])
def test_clean_unit(raw, expected):
    assert clean_unit(raw) == expected


@pytest.mark.parametrize("name,value,unit,expected", [
    ("Hemoglobin", 125, "g/L", 12.5),
    ("Glucose", 5.0, "mmol/L", 90.08),
    ("Platelets", 1.5, "lakhs/cumm", 150.0),
    ("Platelets", 250000, "/cumm", 250.0),
    ("Creatinine", 88.4, "µmol/L", 1.0),
    ("Sodium", 140, "mEq/L", 140.0),
])
def test_unit_conversion(name, value, unit, expected):
    assert to_standard_unit(match_analyte(name), value, unit) == pytest.approx(expected, rel=1e-3)


def test_unknown_unit_returns_none():
    assert to_standard_unit(match_analyte("Hemoglobin"), 12, "furlongs") is None


# ── Regression: unit mistakes used to create false CRITICAL alerts ───────────

@pytest.mark.parametrize("name,value,unit,ref,expected", [
    ("Hemoglobin", 125, "g/L", "130-170", TestStatus.BORDERLINE),      # was CRITICAL
    ("Glucose", 3.2, "mmol/L", "3.9-6.1", TestStatus.ABNORMAL),        # was CRITICAL
    ("Glucose", 2.5, "mmol/L", "3.9-6.1", TestStatus.CRITICAL),        # 45 mg/dL: truly critical
    ("Platelets", 0.15, "lakhs/cumm", "1.5-4.0", TestStatus.CRITICAL), # 15k/µL
    ("Hemoglobin", 5.5, "", "13-17", TestStatus.ABNORMAL),             # unknown unit: no critical guess
])
def test_unit_safe_critical_flags(name, value, unit, ref, expected):
    t = TestResult(name=name, value=value, unit=unit, reference_range=ref)
    assert flag_test(t).status == expected


def test_normalize_test_fills_standard_fields():
    t = normalize_test(TestResult(name="Hb", value=125, unit="g/L", reference_range="130-170"))
    assert (t.canonical_name, t.value_std, t.unit_std) == ("Hemoglobin", 12.5, "g/dL")


def test_normalize_test_leaves_unknown_tests_alone():
    t = normalize_test(TestResult(name="Rare Marker", value=3, unit="x", reference_range="1-2"))
    assert t.canonical_name is None and t.value_std is None


@pytest.mark.parametrize("value,ref,expected", [
    (250000, "1,50,000 - 4,10,000", TestStatus.NORMAL),     # Indian digit grouping
    (7800, "4,000 - 11,000", TestStatus.NORMAL),
    (15000, "1,50,000 - 4,10,000", TestStatus.CRITICAL),
])
def test_reference_ranges_with_thousands_separators(value, ref, expected):
    t = TestResult(name="Platelet Count", value=value, unit="/cumm", reference_range=ref)
    assert flag_test(t).status == expected
