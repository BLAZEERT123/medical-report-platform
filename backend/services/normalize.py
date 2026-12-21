"""
Test-name and unit normalization.

Labs write the same test many ways ("Hb", "HGB", "Haemoglobin") and in different
units (g/dL vs g/L, mg/dL vs mmol/L). Everything downstream — critical-value
checks, trends, retrieval — needs ONE name and ONE unit per test.

How it works:
  1. match_analyte(): exact lookup of the cleaned test name in a synonym table.
     No fuzzy/substring matching — "Mean Corpuscular Hemoglobin" must never be
     confused with "Hemoglobin". Unknown tests are kept, just not normalized.
  2. to_standard_unit(): multiply by a known conversion factor. If the unit is
     missing or not in the table we return None instead of guessing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Analyte:
    name: str                                  # canonical display name
    std_unit: str                              # unit we store and compare in
    aliases: tuple[str, ...]                   # cleaned spellings seen on reports
    factors: dict[str, float] = field(default_factory=dict)  # cleaned unit -> multiplier to std_unit
    critical_low: Optional[float] = None       # in std_unit
    critical_high: Optional[float] = None      # in std_unit


_COUNT_THOUSANDS = {"10^3/ul": 1.0, "10^9/l": 1.0, "/ul": 0.001}
_GLUCOSE = {"mg/dl": 1.0, "mmol/l": 18.016}
_ELECTROLYTE = {"mmol/l": 1.0, "meq/l": 1.0}   # Na, K, Cl are monovalent: 1 mEq = 1 mmol

CATALOG: tuple[Analyte, ...] = (
    # ── Complete blood count ─────────────────────────────────────────────────
    Analyte("Hemoglobin", "g/dL", ("hemoglobin", "haemoglobin", "hb", "hgb"),
            {"g/dl": 1.0, "g/l": 0.1, "g%": 1.0}, 7.0, 20.0),
    Analyte("WBC", "10^3/uL", ("wbc", "white blood cells", "white blood cell count",
                               "total leucocyte count", "total leukocyte count", "tlc",
                               "total wbc count"),
            _COUNT_THOUSANDS, 1.0, 30.0),
    Analyte("Platelets", "10^3/uL", ("platelets", "platelet count", "plt"),
            {**_COUNT_THOUSANDS, "10^5/ul": 100.0}, 20.0, None),
    Analyte("RBC", "10^6/uL", ("rbc", "red blood cells", "rbc count", "red blood cell count",
                               "total rbc count"),
            {"10^6/ul": 1.0, "10^12/l": 1.0}),
    Analyte("Hematocrit", "%", ("hematocrit", "haematocrit", "hct", "pcv",
                                "packed cell volume"), {"%": 1.0}),
    Analyte("MCV", "fL", ("mcv", "mean corpuscular volume"), {"fl": 1.0}),
    Analyte("MCH", "pg", ("mch", "mean corpuscular hemoglobin",
                          "mean corpuscular haemoglobin"), {"pg": 1.0}),
    Analyte("MCHC", "g/dL", ("mchc", "mean corpuscular hemoglobin concentration",
                             "mean corpuscular haemoglobin concentration"),
            {"g/dl": 1.0, "g/l": 0.1}),
    # ── Diabetes ─────────────────────────────────────────────────────────────
    Analyte("Glucose", "mg/dL", ("glucose", "blood glucose", "blood sugar", "plasma glucose"),
            _GLUCOSE, 50.0, 500.0),
    Analyte("Fasting Glucose", "mg/dL", ("fasting glucose", "fasting blood glucose",
                                         "fasting blood sugar", "fbs", "glucose fasting",
                                         "fasting plasma glucose"),
            _GLUCOSE, 50.0, 400.0),
    Analyte("Postprandial Glucose", "mg/dL", ("postprandial glucose", "ppbs",
                                              "post prandial blood sugar",
                                              "glucose post prandial"),
            _GLUCOSE, 50.0, 500.0),
    Analyte("HbA1c", "%", ("hba1c", "glycated hemoglobin", "glycated haemoglobin",
                           "glycosylated hemoglobin", "a1c"), {"%": 1.0}, None, 10.0),
    # ── Kidney / electrolytes ────────────────────────────────────────────────
    Analyte("Creatinine", "mg/dL", ("creatinine", "serum creatinine"),
            {"mg/dl": 1.0, "umol/l": 1 / 88.4}, None, 10.0),
    Analyte("Urea", "mg/dL", ("urea", "blood urea", "serum urea"),
            {"mg/dl": 1.0, "mmol/l": 6.006}),
    Analyte("BUN", "mg/dL", ("bun", "blood urea nitrogen"), {"mg/dl": 1.0, "mmol/l": 2.801}),
    Analyte("Sodium", "mmol/L", ("sodium", "na", "serum sodium"), _ELECTROLYTE, 120.0, 160.0),
    Analyte("Potassium", "mmol/L", ("potassium", "k", "serum potassium"), _ELECTROLYTE, 2.5, 6.5),
    Analyte("Chloride", "mmol/L", ("chloride", "cl", "serum chloride"), _ELECTROLYTE),
    Analyte("Uric Acid", "mg/dL", ("uric acid", "serum uric acid"),
            {"mg/dl": 1.0, "umol/l": 1 / 59.48}),
    # ── Lipids ───────────────────────────────────────────────────────────────
    Analyte("Total Cholesterol", "mg/dL", ("total cholesterol", "cholesterol",
                                           "serum cholesterol", "cholesterol total"),
            {"mg/dl": 1.0, "mmol/l": 38.67}),
    Analyte("LDL Cholesterol", "mg/dL", ("ldl", "ldl cholesterol", "ldl c"),
            {"mg/dl": 1.0, "mmol/l": 38.67}),
    Analyte("HDL Cholesterol", "mg/dL", ("hdl", "hdl cholesterol", "hdl c"),
            {"mg/dl": 1.0, "mmol/l": 38.67}),
    Analyte("Triglycerides", "mg/dL", ("triglycerides", "triglyceride", "tg"),
            {"mg/dl": 1.0, "mmol/l": 88.57}),
    # ── Liver ────────────────────────────────────────────────────────────────
    Analyte("ALT", "U/L", ("alt", "sgpt", "alanine aminotransferase"), {"u/l": 1.0, "iu/l": 1.0}),
    Analyte("AST", "U/L", ("ast", "sgot", "aspartate aminotransferase"), {"u/l": 1.0, "iu/l": 1.0}),
    Analyte("Total Bilirubin", "mg/dL", ("total bilirubin", "bilirubin total", "bilirubin",
                                         "serum bilirubin"),
            {"mg/dl": 1.0, "umol/l": 1 / 17.1}),
    # ── Thyroid / vitamins / coagulation ─────────────────────────────────────
    Analyte("TSH", "uIU/mL", ("tsh", "thyroid stimulating hormone"),
            {"uiu/ml": 1.0, "miu/l": 1.0}),
    Analyte("Vitamin D", "ng/mL", ("vitamin d", "25 oh vitamin d", "vitamin d3",
                                   "25 hydroxy vitamin d"),
            {"ng/ml": 1.0, "nmol/l": 0.4006}),
    Analyte("Vitamin B12", "pg/mL", ("vitamin b12", "b12", "cobalamin"),
            {"pg/ml": 1.0, "pmol/l": 1.355}),
    Analyte("INR", "", ("inr", "pt inr"), {"": 1.0, "ratio": 1.0}, None, 5.0),
)

# Plain-English meaning of each test. Added to the searchable chunk text so lay
# questions ("cells that help my blood clot") can find the right row, and shown
# to the LLM so it can explain terms. Wording follows MedlinePlus descriptions.
DESCRIPTIONS: dict[str, str] = {
    "Hemoglobin": "oxygen-carrying protein in red blood cells; low levels mean anemia",
    "WBC": "white blood cells that fight infection",
    "Platelets": "cells that help the blood clot",
    "RBC": "red blood cells that carry oxygen",
    "Hematocrit": "share of the blood made up of red blood cells",
    "MCV": "average size of red blood cells",
    "MCH": "average amount of hemoglobin in each red blood cell",
    "MCHC": "concentration of hemoglobin in red blood cells",
    "Glucose": "blood sugar",
    "Fasting Glucose": "blood sugar measured on an empty stomach",
    "Postprandial Glucose": "blood sugar measured after a meal",
    "HbA1c": "average blood sugar over the past 3 months; used for diabetes control",
    "Creatinine": "waste product filtered by the kidneys; shows how well the kidneys work",
    "Urea": "waste product removed by the kidneys",
    "BUN": "blood urea nitrogen, a kidney function marker",
    "Sodium": "electrolyte that controls fluid balance",
    "Potassium": "electrolyte needed for heart and muscle function",
    "Chloride": "electrolyte that helps keep fluid and acid balance",
    "Uric Acid": "waste product linked to gout and kidney stones",
    "Total Cholesterol": "total fat-like substance in the blood",
    "LDL Cholesterol": "the 'bad' cholesterol that can build up in arteries",
    "HDL Cholesterol": "the 'good' cholesterol that removes other cholesterol",
    "Triglycerides": "a type of fat in the blood",
    "ALT": "liver enzyme; high levels can mean liver damage",
    "AST": "liver enzyme; high levels can mean liver or muscle damage",
    "Total Bilirubin": "yellow pigment processed by the liver",
    "TSH": "thyroid stimulating hormone; shows how the thyroid is working",
    "Vitamin D": "vitamin needed for strong bones, made by the body from sunlight",
    "Vitamin B12": "vitamin needed for nerves and red blood cells",
    "INR": "how long the blood takes to clot",
}

_BY_ALIAS: dict[str, Analyte] = {alias: a for a in CATALOG for alias in a.aliases}


def fmt_num(v: float) -> str:
    """Plain number text: no exponents ("150000", not "1.5e+05"), no float noise."""
    return f"{v:.6f}".rstrip("0").rstrip(".")


def _clean_name(raw: str) -> str:
    s = raw.lower().replace("-", " ").replace(",", " ")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def match_analyte(raw_name: str) -> Optional[Analyte]:
    """Find the catalog entry for a test name as written on a report.

    Tries the full name first; otherwise the name without its bracketed part and
    the bracketed part itself: "Haemoglobin (Hb)" -> "haemoglobin" / "hb".
    If those two point to DIFFERENT tests ("Hemoglobin (HbA1c)"), we return None
    rather than guess.
    """
    if not raw_name:
        return None
    hit = _BY_ALIAS.get(_clean_name(raw_name))
    if hit:
        return hit
    m = re.match(r"^(.*?)\((.*?)\)(.*)$", raw_name)
    if not m:
        return None
    hits = {a.name: a for a in (_BY_ALIAS.get(_clean_name(m.group(1) + m.group(3))),
                                _BY_ALIAS.get(_clean_name(m.group(2)))) if a}
    return next(iter(hits.values())) if len(hits) == 1 else None


def clean_unit(raw_unit: str) -> str:
    """Reduce the many spellings of a unit to one form: 'thousand/µL' -> '10^3/ul'."""
    u = (raw_unit or "").strip().lower()
    u = u.replace("µ", "u").replace("μ", "u").replace("³", "^3").replace(" ", "")
    u = re.sub(r"(cu\.?mm|mm\^?3|cmm)", "ul", u)             # 1 mm³ = 1 µL
    u = re.sub(r"^(cells|cell)/", "/", u)
    u = re.sub(r"^(thousand|thou|k|x10\^3|10\^3cells)/", "10^3/", u)
    u = re.sub(r"^(million|mill|m|x10\^6)/", "10^6/", u)
    u = re.sub(r"^(lakhs?|lacs?)/", "10^5/", u)
    u = re.sub(r"^x10\^", "10^", u)
    u = u.replace("gm/", "g/").replace("gm%", "g%")
    if u == "mg%":            # Indian reports: mg% means mg per 100 mL = mg/dL
        u = "mg/dl"
    return u


def to_standard_unit(analyte: Analyte, value: float, raw_unit: str) -> Optional[float]:
    """Convert a value to the analyte's standard unit, or None if the unit is unknown."""
    factor = analyte.factors.get(clean_unit(raw_unit))
    if factor is None:
        return None
    return round(value * factor, 6)   # strip float noise only; round for display elsewhere
