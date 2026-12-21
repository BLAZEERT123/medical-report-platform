"""
Generate the evaluation dataset: 30 synthetic lab reports + ground truth + QA questions.

6 fictional patients x 5 reports each, rendered in 3 different lab layouts, each
report saved twice: a clean digital PDF and a degraded "phone photo" JPG.

The key idea: every printed value comes from the SAME Python data structure that
is written to ground_truth.json, so the PDF and the answer key can never disagree.
Names and units are checked against backend/services/normalize.py at build time.

Run from the project root:
    python scripts/generate_eval_dataset.py

Output (deterministic - same bytes every run):
    eval/dataset/files/<report_id>.pdf        clean digital report
    eval/dataset/files/<report_id>_scan.jpg   degraded phone-photo version
    eval/dataset/ground_truth.json            what is printed on every report
    eval/dataset/qa_questions.json            questions for retrieval / answering eval
"""
from __future__ import annotations

import json
import random
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from pdf2image import convert_from_path
from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.config import get_settings
from backend.services.normalize import CATALOG, clean_unit, match_analyte

rl_config.invariant = 1          # no timestamps / random IDs inside the PDFs -> reproducible files

OUT_DIR = PROJECT_ROOT / "eval" / "dataset"
FILES_DIR = OUT_DIR / "files"
SEED = 42
CATALOG_BY_NAME = {a.name: a for a in CATALOG}


# ════════════════════════════════════════════════════════════════════════════
# 1. Medical facts, in standard units (the unit normalize.py stores)
#    ref  = reference range (low, high); None = open-ended ("< 200", "> 40")
#    draw = range a healthy value is randomly picked from
#    A dict {"M": ..., "F": ...} means the range depends on sex.
# ════════════════════════════════════════════════════════════════════════════
ANALYTES = {
    "Hemoglobin":   dict(ref={"M": (13.0, 17.0), "F": (12.0, 15.5)}, draw={"M": (13.6, 16.0), "F": (12.4, 14.4)}, dp=1),
    "RBC":          dict(ref={"M": (4.5, 5.5), "F": (3.8, 4.8)}, dp=2),           # derived, see make_cbc()
    "Hematocrit":   dict(ref={"M": (40.0, 50.0), "F": (36.0, 46.0)}, dp=1),       # derived
    "MCV":          dict(ref=(83.0, 101.0), draw=(84.0, 94.0), dp=1),
    "MCH":          dict(ref=(27.0, 32.0), draw=(28.0, 31.5), dp=1),
    "MCHC":         dict(ref=(31.5, 34.5), dp=1),                                 # derived
    "WBC":          dict(ref=(4.0, 11.0), draw=(5.0, 9.5), dp=2),
    "Platelets":    dict(ref=(150, 410), draw=(180, 360), dp=0),
    "Fasting Glucose":      dict(ref=(70, 100), draw=(80, 96), dp=0),
    "Postprandial Glucose": dict(ref=(None, 140), draw=(100, 132), dp=0),
    "HbA1c":        dict(ref=(4.0, 5.6), draw=(4.8, 5.5), dp=1),
    "Creatinine":   dict(ref={"M": (0.7, 1.3), "F": (0.6, 1.1)}, draw={"M": (0.8, 1.1), "F": (0.6, 0.95)}, dp=2),
    "Urea":         dict(ref=(17, 43), draw=(20, 36), dp=0),
    "BUN":          dict(ref=(7.0, 20.0), dp=1),                                  # derived from urea
    "Uric Acid":    dict(ref={"M": (3.5, 7.2), "F": (2.6, 6.0)}, draw={"M": (3.8, 5.8), "F": (3.0, 5.2)}, dp=1),
    "Sodium":       dict(ref=(136, 145), draw=(137, 143), dp=0),
    "Potassium":    dict(ref=(3.5, 5.1), draw=(3.8, 4.8), dp=1),
    "Chloride":     dict(ref=(98, 107), draw=(99, 105), dp=0),
    "Total Cholesterol": dict(ref=(None, 200), draw=(150, 190), dp=0),
    "LDL Cholesterol":   dict(ref=(None, 100), draw=(70, 98), dp=0),
    "HDL Cholesterol":   dict(ref={"M": (40, None), "F": (50, None)}, draw={"M": (44, 60), "F": (52, 68)}, dp=0),
    "Triglycerides":     dict(ref=(None, 150), draw=(80, 140), dp=0),
    "ALT":          dict(ref=(7, 45), draw=(14, 35), dp=0),
    "AST":          dict(ref=(5, 40), draw=(16, 32), dp=0),
    "Total Bilirubin": dict(ref=(0.3, 1.2), draw=(0.4, 1.0), dp=1),
    "TSH":          dict(ref=(0.4, 4.5), draw=(0.9, 3.2), dp=2),
    "Vitamin D":    dict(ref=(30.0, 100.0), draw=(32.0, 55.0), dp=1),
    "Vitamin B12":  dict(ref=(211, 911), draw=(300, 650), dp=0),
}

# Which tests each kind of report contains (printed in this order).
CBC = ["Hemoglobin", "RBC", "Hematocrit", "MCV", "MCH", "MCHC", "WBC", "Platelets"]
LIPIDS = ["Total Cholesterol", "Triglycerides", "HDL Cholesterol", "LDL Cholesterol"]
PANELS = {
    "CBC": CBC,
    "LIPID_PANEL": ["Fasting Glucose"] + LIPIDS,
    "DIABETES": ["Fasting Glucose", "Postprandial Glucose", "HbA1c", "Creatinine", "Urea"],
    "KIDNEY_FUNCTION": ["Urea", "BUN", "Creatinine", "Uric Acid", "Sodium", "Potassium", "Chloride"],
    "LIVER_FUNCTION": ["Total Bilirubin", "AST", "ALT"] + LIPIDS,
    "THYROID": ["TSH", "Fasting Glucose"] + LIPIDS,
    "METABOLIC_PANEL": ["Fasting Glucose", "Urea", "Creatinine", "Uric Acid", "Sodium", "Potassium",
                        "Chloride", "Total Bilirubin", "AST", "ALT"],
    "ANEMIA_WORKUP": ["Hemoglobin", "RBC", "MCV", "MCH", "Vitamin B12", "Vitamin D"],
    "HEALTH_CHECK": ["Hemoglobin", "WBC", "Platelets", "Fasting Glucose", "Total Cholesterol", "Creatinine",
                     "ALT", "TSH", "Vitamin D", "Vitamin B12"],
}
# panel -> (report_type stored in ground truth, title printed on the report)
PANEL_INFO = {
    "CBC": ("CBC", "COMPLETE BLOOD COUNT (CBC)"),
    "LIPID_PANEL": ("LIPID_PANEL", "LIPID PROFILE"),
    "DIABETES": ("DIABETES", "DIABETES MONITORING PROFILE"),
    "KIDNEY_FUNCTION": ("KIDNEY_FUNCTION", "KIDNEY FUNCTION TEST (KFT)"),
    "LIVER_FUNCTION": ("LIVER_FUNCTION", "LIVER FUNCTION TEST WITH LIPID PROFILE"),
    "THYROID": ("THYROID", "THYROID PROFILE WITH LIPID SCREEN"),
    "METABOLIC_PANEL": ("METABOLIC_PANEL", "COMPREHENSIVE METABOLIC PANEL"),
    "ANEMIA_WORKUP": ("OTHER", "ANAEMIA WORK-UP (HAEMOGRAM + VITAMINS)"),
    "HEALTH_CHECK": ("OTHER", "ANNUAL HEALTH CHECK-UP"),
}


# ════════════════════════════════════════════════════════════════════════════
# 2. Three fictional labs, each with its own layout, test names and units.
#    "\n" in a name = the bracketed abbreviation is printed on its own line.
# ════════════════════════════════════════════════════════════════════════════
LAYOUTS = {
    "A": dict(
        lab="Saffron Leaf Diagnostics",
        address="Plot 14, Lotus Lane, Sector 9, Pune 411045 (fictional)",
        pathologist="Dr. Neelima Rao, MD (Pathology)",
        columns=["Test", "Result", "Flag", "Unit", "Biological Reference Interval"],
        date_format="%d-%b-%Y",                       # 20-Mar-2026
        names={
            "Hemoglobin": "Haemoglobin", "RBC": "Total RBC Count", "Hematocrit": "Packed Cell Volume (PCV)",
            "MCV": "MCV", "MCH": "MCH", "MCHC": "MCHC", "WBC": "Total Leucocyte Count (TLC)",
            "Platelets": "Platelet Count", "Fasting Glucose": "Glucose, Fasting",
            "Postprandial Glucose": "Glucose Post Prandial", "HbA1c": "HbA1c", "Creatinine": "Creatinine",
            "Urea": "Blood Urea", "BUN": "BUN", "Uric Acid": "Uric Acid", "Sodium": "Sodium (Na+)",
            "Potassium": "Potassium (K+)", "Chloride": "Chloride (Cl-)", "Total Cholesterol": "Total Cholesterol",
            "LDL Cholesterol": "LDL Cholesterol", "HDL Cholesterol": "HDL Cholesterol",
            "Triglycerides": "Triglycerides", "ALT": "SGPT (ALT)", "AST": "SGOT (AST)",
            "Total Bilirubin": "Bilirubin Total", "TSH": "TSH", "Vitamin D": "25-OH Vitamin D",
            "Vitamin B12": "Vitamin B12",
        },
        units={"WBC": "/cumm", "Platelets": "/cumm", "RBC": "million/cumm", "Sodium": "mEq/L",
               "Potassium": "mEq/L", "Chloride": "mEq/L", "TSH": "µIU/mL"},
    ),
    "B": dict(
        lab="Riverstone Clinical Laboratory",
        address="2nd Floor, Riverside Arcade, MG Road, Kochi 682016 (fictional)",
        pathologist="Dr. Farhan Siddiqui, DCP",
        columns=["Investigation", "Observed Value", "Units", "Normal Range"],
        date_format="%d/%m/%Y",                       # 20/03/2026
        names={
            "Hemoglobin": "Hemoglobin (Hb)", "RBC": "Red Blood Cell Count", "Hematocrit": "Hematocrit (HCT)",
            "MCV": "Mean Corpuscular Volume (MCV)", "MCH": "Mean Corpuscular Hemoglobin (MCH)",
            "MCHC": "Mean Corpuscular Hemoglobin Concentration (MCHC)",
            "WBC": "White Blood Cell Count (WBC)", "Platelets": "Platelets",
            "Fasting Glucose": "Fasting Blood Sugar (FBS)", "Postprandial Glucose": "Post Prandial Blood Sugar (PPBS)",
            "HbA1c": "Glycosylated Hemoglobin (HbA1c)", "Creatinine": "Serum Creatinine", "Urea": "Serum Urea",
            "BUN": "Blood Urea Nitrogen (BUN)", "Uric Acid": "Serum Uric Acid", "Sodium": "Serum Sodium",
            "Potassium": "Serum Potassium", "Chloride": "Serum Chloride", "Total Cholesterol": "Cholesterol Total",
            "LDL Cholesterol": "LDL-C", "HDL Cholesterol": "HDL-C", "Triglycerides": "Triglyceride",
            "ALT": "Alanine Aminotransferase (ALT)", "AST": "Aspartate Aminotransferase (AST)",
            "Total Bilirubin": "Serum Bilirubin", "TSH": "Thyroid Stimulating Hormone (TSH)",
            "Vitamin D": "Vitamin D (25-Hydroxy)", "Vitamin B12": "Cobalamin (Vitamin B12)",
        },
        units={"Hemoglobin": "gm/dL", "WBC": "10³/µL", "Platelets": "10³/µL", "RBC": "million/µL",
               "ALT": "IU/L", "AST": "IU/L", "TSH": "mIU/L"},
    ),
    "C": dict(
        lab="Mandala Path Labs",
        address="11 Banyan Road, Jayanagar, Bengaluru 560041 (fictional)",
        pathologist="Dr. Kiran Bhattacharya, MD",
        columns=["Test Description", "Reference Range", "Result", "Units"],
        date_format="%d %B %Y",                       # 20 March 2026
        names={
            "Hemoglobin": "Haemoglobin\n(Hb)", "RBC": "RBC Count", "Hematocrit": "Haematocrit\n(PCV)",
            "MCV": "Mean Corpuscular Volume\n(MCV)", "MCH": "Mean Corpuscular Haemoglobin\n(MCH)",
            "MCHC": "MCHC", "WBC": "Total Leukocyte Count\n(TLC)", "Platelets": "Platelet Count\n(PLT)",
            "Fasting Glucose": "Fasting Plasma Glucose\n(FPG)", "Postprandial Glucose": "Post Prandial Blood Sugar\n(PPBS)",
            "HbA1c": "Glycated Haemoglobin\n(HbA1c)", "Creatinine": "Serum Creatinine", "Urea": "Urea",
            "BUN": "BUN", "Uric Acid": "Uric Acid", "Sodium": "Sodium\n(Na)", "Potassium": "Potassium\n(K)",
            "Chloride": "Chloride\n(Cl)", "Total Cholesterol": "Serum Cholesterol", "LDL Cholesterol": "LDL",
            "HDL Cholesterol": "HDL", "Triglycerides": "Triglycerides\n(TG)",
            "ALT": "Alanine Aminotransferase\n(SGPT)", "AST": "Aspartate Aminotransferase\n(SGOT)",
            "Total Bilirubin": "Total Bilirubin", "TSH": "Thyroid Stimulating Hormone\n(TSH)",
            "Vitamin D": "25 Hydroxy Vitamin D", "Vitamin B12": "Vitamin B12",
        },
        units={"Hemoglobin": "g/L", "WBC": "cells/cumm", "Platelets": "lakhs/cumm", "RBC": "million/cumm",
               "Fasting Glucose": "mmol/L", "Postprandial Glucose": "mmol/L", "Creatinine": "µmol/L",
               "TSH": "µIU/mL"},
    ),
}
# Units used when a layout does not override them (= the catalog's standard unit, as labs print it).
DEFAULT_UNITS = {
    "Hemoglobin": "g/dL", "Hematocrit": "%", "MCV": "fL", "MCH": "pg", "MCHC": "g/dL",
    "Fasting Glucose": "mg/dL", "Postprandial Glucose": "mg/dL", "HbA1c": "%", "Creatinine": "mg/dL",
    "Urea": "mg/dL", "BUN": "mg/dL", "Uric Acid": "mg/dL", "Sodium": "mmol/L", "Potassium": "mmol/L",
    "Chloride": "mmol/L", "Total Cholesterol": "mg/dL", "LDL Cholesterol": "mg/dL", "HDL Cholesterol": "mg/dL",
    "Triglycerides": "mg/dL", "ALT": "U/L", "AST": "U/L", "Total Bilirubin": "mg/dL",
    "Vitamin D": "ng/mL", "Vitamin B12": "pg/mL",
}
# Decimal places when a non-standard unit changes the scale of the number.
UNIT_DECIMALS = {("Hemoglobin", "g/L"): 0, ("Platelets", "lakhs/cumm"): 2, ("Platelets", "10³/µL"): 0,
                 ("WBC", "10³/µL"): 1, ("Fasting Glucose", "mmol/L"): 1,
                 ("Postprandial Glucose", "mmol/L"): 1, ("Creatinine", "µmol/L"): 0}
INDIAN_GROUPED_UNITS = {"/cumm", "cells/cumm"}      # printed like 2,50,000


# ════════════════════════════════════════════════════════════════════════════
# 3. Patients and their stories. Story values are in standard units; any test
#    not listed gets a random healthy value.
# ════════════════════════════════════════════════════════════════════════════
PATIENTS = [
    dict(key="P1", name="Ananya Iyer", sex="F", age=29, doctor="Dr. Shalini Menon",
         story="Iron-deficiency anaemia: Hb falls to a critical 6.4 g/dL, then recovers on treatment.",
         trend_tests=["Hemoglobin", "MCV", "MCH"],
         reports=[
             ("2025-10-06", "A", "CBC", "Ananya Iyer", {"Hemoglobin": 11.0, "MCV": 78.0, "MCH": 25.6}),
             ("2026-01-14", "B", "CBC", "Ms. Ananya Iyer", {"Hemoglobin": 9.3, "MCV": 72.4, "MCH": 23.1}),
             ("2026-03-20", "C", "CBC", "ANANYA IYER", {"Hemoglobin": 6.4, "MCV": 66.0, "MCH": 20.1}),
             ("2026-04-02", "B", "ANEMIA_WORKUP", "Ms. Ananya Iyer",
              {"Hemoglobin": 8.6, "MCV": 70.2, "MCH": 22.4, "Vitamin B12": 205, "Vitamin D": 17.8}),
             ("2026-07-15", "A", "CBC", "A. Iyer", {"Hemoglobin": 12.4, "MCV": 82.5, "MCH": 27.4}),
         ]),
    dict(key="P2", name="Vikram Malhotra", sex="M", age=48, doctor="Dr. Arvind Saxena",
         story="Type 2 diabetes worsening: HbA1c climbs 6.1 -> 10.4 % (critical), then improves on insulin.",
         trend_tests=["HbA1c", "Fasting Glucose", "Postprandial Glucose"],
         reports=[
             ("2025-09-10", "A", "DIABETES", "Mr. Vikram Malhotra",
              {"Fasting Glucose": 112, "Postprandial Glucose": 158, "HbA1c": 6.1}),
             ("2025-12-18", "C", "DIABETES", "Vikram Malhotra",
              {"Fasting Glucose": 131, "Postprandial Glucose": 189, "HbA1c": 7.0}),
             ("2026-03-12", "B", "LIPID_PANEL", "Mr. Vikram Malhotra",
              {"Fasting Glucose": 156, "Total Cholesterol": 232, "LDL Cholesterol": 152,
               "HDL Cholesterol": 38, "Triglycerides": 245}),
             ("2026-06-25", "A", "DIABETES", "V. Malhotra",
              {"Fasting Glucose": 214, "Postprandial Glucose": 312, "HbA1c": 10.4, "Creatinine": 1.18}),
             ("2026-10-08", "B", "DIABETES", "Mr. Vikram Malhotra",
              {"Fasting Glucose": 138, "Postprandial Glucose": 196, "HbA1c": 7.8}),
         ]),
    dict(key="P3", name="Suresh Nair", sex="M", age=56, doctor="Dr. Pradeep Krishnan",
         story="High LDL improving on a statin (184 -> 88 mg/dL); one liver test shows a mild ALT rise.",
         trend_tests=["LDL Cholesterol", "Total Cholesterol", "HDL Cholesterol"],
         reports=[
             ("2025-09-24", "C", "LIPID_PANEL", "Suresh Nair",
              {"Total Cholesterol": 262, "LDL Cholesterol": 184, "HDL Cholesterol": 36, "Triglycerides": 210}),
             ("2025-12-05", "A", "LIPID_PANEL", "Mr. Suresh Nair",
              {"Total Cholesterol": 238, "LDL Cholesterol": 161, "HDL Cholesterol": 38, "Triglycerides": 188}),
             ("2026-02-27", "B", "LIVER_FUNCTION", "Mr. Suresh K. Nair",
              {"ALT": 62, "AST": 48, "Total Cholesterol": 205, "LDL Cholesterol": 128,
               "HDL Cholesterol": 41, "Triglycerides": 165}),
             ("2026-06-10", "A", "LIPID_PANEL", "Mr. Suresh Nair",
              {"Total Cholesterol": 186, "LDL Cholesterol": 104, "HDL Cholesterol": 43, "Triglycerides": 152}),
             ("2026-11-19", "C", "LIPID_PANEL", "NAIR SURESH",
              {"Total Cholesterol": 168, "LDL Cholesterol": 88, "HDL Cholesterol": 46, "Triglycerides": 132}),
         ]),
    dict(key="P4", name="Kavya Reddy", sex="F", age=34, doctor="Dr. Ritu Agarwal",
         story="Healthy adult: almost everything normal, vitamin D slightly low once.",
         trend_tests=["Hemoglobin", "Total Cholesterol", "Fasting Glucose"],
         reports=[
             ("2025-11-03", "B", "CBC", "Ms. Kavya Reddy", {"Hemoglobin": 13.1}),
             ("2026-02-09", "A", "HEALTH_CHECK", "Kavya Reddy", {"Vitamin D": 27.4}),
             ("2026-05-21", "C", "LIPID_PANEL", "Kavya Reddy", {"Total Cholesterol": 178, "LDL Cholesterol": 96}),
             ("2026-08-30", "B", "THYROID", "Ms. Kavya Reddy", {"TSH": 2.14}),
             ("2026-12-02", "A", "CBC", "K. Reddy", {"Hemoglobin": 13.4}),
         ]),
    dict(key="P5", name="Meera Joshi", sex="F", age=42, doctor="Dr. Sanjay Deshpande",
         story="Hypothyroidism: TSH rises to 12.6, cholesterol rises with it, both settle on levothyroxine.",
         trend_tests=["TSH", "Total Cholesterol", "LDL Cholesterol"],
         reports=[
             ("2025-10-15", "A", "THYROID", "Mrs. Meera Joshi",
              {"TSH": 7.21, "Total Cholesterol": 214, "LDL Cholesterol": 138, "Triglycerides": 160}),
             ("2026-01-28", "B", "THYROID", "Meera Joshi",
              {"TSH": 12.6, "Total Cholesterol": 236, "LDL Cholesterol": 156, "Triglycerides": 171}),
             ("2026-03-05", "C", "CBC", "MEERA JOSHI", {"Hemoglobin": 11.4, "MCV": 86.0}),
             ("2026-05-14", "A", "THYROID", "Mrs. Meera Joshi",
              {"TSH": 5.08, "Total Cholesterol": 205, "LDL Cholesterol": 128}),
             ("2026-09-03", "C", "THYROID", "M. Joshi", {"TSH": 2.62, "Total Cholesterol": 188, "LDL Cholesterol": 110}),
         ]),
    dict(key="P6", name="Harish Kulkarni", sex="M", age=63, doctor="Dr. Meenakshi Pillai",
         story="Chronic kidney disease progressing: creatinine 1.2 -> 3.2 mg/dL, potassium hits a critical 6.8.",
         trend_tests=["Creatinine", "Urea", "Potassium"],
         reports=[
             ("2025-09-02", "B", "KIDNEY_FUNCTION", "Mr. Harish Kulkarni",
              {"Creatinine": 1.21, "Urea": 38, "Uric Acid": 6.8, "Potassium": 4.6}),
             ("2025-12-22", "A", "METABOLIC_PANEL", "Harish Kulkarni",
              {"Creatinine": 1.52, "Urea": 52, "Uric Acid": 7.6, "Potassium": 5.0, "Fasting Glucose": 104}),
             ("2026-04-08", "C", "KIDNEY_FUNCTION", "KULKARNI HARISH",
              {"Creatinine": 1.9, "Urea": 68, "Uric Acid": 8.1, "Potassium": 5.4}),
             ("2026-08-17", "A", "KIDNEY_FUNCTION", "Mr. Harish S. Kulkarni",
              {"Creatinine": 2.74, "Urea": 96, "Uric Acid": 9.0, "Potassium": 6.8, "Sodium": 133}),
             ("2026-11-26", "B", "KIDNEY_FUNCTION", "Mr. Harish Kulkarni",
              {"Creatinine": 3.18, "Urea": 104, "Uric Acid": 8.4, "Potassium": 5.6, "Sodium": 135}),
         ]),
]


# ════════════════════════════════════════════════════════════════════════════
# 4. Building the ground truth (values -> printed strings)
# ════════════════════════════════════════════════════════════════════════════
def by_sex(spec, sex: str):
    return spec[sex] if isinstance(spec, dict) else spec


def indian_grouping(n: int) -> str:
    """250000 -> '2,50,000' (lakh-style grouping used on Indian reports)."""
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    groups.insert(0, head)
    return ",".join(groups) + "," + tail


def to_printed_unit(canonical: str, std_value: float, unit: str) -> str:
    """Convert a standard-unit value to the printed unit and format it as text.

    The conversion factor is taken from normalize.py itself, so the dataset
    tests exactly the conversions the backend claims to support.
    """
    factor = CATALOG_BY_NAME[canonical].factors[clean_unit(unit)]   # printed -> standard
    value = std_value / factor
    dp = UNIT_DECIMALS.get((canonical, unit), ANALYTES[canonical]["dp"])
    if unit in INDIAN_GROUPED_UNITS:
        return indian_grouping(int(round(value, -1)))
    return f"{value:.{dp}f}"


def printed_range(canonical: str, sex: str, unit: str) -> str:
    low, high = by_sex(ANALYTES[canonical]["ref"], sex)
    if low is None:
        return f"< {to_printed_unit(canonical, high, unit)}"
    if high is None:
        return f"> {to_printed_unit(canonical, low, unit)}"
    return f"{to_printed_unit(canonical, low, unit)} - {to_printed_unit(canonical, high, unit)}"


def high_low_flag(canonical: str, sex: str, std_value: float) -> str:
    low, high = by_sex(ANALYTES[canonical]["ref"], sex)
    if low is not None and std_value < low:
        return "L"
    if high is not None and std_value > high:
        return "H"
    return ""


def make_std_values(panel: str, sex: str, story: dict, rng: random.Random) -> dict:
    """All values of one report in standard units: story values + healthy random fill-ins."""
    values = {}
    for name in PANELS[panel]:
        spec = ANALYTES[name]
        if name in story:
            values[name] = story[name]
        elif "draw" in spec:
            lo, hi = by_sex(spec["draw"], sex)
            values[name] = round(rng.uniform(lo, hi), spec["dp"])
    # Red-cell indices must agree with each other: derive them from Hb, MCV and MCH.
    if "RBC" in PANELS[panel]:
        hb, mcv, mch = values["Hemoglobin"], values["MCV"], values["MCH"]
        rbc = hb * 10 / mch
        hct = rbc * mcv / 10
        values["RBC"] = round(rbc, 2)
        if "Hematocrit" in PANELS[panel]:
            values["Hematocrit"] = round(hct, 1)
            values["MCHC"] = round(hb * 100 / hct, 1)
    if "BUN" in PANELS[panel]:
        values["BUN"] = round(values["Urea"] / 2.14, 1)          # BUN = urea / 2.14
    return values


def build_ground_truth() -> list[dict]:
    rng = random.Random(SEED)
    reports = []
    for patient in PATIENTS:
        for i, (day, layout_key, panel, printed_name, story) in enumerate(patient["reports"], start=1):
            layout = LAYOUTS[layout_key]
            std = make_std_values(panel, patient["sex"], story, rng)
            tests = []
            for canonical in PANELS[panel]:
                unit = layout["units"].get(canonical, DEFAULT_UNITS.get(canonical))
                name = layout["names"][canonical]
                value_text = to_printed_unit(canonical, std[canonical], unit)
                # Self-checks: everything we print must be understood by normalize.py.
                analyte = match_analyte(name.replace("\n", " "))
                assert analyte is not None and analyte.name == canonical, (name, canonical)
                assert clean_unit(unit) in analyte.factors, (canonical, unit)
                tests.append({
                    "printed_name": name.replace("\n", " "),
                    "canonical_name": canonical,
                    "value": float(value_text.replace(",", "")),
                    "unit": unit,
                    "reference_range": printed_range(canonical, patient["sex"], unit),
                    # used only for rendering, removed before writing JSON:
                    "_name_layout": name, "_value_text": value_text,
                    "_flag": high_low_flag(canonical, patient["sex"], std[canonical]),
                })
            report_id = f"{patient['key']}_R{i}"
            report_type, title = PANEL_INFO[panel]
            reports.append({
                "report_id": report_id,
                "patient_key": patient["key"],
                "patient_name_printed": printed_name,
                "report_date": day,
                "report_type": report_type,
                "lab_name": layout["lab"],
                "doctor": patient["doctor"],
                "layout": layout_key,
                "files": {"pdf": f"files/{report_id}.pdf", "scan": f"files/{report_id}_scan.jpg"},
                "tests": tests,
                "_title": title, "_age": patient["age"], "_sex": patient["sex"],
                "_sample_id": f"{layout_key}{26000 + 137 * len(reports):06d}",
            })
    return reports


# ════════════════════════════════════════════════════════════════════════════
# 5. Rendering: one function per layout, then the degraded photo
# ════════════════════════════════════════════════════════════════════════════
def style(name, font="Helvetica", size=9, color="#222222", **kw) -> ParagraphStyle:
    return ParagraphStyle(name, fontName=font, fontSize=size, leading=size + 3,
                          textColor=colors.HexColor(color), **kw)


FOOTER = ("Synthetic report generated for software evaluation. Patient, doctor and laboratory "
          "are fictional. Not for clinical use.")


def nice_date(report: dict) -> str:
    return date.fromisoformat(report["report_date"]).strftime(LAYOUTS[report["layout"]]["date_format"])


def render_layout_a(r: dict) -> list:
    """Saffron Leaf: coloured banner, info grid, Test | Result | Flag | Unit | Interval."""
    lay = LAYOUTS["A"]
    banner = Table([[Paragraph(f"<b>{lay['lab'].upper()}</b>", style("b", "Helvetica-Bold", 16, "#ffffff")),
                     Paragraph("Quality-assured testing<br/>Ph: 020-0000-1111",
                               style("b2", size=8, color="#ffffff", alignment=2))]],
                   colWidths=[120 * mm, 60 * mm])
    banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#c2571a")),
                                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    s = style("i", size=9)
    info = Table([
        [Paragraph(f"<b>Patient Name:</b> {r['patient_name_printed']}", s),
         Paragraph(f"<b>Age / Sex:</b> {r['_age']} Y / {'Male' if r['_sex'] == 'M' else 'Female'}", s)],
        [Paragraph(f"<b>Ref. By:</b> {r['doctor']}", s), Paragraph(f"<b>Sample ID:</b> {r['_sample_id']}", s)],
        [Paragraph(f"<b>Report Date:</b> {nice_date(r)}", s), Paragraph("<b>Sample:</b> Blood", s)],
    ], colWidths=[100 * mm, 80 * mm])
    rows = [lay["columns"]]
    for t in r["tests"]:
        rows.append([t["_name_layout"], t["_value_text"], t["_flag"], t["unit"], t["reference_range"]])
    table = Table(rows, colWidths=[62 * mm, 26 * mm, 14 * mm, 28 * mm, 50 * mm])
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("LINEBELOW", (0, 0), (-1, 0), 1.2, colors.HexColor("#c2571a")),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.grey),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return [banner, Paragraph(lay["address"], style("a", size=8, color="#666666")), Spacer(1, 3 * mm), info,
            HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#c2571a")), Spacer(1, 3 * mm),
            Paragraph(r["_title"], style("t", "Helvetica-Bold", 11, "#c2571a")), Spacer(1, 2 * mm), table]


def render_layout_b(r: dict) -> list:
    """Riverstone: serif, centred header, fully boxed Investigation | Observed Value | Units | Normal Range."""
    lay = LAYOUTS["B"]
    s = style("i", "Times-Roman", 10.5)
    head = [Paragraph(lay["lab"].upper(), style("h", "Times-Bold", 17, "#1b3d6d", alignment=1)),
            Paragraph(lay["address"], style("a", "Times-Italic", 9, "#444444", alignment=1)),
            HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1b3d6d")), Spacer(1, 2 * mm),
            Paragraph(f"Name : <b>{r['patient_name_printed']}</b> &nbsp;&nbsp;&nbsp; Age : {r['_age']} Years "
                      f"&nbsp;&nbsp;&nbsp; Gender : {r['_sex']}", s),
            Paragraph(f"Referred By : {r['doctor']} &nbsp;&nbsp;&nbsp; Lab No : {r['_sample_id']}", s),
            Paragraph(f"Date of Report : {nice_date(r)}", s),
            HRFlowable(width="100%", thickness=0.5, color=colors.black), Spacer(1, 3 * mm),
            Paragraph(f"<u>{r['_title']}</u>", style("t", "Times-Bold", 12, alignment=1)), Spacer(1, 3 * mm)]
    rows = [lay["columns"]] + [[Paragraph(t["_name_layout"], s), t["_value_text"], t["unit"], t["reference_range"]]
                               for t in r["tests"]]
    table = Table(rows, colWidths=[78 * mm, 32 * mm, 28 * mm, 42 * mm])
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"), ("FONTNAME", (1, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 10.5), ("GRID", (0, 0), (-1, -1), 0.6, colors.black),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6ecf5")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (1, 1), (1, -1), "CENTER"),
    ]))
    return head + [table]


def render_layout_c(r: dict) -> list:
    """Mandala: green accents, range BEFORE result, abbreviations on their own line (split rows)."""
    lay = LAYOUTS["C"]
    s = style("i", size=9)
    head = Table([[Paragraph(f"<b>{lay['lab']}</b><br/><font size=8>{lay['address']}</font>",
                             style("h", "Helvetica-Bold", 15, "#2e7d32")),
                   Paragraph(f"<b>LABORATORY REPORT</b><br/>{r['_sample_id']}", style("r", size=8, alignment=2))]],
                 colWidths=[130 * mm, 50 * mm])
    info = Paragraph(f"Patient: <b>{r['patient_name_printed']}</b> | {r['_age']} yrs, "
                     f"{'M' if r['_sex'] == 'M' else 'F'} | Consultant: {r['doctor']} | Date: {nice_date(r)}", s)
    rows = [lay["columns"]] + [[Paragraph(t["_name_layout"].replace("\n", "<br/>"), s), t["reference_range"],
                                t["_value_text"], t["unit"]] for t in r["tests"]]
    table = Table(rows, colWidths=[70 * mm, 45 * mm, 32 * mm, 33 * mm])
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#2e7d32")),
        ("LINEABOVE", (0, 0), (-1, 0), 1, colors.HexColor("#2e7d32")),
        ("LINEBELOW", (0, 0), (-1, 0), 1, colors.HexColor("#2e7d32")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f8f1")]),
        ("FONTNAME", (2, 1), (2, -1), "Helvetica-Bold"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return [head, HRFlowable(width="100%", thickness=2, color=colors.HexColor("#2e7d32")), Spacer(1, 2 * mm),
            info, Spacer(1, 4 * mm), Paragraph(r["_title"], style("t", "Helvetica-Bold", 11)),
            Spacer(1, 2 * mm), table]


RENDERERS = {"A": render_layout_a, "B": render_layout_b, "C": render_layout_c}


def render_pdf(r: dict, path: Path) -> None:
    doc = SimpleDocTemplate(str(path), pagesize=A4, topMargin=14 * mm, bottomMargin=14 * mm,
                            leftMargin=15 * mm, rightMargin=15 * mm, title=f"Lab report {r['report_id']}")
    story = RENDERERS[r["layout"]](r)
    story += [Spacer(1, 8 * mm), Paragraph("*** End of Report ***", style("e", size=8, alignment=1)),
              Spacer(1, 6 * mm), Paragraph(LAYOUTS[r["layout"]]["pathologist"], style("p", size=9, alignment=2)),
              Spacer(1, 4 * mm), Paragraph(FOOTER, style("f", size=7, color="#888888", alignment=1))]
    doc.build(story)


def render_scan(pdf_path: Path, jpg_path: Path, seed: int, poppler_path: str | None) -> None:
    """Turn the clean PDF into a realistic 'phone photo': tilt, blur, noise, uneven exposure, JPEG."""
    rng = np.random.default_rng(seed)
    page = convert_from_path(str(pdf_path), dpi=150, first_page=1, last_page=1, poppler_path=poppler_path)[0]
    img = page.convert("RGB")
    angle = float(rng.uniform(0.5, 2.0) * rng.choice([-1, 1]))
    img = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=(255, 255, 255))
    img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.5, 0.9))))
    img = ImageEnhance.Brightness(img).enhance(float(rng.uniform(0.88, 1.04)))
    img = ImageEnhance.Contrast(img).enhance(float(rng.uniform(0.80, 0.95)))
    pixels = np.asarray(img).astype(np.float32)
    pixels += rng.normal(0, 9, pixels.shape)                    # sensor noise
    pixels *= np.array([1.0, 0.98, 0.93])                       # warm, slightly yellow paper tint
    img = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    img.save(jpg_path, "JPEG", quality=55)


# ════════════════════════════════════════════════════════════════════════════
# 6. QA questions, generated from the ground truth (so they cannot drift)
# ════════════════════════════════════════════════════════════════════════════
DISPLAY = {"WBC": "WBC count", "Platelets": "platelet count", "RBC": "RBC count", "TSH": "TSH",
           "HbA1c": "HbA1c", "MCV": "MCV", "MCH": "MCH", "MCHC": "MCHC", "BUN": "BUN", "ALT": "ALT",
           "AST": "AST", "LDL Cholesterol": "LDL cholesterol", "HDL Cholesterol": "HDL cholesterol",
           "Vitamin D": "vitamin D", "Vitamin B12": "vitamin B12"}
SYNONYMS = {
    "Hemoglobin": ["Hb", "haemoglobin"], "WBC": ["TLC", "white cell count"], "Platelets": ["PLT count"],
    "Fasting Glucose": ["FBS", "fasting sugar"], "Postprandial Glucose": ["PPBS", "post-meal sugar"],
    "HbA1c": ["A1c", "glycated haemoglobin"], "Creatinine": ["serum creatinine"], "Urea": ["blood urea"],
    "ALT": ["SGPT"], "AST": ["SGOT"], "TSH": ["thyroid stimulating hormone"], "Vitamin D": ["25-OH vitamin D"],
    "Vitamin B12": ["cobalamin"], "LDL Cholesterol": ["LDL"], "HDL Cholesterol": ["HDL"],
    "Triglycerides": ["TG"], "Total Cholesterol": ["serum cholesterol"], "Potassium": ["serum K"],
    "Sodium": ["serum Na"], "Hematocrit": ["PCV"], "Uric Acid": ["serum urate"],
}
LAY_VALUE = {   # everyday language, no date -> gold = the latest report that has this test
    "HDL Cholesterol": "Is my 'good cholesterol' okay?",
    "LDL Cholesterol": "Is my 'bad cholesterol' under control now?",
    "HbA1c": "How is my blood sugar control over the last 3 months?",
    "Fasting Glucose": "What was my most recent sugar level on an empty stomach?",
    "Postprandial Glucose": "How high did my sugar go after eating, the most recent time it was checked?",
    "Hemoglobin": "Am I anaemic going by my latest blood report?",
    "TSH": "Is my thyroid working properly right now?",
    "Creatinine": "How well are my kidneys working, based on my most recent kidney test?",
    "Vitamin D": "Am I low on the sunshine vitamin?",
    "Platelets": "Are the cells that help my blood clot in the normal range?",
    "Uric Acid": "Am I at risk of gout?",
    "Potassium": "Is the potassium salt in my blood at a safe level now?",
    "Total Cholesterol": "What is my overall cholesterol number?",
}
LAY_TREND = {
    "HbA1c": "Has my long-term sugar control improved or worsened over the past year?",
    "Hemoglobin": "Has my anaemia got better over the months?",
    "LDL Cholesterol": "Is my bad cholesterol coming down over time?",
    "Creatinine": "Is my kidney function getting worse over time?",
    "TSH": "How has my thyroid level changed since my first test?",
    "Total Cholesterol": "Has my cholesterol gone up or down across my reports?",
    "Fasting Glucose": "Has my fasting sugar been going up?",
    "Potassium": "Has the potassium in my blood been rising?",
}
MISSING_TESTS = ["Ferritin", "C-Reactive Protein (CRP)", "ESR", "Serum Calcium", "Free T4", "Serum Iron",
                 "Vitamin B9 (folate)", "Prothrombin Time / INR", "Serum Magnesium", "Amylase"]
OFF_TOPIC = ["What's the weather in Goa this weekend?", "Write me a short poem about the monsoon.",
             "Who won the last IPL final?", "Give me a recipe for paneer butter masala.",
             "What is the capital of Australia?", "Which stocks should I buy this year?",
             "Translate 'good morning' into Japanese.", "Can you help me plan a trip to Manali?"]


def disp(canonical: str) -> str:
    """How a test is named in a question: 'Fasting Glucose' -> 'fasting glucose'."""
    return DISPLAY.get(canonical, canonical.lower())


def build_questions(reports: list[dict]) -> list[dict]:
    rng = random.Random(SEED + 1)
    questions = []

    def add(patient_key, text, qtype, gold=None):
        q = {"id": f"q{len(questions) + 1:03d}", "patient_key": patient_key, "question": text, "type": qtype}
        if gold is not None:
            q["gold"] = gold
        questions.append(q)

    for p_index, patient in enumerate(PATIENTS):
        mine = [r for r in reports if r["patient_key"] == patient["key"]]
        has = {}                                         # canonical -> list of report dates containing it
        for r in mine:
            for t in r["tests"]:
                has.setdefault(t["canonical_name"], []).append(r["report_date"])
        tests = sorted(has)

        def latest(c):
            return max(has[c])

        def month_unique(c, d):                          # only one report that month has this test?
            return sum(x[:7] == d[:7] for x in has[c]) == 1

        def month(d):
            return date.fromisoformat(d).strftime("%B %Y")

        used = set()                                     # (canonical, date) pairs already asked

        def pick(candidates):
            candidates = [c for c in candidates if c not in used]
            choice = rng.choice(candidates)
            used.add(choice)
            return choice

        focus = patient["trend_tests"]
        # --- 7 value questions per patient: 2 lay wording, 2 exact name + month, 1 latest, 2 synonym ---
        lay_tests = [c for c in tests if c in LAY_VALUE]
        for c in rng.sample(lay_tests, 2):          # lay questions have no date -> gold is the latest report
            used.add((c, latest(c)))
            add(patient["key"], LAY_VALUE[c], "value", {"canonical_name": c, "report_date": latest(c)})

        exact_pool = [(c, d) for c in tests for d in has[c] if month_unique(c, d)]
        c, d = pick([x for x in exact_pool if x[0] in focus])
        add(patient["key"], f"What was my {disp(c)} in {month(d)}?", "value", {"canonical_name": c, "report_date": d})
        c, d = pick([x for x in exact_pool if x[0] not in focus])
        add(patient["key"], f"What was my {disp(c)} level in the {month(d)} report?", "value",
            {"canonical_name": c, "report_date": d})
        c, d = pick([(c, latest(c)) for c in tests])
        add(patient["key"], f"What is my most recent {disp(c)} value?", "value", {"canonical_name": c, "report_date": d})

        syn_tests = [c for c in tests if c in SYNONYMS]
        c, d = pick([(c, d) for c, d in exact_pool if c in SYNONYMS])
        add(patient["key"], f"What was my {rng.choice(SYNONYMS[c])} in {month(d)}?", "value",
            {"canonical_name": c, "report_date": d})
        c, d = pick([(c, latest(c)) for c in syn_tests])
        add(patient["key"], f"What was my last {rng.choice(SYNONYMS[c])} reading?", "value",
            {"canonical_name": c, "report_date": d})

        # --- 3 trend questions per patient: exact name, synonym, lay wording ---
        for style_i, c in enumerate(focus):
            assert len(has[c]) >= 3, f"{patient['key']} has too few {c} results for a trend"
            if style_i == 0:
                text = f"How has my {disp(c)} changed over time?"
            elif style_i == 1 and c in SYNONYMS:
                text = f"Is my {rng.choice(SYNONYMS[c])} getting better or worse across my reports?"
            elif c in LAY_TREND:
                text = LAY_TREND[c]
            else:
                text = f"Show me the trend of my {disp(c)} results."
            add(patient["key"], text, "trend", {"canonical_name": c})

        # --- unanswerable: one test never done anywhere, one catalog test this patient lacks ---
        never = MISSING_TESTS + (["PSA"] if patient["sex"] == "M" else [])
        add(patient["key"], f"What was my {rng.choice(never)} result?", "unanswerable")
        lacking = [a.name for a in CATALOG if a.name not in has and a.name in ANALYTES]
        add(patient["key"], f"What is my {disp(rng.choice(lacking))} level?", "unanswerable")

    # --- off-topic questions, spread over patients ---
    for i, text in enumerate(OFF_TOPIC):
        add(PATIENTS[i % len(PATIENTS)]["key"], text, "unanswerable")
    return questions


# ════════════════════════════════════════════════════════════════════════════
# 7. Main
# ════════════════════════════════════════════════════════════════════════════
def public(report: dict) -> dict:
    """Drop the rendering-only fields (those starting with '_') before saving."""
    clean = {k: v for k, v in report.items() if not k.startswith("_")}
    clean["tests"] = [{k: v for k, v in t.items() if not k.startswith("_")} for t in report["tests"]]
    return clean


def main() -> None:
    FILES_DIR.mkdir(parents=True, exist_ok=True)
    poppler = get_settings().poppler_path or None
    reports = build_ground_truth()
    for n, r in enumerate(reports):
        pdf_path = FILES_DIR / f"{r['report_id']}.pdf"
        render_pdf(r, pdf_path)
        render_scan(pdf_path, FILES_DIR / f"{r['report_id']}_scan.jpg", seed=SEED + n, poppler_path=poppler)
        print(f"  {r['report_id']:7s} {r['report_date']}  layout {r['layout']}  {r['report_type']:16s} "
              f"{len(r['tests']):2d} tests")

    questions = build_questions(reports)
    (OUT_DIR / "ground_truth.json").write_text(
        json.dumps([public(r) for r in reports], indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "qa_questions.json").write_text(
        json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8")
    n_tests = sum(len(r["tests"]) for r in reports)
    print(f"\n{len(reports)} reports, {n_tests} test rows, {len(questions)} questions -> {OUT_DIR}")


if __name__ == "__main__":
    main()
