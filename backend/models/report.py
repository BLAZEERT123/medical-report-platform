"""
Pydantic models for structured report data.
These are the strict schemas that the LLM must populate via PydanticOutputParser.
"""
from __future__ import annotations

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator
import re


class TestStatus(str, Enum):
    NORMAL = "NORMAL"
    BORDERLINE = "BORDERLINE"
    ABNORMAL = "ABNORMAL"
    CRITICAL = "CRITICAL"
    UNKNOWN = "UNKNOWN"


class ReportType(str, Enum):
    CBC = "CBC"                          # Complete Blood Count
    METABOLIC_PANEL = "METABOLIC_PANEL"  # BMP / CMP
    LIPID_PANEL = "LIPID_PANEL"
    THYROID = "THYROID"
    LIVER_FUNCTION = "LIVER_FUNCTION"
    KIDNEY_FUNCTION = "KIDNEY_FUNCTION"
    DIABETES = "DIABETES"
    PRESCRIPTION = "PRESCRIPTION"
    DISCHARGE_SUMMARY = "DISCHARGE_SUMMARY"
    OTHER = "OTHER"


class TestResult(BaseModel):
    """A single lab test result extracted from the report."""

    name: str = Field(description="Name of the test (e.g., Hemoglobin, Glucose)")
    value: float = Field(description="Numeric measured value")
    unit: str = Field(description="Unit of measurement (e.g., g/dL, mg/dL, %)")
    reference_range: str = Field(
        description="Reference/normal range as string (e.g., '13-17', '<100', '>40')"
    )
    # Status is intentionally left as UNKNOWN — will be overwritten by rule-based flagging
    status: TestStatus = Field(
        default=TestStatus.UNKNOWN,
        description="Flagging status — do NOT set this; it is determined by rule-based logic",
    )
    # Filled in by Python after extraction (never by the LLM)
    canonical_name: Optional[str] = None   # e.g. "Hb" -> "Hemoglobin"
    value_std: Optional[float] = None      # value converted to the standard unit
    unit_std: Optional[str] = None
    verified: Optional[bool] = None        # value found in the source text? (see verification)
    unit_verified: Optional[bool] = None   # unit found next to it?
    range_verified: Optional[bool] = None  # reference range found next to it?


class ReportData(BaseModel):
    """Top-level structured representation of an uploaded medical report."""

    patient: str = Field(description="Patient full name as it appears on the report")
    report_date: Optional[str] = Field(default=None,
                                       description="Report date in YYYY-MM-DD format, or null")
    report_type: ReportType = Field(
        description="Type of medical report (CBC, METABOLIC_PANEL, etc.)"
    )
    lab_name: Optional[str] = Field(
        default=None, description="Name of the laboratory or hospital"
    )
    doctor: Optional[str] = Field(
        default=None, description="Referring doctor's name if present"
    )
    tests: List[TestResult] = Field(description="List of all test results found in the report")

    @field_validator("report_date", mode="before")
    @classmethod
    def validate_date_format(cls, v) -> Optional[str]:
        """Return a real YYYY-MM-DD date or None — never an unparseable string,
        because 'latest report' logic compares dates."""
        import datetime
        if not v or not isinstance(v, str):
            return None
        v = v.strip()
        # Indian reports write day first, so 05/03/2026 is 5 March.
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d-%b-%Y", "%d %b %Y",
                    "%d %B %Y", "%B %d, %Y", "%b %d, %Y"):
            try:
                return datetime.datetime.strptime(v, fmt).strftime("%Y-%m-%d")
            except ValueError:
                continue
        return None


# ──────────────────────────────────────────────
# API Response models
# ──────────────────────────────────────────────

class OCRResult(BaseModel):
    text: str
    confidence: float   # 0–100
    page_count: int
    warning: bool       # True if confidence < threshold


class ParsedReportResponse(BaseModel):
    report_id: int
    patient_id: int
    name_mismatch: bool = False  # name printed on the report differs from the chosen profile
    ocr: OCRResult
    structured: ReportData
    summary: str           # LLM-generated plain-language summary
    urgency: bool          # True if any CRITICAL values found
    ocr_warning: bool      # Surfaces the OCR warning at response level


class RetrievedChunk(BaseModel):
    id: str                # evidence id shown to the LLM: "R1".. (report) / "S1".. (reference)
    source_type: str       # "report" | "reference"
    source_name: str       # e.g. "Your CBC report (2024-01-15)" or "MedlinePlus: Anemia"
    source_url: Optional[str] = None
    snippet: str
    score: float           # cosine similarity to the question
    metadata: dict = {}


class SourceCitation(BaseModel):
    """An evidence chunk the answer actually cited (verified in code)."""
    id: str
    title: str
    url: Optional[str] = None
    snippet: str
    score: float
    source_type: str       # "report" | "reference"


class QAResponse(BaseModel):
    question: str
    rewritten_query: Optional[str] = None  # standalone version of a follow-up question
    report_chunks: List[RetrievedChunk]    # Store A evidence
    reference_chunks: List[RetrievedChunk] # Store B evidence
    answer: str
    refused: bool = False                  # True when the system declined to answer
    grounded: bool = False                 # answered AND cited at least one valid evidence id
    source_citations: List[SourceCitation] = []
    invalid_citations: List[str] = []      # ids the LLM cited that were never retrieved
    unsupported_numbers: List[float] = []  # numbers in the answer missing from cited evidence
    top_similarity: float = 0.0            # best evidence similarity (input to the gate)
    latency_ms: Optional[int] = None
