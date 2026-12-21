"""
Upload Router — POST /reports/upload

Pipeline for one uploaded file:
  1. Fingerprint (SHA-256) — reject a re-upload of the same file for the same patient
  2. Text extraction (pypdf for digital PDFs, Tesseract OCR for scans/photos)
  3. Structured extraction (LLM -> strict Pydantic schema)
  4. Source verification + normalization + rule-based flagging (pure Python, no LLM)
  5. Plain-language summary (LLM narrates the already-computed flags)
  6. Persist to SQLite, then index the patient's results and recomputed trends
     (if indexing fails, the save is rolled back so the upload can be retried)

Note: this is a local, single-user demo — there is no login. Patient scoping
protects against mixing data up, not against a malicious client.

Endpoints are plain `def` (not `async def`) on purpose: OCR and LLM calls are
blocking, and FastAPI runs plain `def` endpoints in a thread pool, so one slow
upload does not freeze the server for everyone else.
"""
from __future__ import annotations

import logging
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from sqlalchemy.exc import IntegrityError

from backend.models.report import ParsedReportResponse, ReportData
from backend.routers.patients import _require_patient
from backend.services import (
    chroma_service,
    extraction_service,
    flagging_service,
    ocr_service,
    store_service,
    summary_service,
    verification,
)
from backend.services.trends import compute_trends, trend_sentence
from backend.utils.errors import AI_BUSY_MESSAGE, is_provider_busy
from backend.utils.timing import collector as timing_collector

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/reports", tags=["reports"])

_ALLOWED_SUFFIXES = {"pdf", "png", "jpg", "jpeg", "tiff", "bmp"}
_MAX_BYTES = 15 * 1024 * 1024


def _names_match(profile_name: str, name_on_report: str) -> bool:
    """Loose comparison: every word of the profile name appears on the report."""
    if not name_on_report or name_on_report.strip().lower() == "unknown":
        return True  # nothing to compare against
    report_words = set(name_on_report.lower().replace(".", " ").split())
    return all(w in report_words for w in profile_name.lower().split())


@router.post("/upload", response_model=ParsedReportResponse)
def upload_report(patient_id: int = Form(...), file: UploadFile = File(...)):
    """Upload a PDF or image lab report for a patient profile."""
    patient = _require_patient(patient_id)
    filename = file.filename or "upload"
    if filename.lower().rsplit(".", 1)[-1] not in _ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400,
                            detail="Unsupported file type. Please upload a PDF or image.")

    file_bytes = file.file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(file_bytes) > _MAX_BYTES:
        raise HTTPException(status_code=413, detail="File is larger than 15 MB.")

    # ── 1. Duplicate check ────────────────────────────────────────────────────
    sha256 = store_service.file_fingerprint(file_bytes)
    existing = store_service.find_duplicate(patient_id, sha256)
    if existing is not None:
        raise HTTPException(status_code=409, detail={
            "message": "This file was already uploaded for this patient.",
            "report_id": existing,
        })

    # ── 2. Text extraction ────────────────────────────────────────────────────
    try:
        ocr_result = ocr_service.extract_text_from_file(file_bytes, filename)
    except ocr_service.TooManyPages as exc:
        raise HTTPException(status_code=413, detail=str(exc))
    except Exception as exc:
        logger.error("OCR failed for '%s': %s", filename, exc)
        raise HTTPException(status_code=422, detail="Could not read text from this file. "
                                                    "Is it a valid PDF or image?")
    if not ocr_result.text.strip():
        raise HTTPException(status_code=422, detail="No text could be read from this file. "
                                                    "Please upload a clearer image.")

    # ── 3. Structured extraction ──────────────────────────────────────────────
    try:
        structured: ReportData = extraction_service.extract_structured_data(ocr_result.text)
    except ValueError as exc:
        logger.error("Extraction failed for '%s': %s", filename, exc)
        if is_provider_busy(exc):        # not the file's fault
            raise HTTPException(status_code=503, detail=AI_BUSY_MESSAGE)
        raise HTTPException(status_code=422, detail="Could not find lab results in this file.")

    # ── 4. Verify against source text, normalize, flag (all deterministic) ───
    verified = verification.verify_report(structured, ocr_result.text)
    flagged = flagging_service.flag_report(verified)

    # ── 5. Summary ────────────────────────────────────────────────────────────
    try:
        summary_text = summary_service.generate_summary(flagged)
    except Exception as exc:
        logger.warning("Summary generation failed: %s", exc)
        summary_text = "Summary unavailable — please review the structured findings below."

    # ── 6. Persist + index ────────────────────────────────────────────────────
    # Save, then index. If indexing fails we undo the save, so the report is never
    # stored-but-unsearchable and the user can simply upload the file again.
    try:
        report_id = store_service.save_report(patient_id, sha256, flagged, summary_text)
    except IntegrityError:   # the same file was saved by a simultaneous request
        raise HTTPException(status_code=409, detail={
            "message": "This file was already uploaded for this patient.",
            "report_id": store_service.find_duplicate(patient_id, sha256),
        })
    try:
        chroma_service.index_report(flagged, report_id, patient_id)
        trends = compute_trends(store_service.get_test_history(patient_id))
        chroma_service.index_trends(patient_id, {t["test"]: trend_sentence(t) for t in trends})
    except Exception as exc:
        logger.error("Indexing failed, rolling back report %d: %s", report_id, exc)
        store_service.delete_report(report_id)       # first: this is what allows a retry
        try:
            chroma_service.delete_report_chunks(report_id)
        except Exception as cleanup_exc:
            logger.error("Could not remove chunks of report %d: %s", report_id, cleanup_exc)
        raise HTTPException(status_code=503, detail="The search index is busy. "
                                                    "Please upload the file again.")

    return ParsedReportResponse(
        report_id=report_id,
        patient_id=patient_id,
        name_mismatch=not _names_match(patient["name"], flagged.patient),
        ocr=ocr_result,
        structured=flagged,
        summary=summary_text,
        urgency=flagging_service.has_critical_values(flagged),
        ocr_warning=ocr_result.warning,
    )


@router.get("/metrics", response_model=dict, tags=["metrics"])
def get_platform_metrics():
    """Counts and status breakdown across all stored reports."""
    return store_service.get_metrics()


@router.get("/latency", response_model=dict, tags=["metrics"])
def get_latency_stats():
    """p50 / p95 latency (ms) for instrumented steps since server start."""
    return timing_collector.get_stats()


@router.get("/{report_id}", response_model=ReportData)
def get_report(report_id: int):
    report = store_service.get_report_by_id(report_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Report {report_id} not found.")
    return report
