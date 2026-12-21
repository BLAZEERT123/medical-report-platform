"""
SQLite store — patients, reports and individual test results (SQLAlchemy Core).

Design choices worth knowing:
  * Every report belongs to a patient PROFILE chosen by the user at upload time.
    The name the OCR read off the paper is stored, but never used as identity.
  * Each upload is fingerprinted with SHA-256. Uploading the same file twice for
    the same patient is rejected, so trends never get duplicate points.
  * Test rows store both the value as printed and the value in standard units,
    so trends work even when two labs use different units.
"""
from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import (
    Boolean, Column, Float, ForeignKey, Integer, MetaData, String, Table, Text,
    UniqueConstraint, create_engine, event, func, insert, select,
)

from backend.config import get_settings
from backend.models.report import ReportData

logger = logging.getLogger(__name__)
metadata = MetaData()

patients_table = Table(
    "patients", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("name", String(256), nullable=False, unique=True),
    Column("created_at", String(32)),
)

reports_table = Table(
    "reports", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("patient_id", Integer, ForeignKey("patients.id"), nullable=False),
    Column("file_sha256", String(64), nullable=False),
    Column("name_on_report", String(256)),   # what the OCR read — informational only
    Column("report_date", String(10)),       # YYYY-MM-DD
    Column("report_type", String(64)),
    Column("lab_name", String(256), nullable=True),
    Column("doctor", String(256), nullable=True),
    Column("raw_json", Text),                # full flagged ReportData
    Column("summary", Text),
    Column("uploaded_at", String(32)),
    UniqueConstraint("patient_id", "file_sha256", name="uq_patient_file"),
)

test_results_table = Table(
    "test_results", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("report_id", Integer, ForeignKey("reports.id"), nullable=False),
    Column("test_name", String(256)),        # as printed
    Column("canonical_name", String(128), nullable=True),
    Column("value", Float),
    Column("unit", String(64)),
    Column("value_std", Float, nullable=True),
    Column("unit_std", String(32), nullable=True),
    Column("reference_range", String(128)),
    Column("status", String(32)),
    Column("verified", Boolean, nullable=True),
)

_engine = None


def get_engine():
    global _engine
    if _engine is None:
        settings = get_settings()
        _engine = create_engine(f"sqlite:///{settings.db_path}",
                                connect_args={"check_same_thread": False})

        @event.listens_for(_engine, "connect")
        def _enable_fk(dbapi_conn, _):
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

        metadata.create_all(_engine)
    return _engine


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_fingerprint(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


# ── Patients ─────────────────────────────────────────────────────────────────

def create_patient(name: str) -> dict:
    """Create a patient profile, or return the existing one with that name."""
    name = " ".join(name.split())
    with get_engine().begin() as conn:
        row = conn.execute(select(patients_table).where(
            func.lower(patients_table.c.name) == name.lower())).fetchone()
        if row:
            return dict(row._mapping)
        pid = conn.execute(insert(patients_table).values(
            name=name, created_at=_now())).inserted_primary_key[0]
    return {"id": pid, "name": name, "created_at": _now()}


def list_patients() -> List[dict]:
    with get_engine().connect() as conn:
        rows = conn.execute(select(patients_table).order_by(patients_table.c.name)).fetchall()
    return [dict(r._mapping) for r in rows]


def get_patient(patient_id: int) -> Optional[dict]:
    with get_engine().connect() as conn:
        row = conn.execute(select(patients_table).where(
            patients_table.c.id == patient_id)).fetchone()
    return dict(row._mapping) if row else None


# ── Reports ──────────────────────────────────────────────────────────────────

def find_duplicate(patient_id: int, sha256: str) -> Optional[int]:
    """Return the id of an identical report already uploaded for this patient."""
    with get_engine().connect() as conn:
        row = conn.execute(select(reports_table.c.id).where(
            reports_table.c.patient_id == patient_id,
            reports_table.c.file_sha256 == sha256)).fetchone()
    return row[0] if row else None


def save_report(patient_id: int, sha256: str, report: ReportData, summary: str) -> int:
    """Persist a flagged report and its test rows in one transaction."""
    with get_engine().begin() as conn:
        report_id = conn.execute(insert(reports_table).values(
            patient_id=patient_id,
            file_sha256=sha256,
            name_on_report=report.patient,
            report_date=report.report_date,
            report_type=report.report_type.value,
            lab_name=report.lab_name,
            doctor=report.doctor,
            raw_json=report.model_dump_json(),
            summary=summary,
            uploaded_at=_now(),
        )).inserted_primary_key[0]
        if report.tests:
            conn.execute(insert(test_results_table), [
                {
                    "report_id": report_id,
                    "test_name": t.name,
                    "canonical_name": t.canonical_name,
                    "value": t.value,
                    "unit": t.unit,
                    "value_std": t.value_std,
                    "unit_std": t.unit_std,
                    "reference_range": t.reference_range,
                    "status": t.status.value,
                    "verified": t.verified,
                }
                for t in report.tests
            ])
    logger.info("Saved report id=%d for patient_id=%d (%d tests)",
                report_id, patient_id, len(report.tests))
    return report_id


def delete_report(report_id: int) -> None:
    """Remove a report and its test rows (used to roll back a failed upload)."""
    with get_engine().begin() as conn:
        conn.execute(test_results_table.delete().where(test_results_table.c.report_id == report_id))
        conn.execute(reports_table.delete().where(reports_table.c.id == report_id))


def list_reports(patient_id: Optional[int] = None) -> List[dict]:
    """Report metadata (no raw JSON), newest upload first."""
    q = select(
        reports_table.c.id, reports_table.c.patient_id, reports_table.c.name_on_report,
        reports_table.c.report_date, reports_table.c.report_type, reports_table.c.lab_name,
        reports_table.c.doctor, reports_table.c.uploaded_at,
    ).order_by(reports_table.c.uploaded_at.desc(), reports_table.c.id.desc())
    if patient_id is not None:
        q = q.where(reports_table.c.patient_id == patient_id)
    with get_engine().connect() as conn:
        return [dict(r._mapping) for r in conn.execute(q).fetchall()]


def get_report_by_id(report_id: int) -> Optional[ReportData]:
    with get_engine().connect() as conn:
        row = conn.execute(select(reports_table.c.raw_json).where(
            reports_table.c.id == report_id)).fetchone()
    return ReportData.model_validate_json(row.raw_json) if row else None


def get_test_history(patient_id: int) -> List[dict]:
    """Every test row for a patient, oldest report first (input to the trend engine)."""
    q = (
        select(
            reports_table.c.id.label("report_id"), reports_table.c.report_date,
            test_results_table.c.test_name, test_results_table.c.canonical_name,
            test_results_table.c.value, test_results_table.c.unit,
            test_results_table.c.value_std, test_results_table.c.unit_std,
            test_results_table.c.reference_range, test_results_table.c.status,
            test_results_table.c.verified,
        )
        .select_from(reports_table.join(
            test_results_table, reports_table.c.id == test_results_table.c.report_id))
        .where(reports_table.c.patient_id == patient_id)
        .order_by(reports_table.c.report_date.asc(), reports_table.c.id.asc())
    )
    with get_engine().connect() as conn:
        return [dict(r._mapping) for r in conn.execute(q).fetchall()]


# ── Platform metrics (powers GET /reports/metrics) ───────────────────────────

def get_metrics() -> dict:
    """Counts and status breakdown across all stored reports."""
    with get_engine().connect() as conn:
        total_reports = conn.execute(select(func.count()).select_from(reports_table)).scalar()
        total_patients = conn.execute(select(func.count()).select_from(patients_table)).scalar()
        total_tests = conn.execute(select(func.count()).select_from(test_results_table)).scalar()
        status_rows = conn.execute(
            select(test_results_table.c.status, func.count())
            .group_by(test_results_table.c.status)).fetchall()
        flagged_rows = conn.execute(
            select(func.coalesce(test_results_table.c.canonical_name,
                                 test_results_table.c.test_name).label("name"), func.count())
            .where(test_results_table.c.status.in_(["BORDERLINE", "ABNORMAL", "CRITICAL"]))
            .group_by("name").order_by(func.count().desc()).limit(10)).fetchall()

    status_breakdown = {s: 0 for s in ("NORMAL", "BORDERLINE", "ABNORMAL", "CRITICAL", "UNKNOWN")}
    status_breakdown.update({s: n for s, n in status_rows if s in status_breakdown})
    return {
        "total_reports": total_reports,
        "total_patients": total_patients,
        "total_tests": total_tests,
        "status_breakdown": status_breakdown,
        "top_flagged_tests": [{"test_name": n, "count": c} for n, c in flagged_rows],
    }
