"""
SQLite store service — persists parsed reports and their test results.
Uses SQLAlchemy Core (no ORM overhead) for simplicity.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import List, Optional

from sqlalchemy import (
    Column,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    insert,
    select,
)

from backend.config import get_settings
from backend.models.report import ReportData

logger = logging.getLogger(__name__)

metadata = MetaData()

reports_table = Table(
    "reports",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("patient", String(256)),
    Column("report_date", String(10)),  # YYYY-MM-DD
    Column("report_type", String(64)),
    Column("lab_name", String(256), nullable=True),
    Column("doctor", String(256), nullable=True),
    Column("raw_json", Text),           # full ReportData as JSON
    Column("uploaded_at", String(32)),
)

test_results_table = Table(
    "test_results",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("report_id", Integer),
    Column("test_name", String(256)),
    Column("value", Float),
    Column("unit", String(64)),
    Column("reference_range", String(128)),
    Column("status", String(32)),
)


def _get_engine():
    settings = get_settings()
    db_url = f"sqlite:///{settings.db_path}"
    engine = create_engine(db_url, connect_args={"check_same_thread": False})
    metadata.create_all(engine)
    return engine


_engine = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = _get_engine()
    return _engine


def save_report(report: ReportData) -> int:
    """
    Persist a fully-flagged ReportData to SQLite.
    Returns the new report row ID.
    """
    engine = get_engine()
    now = datetime.utcnow().isoformat()

    with engine.begin() as conn:
        result = conn.execute(
            insert(reports_table).values(
                patient=report.patient,
                report_date=report.report_date,
                report_type=report.report_type.value,
                lab_name=report.lab_name,
                doctor=report.doctor,
                raw_json=report.model_dump_json(),
                uploaded_at=now,
            )
        )
        report_id = result.inserted_primary_key[0]
        logger.info("Saved report id=%d for patient='%s'", report_id, report.patient)

        # Save individual test rows
        for t in report.tests:
            conn.execute(
                insert(test_results_table).values(
                    report_id=report_id,
                    test_name=t.name,
                    value=t.value,
                    unit=t.unit,
                    reference_range=t.reference_range,
                    status=t.status.value,
                )
            )

    return report_id


def list_reports() -> List[dict]:
    """Return all stored reports as dicts (without full raw_json)."""
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(
            select(
                reports_table.c.id,
                reports_table.c.patient,
                reports_table.c.report_date,
                reports_table.c.report_type,
                reports_table.c.lab_name,
                reports_table.c.doctor,
                reports_table.c.uploaded_at,
            ).order_by(reports_table.c.uploaded_at.desc())
        ).fetchall()
    return [dict(r._mapping) for r in rows]


def get_report_by_id(report_id: int) -> Optional[ReportData]:
    """Load a single report from SQLite and deserialize to ReportData."""
    engine = get_engine()
    with engine.connect() as conn:
        row = conn.execute(
            select(reports_table.c.raw_json).where(reports_table.c.id == report_id)
        ).fetchone()
    if row is None:
        return None
    return ReportData.model_validate_json(row.raw_json)


def get_unique_patients() -> List[str]:
    """Return a list of unique patient names from all reports."""
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(
            select(reports_table.c.patient).distinct().order_by(reports_table.c.patient)
        ).fetchall()
    return [r[0] for r in rows if r[0]]


def get_patient_trends(patient_name: str) -> dict:
    """
    Return time-series trend data for all tests of a given patient.
    Format:
    {
        "patient": "John Doe",
        "trends": {
            "Hemoglobin": [
                {"date": "2023-01-01", "value": 14.5, "unit": "g/dL", "status": "NORMAL"},
                ...
            ]
        }
    }
    """
    engine = get_engine()
    
    query = (
        select(
            reports_table.c.report_date,
            test_results_table.c.test_name,
            test_results_table.c.value,
            test_results_table.c.unit,
            test_results_table.c.status,
        )
        .select_from(reports_table.join(test_results_table, reports_table.c.id == test_results_table.c.report_id))
        .where(reports_table.c.patient == patient_name)
        .order_by(reports_table.c.report_date.asc())
    )
    
    trends = {}
    with engine.connect() as conn:
        rows = conn.execute(query).fetchall()
        
    for row in rows:
        test_name = row.test_name
        if test_name not in trends:
            trends[test_name] = []
            
        trends[test_name].append({
            "date": row.report_date,
            "value": row.value,
            "unit": row.unit,
            "status": row.status
        })
        
    return {
        "patient": patient_name,
        "trends": trends
    }


def get_metrics() -> dict:
    """
    Compute platform-wide analytics from SQLite for the /reports/metrics endpoint.

    Returns
    -------
    {
        total_reports        : int,
        total_patients       : int,
        total_tests          : int,
        status_breakdown     : {NORMAL:n, BORDERLINE:n, ABNORMAL:n, CRITICAL:n, UNKNOWN:n},
        report_type_breakdown: {CBC:n, ...},
        critical_rate_pct    : float,   # % of tests flagged CRITICAL
        abnormal_rate_pct    : float,   # % of tests flagged ABNORMAL or CRITICAL
        top_flagged_tests    : [{"test_name": str, "count": int}, ...],  # top-10
        recent_uploads       : [{"id":int,"patient":str,"report_date":str,"report_type":str,"uploaded_at":str}, ...],
        reports_by_date      : [{"date":str,"count":int}, ...],          # last 30 days
    }
    """
    from collections import Counter
    from sqlalchemy import func, text as sa_text

    engine = get_engine()

    with engine.connect() as conn:
        # ── Totals ────────────────────────────────────────────────────────────
        total_reports = conn.execute(
            select(func.count()).select_from(reports_table)
        ).scalar() or 0

        total_patients = conn.execute(
            select(func.count(reports_table.c.patient.distinct()))
        ).scalar() or 0

        total_tests = conn.execute(
            select(func.count()).select_from(test_results_table)
        ).scalar() or 0

        # ── Status breakdown ─────────────────────────────────────────────────
        status_rows = conn.execute(
            select(test_results_table.c.status, func.count().label("cnt"))
            .group_by(test_results_table.c.status)
        ).fetchall()
        status_breakdown: dict[str, int] = {
            "NORMAL": 0, "BORDERLINE": 0, "ABNORMAL": 0, "CRITICAL": 0, "UNKNOWN": 0
        }
        for row in status_rows:
            if row.status in status_breakdown:
                status_breakdown[row.status] = row.cnt

        # ── Report type breakdown ────────────────────────────────────────────
        type_rows = conn.execute(
            select(reports_table.c.report_type, func.count().label("cnt"))
            .group_by(reports_table.c.report_type)
            .order_by(func.count().desc())
        ).fetchall()
        report_type_breakdown = {r.report_type: r.cnt for r in type_rows}

        # ── Top flagged biomarkers (non-NORMAL, non-UNKNOWN) ─────────────────
        flagged_rows = conn.execute(
            select(test_results_table.c.test_name, func.count().label("cnt"))
            .where(test_results_table.c.status.in_(["ABNORMAL", "CRITICAL", "BORDERLINE"]))
            .group_by(test_results_table.c.test_name)
            .order_by(func.count().desc())
            .limit(10)
        ).fetchall()
        top_flagged_tests = [{"test_name": r.test_name, "count": r.cnt} for r in flagged_rows]

        # ── Recent uploads (last 5) ───────────────────────────────────────────
        recent_rows = conn.execute(
            select(
                reports_table.c.id,
                reports_table.c.patient,
                reports_table.c.report_date,
                reports_table.c.report_type,
                reports_table.c.uploaded_at,
            ).order_by(reports_table.c.uploaded_at.desc()).limit(5)
        ).fetchall()
        recent_uploads = [dict(r._mapping) for r in recent_rows]

        # ── Reports by date (last 30 calendar days) ───────────────────────────
        # SQLite: substr(uploaded_at, 1, 10) gives YYYY-MM-DD
        date_rows = conn.execute(
            sa_text(
                "SELECT substr(uploaded_at,1,10) AS day, COUNT(*) AS cnt "
                "FROM reports "
                "WHERE uploaded_at >= date('now', '-30 days') "
                "GROUP BY day ORDER BY day"
            )
        ).fetchall()
        reports_by_date = [{"date": r.day, "count": r.cnt} for r in date_rows]

    # ── Derived rates ─────────────────────────────────────────────────────────
    critical_rate_pct = 0.0
    abnormal_rate_pct = 0.0
    if total_tests > 0:
        critical_rate_pct = round(status_breakdown["CRITICAL"] / total_tests * 100, 1)
        abnormal_rate_pct = round(
            (status_breakdown["ABNORMAL"] + status_breakdown["CRITICAL"]) / total_tests * 100, 1
        )

    return {
        "total_reports": total_reports,
        "total_patients": total_patients,
        "total_tests": total_tests,
        "status_breakdown": status_breakdown,
        "report_type_breakdown": report_type_breakdown,
        "critical_rate_pct": critical_rate_pct,
        "abnormal_rate_pct": abnormal_rate_pct,
        "top_flagged_tests": top_flagged_tests,
        "recent_uploads": recent_uploads,
        "reports_by_date": reports_by_date,
    }
