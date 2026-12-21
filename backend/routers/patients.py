"""
Patients Router — patient profiles.

Reports, trends and Q&A are all scoped to a patient profile, so one person's
data can never show up in another person's answers.
"""
from __future__ import annotations

from typing import List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.services import brief_service, store_service
from backend.services.trends import compute_trends

router = APIRouter(prefix="/patients", tags=["patients"])


class PatientCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=256)


@router.post("", response_model=dict)
def create_patient(body: PatientCreate):
    """Create a profile (returns the existing one if the name is taken)."""
    if not body.name.strip():
        raise HTTPException(status_code=422, detail="Patient name cannot be blank.")
    return store_service.create_patient(body.name)


@router.get("", response_model=List[dict])
def list_patients():
    return store_service.list_patients()


@router.get("/{patient_id}/reports", response_model=List[dict])
def list_patient_reports(patient_id: int):
    _require_patient(patient_id)
    return store_service.list_reports(patient_id)


@router.get("/{patient_id}/trends", response_model=dict)
def get_trends(patient_id: int):
    """Per-test time series with change / % change / direction, computed in code."""
    patient = _require_patient(patient_id)
    return {"patient": patient["name"],
            "trends": compute_trends(store_service.get_test_history(patient_id))}


@router.get("/{patient_id}/brief", response_model=dict)
def get_visit_brief(patient_id: int):
    """One-page summary for a doctor's visit."""
    _require_patient(patient_id)
    return brief_service.build_brief(patient_id)


def _require_patient(patient_id: int) -> dict:
    patient = store_service.get_patient(patient_id)
    if patient is None:
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} not found.")
    return patient
