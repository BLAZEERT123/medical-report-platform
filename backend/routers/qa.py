"""
Q&A Router — POST /qa/ask

Returns the grounded answer AND every retrieved chunk, so the UI can show
exactly what evidence the answer was built from (the "retrieval inspector").
"""
from __future__ import annotations

import logging
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.models.report import QAResponse
from backend.routers.patients import _require_patient
from backend.services import chroma_service, qa_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/qa", tags=["qa"])


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=8000)


class QuestionRequest(BaseModel):
    patient_id: int
    question: str = Field(..., min_length=3, max_length=1000)
    chat_history: list[ChatMessage] = Field(default_factory=list)


@router.post("/ask", response_model=QAResponse)
def ask_question(body: QuestionRequest):
    """Answer a question from this patient's reports + the medical reference corpus."""
    _require_patient(body.patient_id)
    try:
        return qa_service.answer_question(body.question, body.patient_id, body.chat_history)
    except Exception as exc:
        msg = str(exc)
        if any(s in msg for s in ("503", "504", "429", "Deadline")) or "unavailable" in msg.lower():
            raise HTTPException(status_code=503, detail="The AI service is busy. "
                                                        "Please try again in a few seconds.")
        logger.exception("Q&A failed")
        raise HTTPException(status_code=500, detail="Something went wrong while answering. "
                                                    "Please try again.")


@router.get("/store-stats")
def store_stats():
    """Chunk counts for both search indexes."""
    return chroma_service.get_store_stats()
