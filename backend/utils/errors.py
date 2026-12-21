"""Tell "the AI provider is down or busy" apart from real failures, so the user
gets an honest message instead of being told their file is bad."""
from __future__ import annotations

_BUSY_SIGNS = ("429", "503", "504", "deadline", "timed out", "timeout", "unavailable",
               "connection", "quota")

AI_BUSY_MESSAGE = "The AI service is busy right now. Please try again in a minute."


def is_provider_busy(exc: BaseException) -> bool:
    text = str(exc).lower()
    return any(sign in text for sign in _BUSY_SIGNS)
