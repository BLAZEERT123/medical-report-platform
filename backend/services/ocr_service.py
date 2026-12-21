"""
OCR Service — Extracts text from PDFs and images using Tesseract.
Returns raw text along with a confidence score so the caller can
warn the user if the quality is too low.
"""
from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Union

import numpy as np
import pytesseract
from PIL import Image
from scipy.ndimage import maximum_filter, maximum_filter1d, minimum_filter1d

from backend.config import get_settings
from backend.models.report import OCRResult
from backend.utils.timing import timed

logger = logging.getLogger(__name__)

MAX_PAGES = 10   # lab reports are short; caps memory use of 300-dpi rendering


class TooManyPages(Exception):
    pass

# Optional explicit binary path (TESSERACT_CMD in .env); otherwise Tesseract is found on PATH
if get_settings().tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = get_settings().tesseract_cmd

# ── Try to import pdf2image; gracefully degrade if poppler is not installed ──
try:
    from pdf2image import convert_from_bytes, convert_from_path

    PDF2IMAGE_AVAILABLE = True
except ImportError:
    PDF2IMAGE_AVAILABLE = False
    logger.warning("pdf2image not available — PDF uploads will not be supported.")


def _extract_confidence(tsv_data: str) -> float:
    """Parse Tesseract TSV output and compute average word-level confidence."""
    lines = tsv_data.strip().split("\n")
    confidences = []
    for line in lines[1:]:  # skip header
        parts = line.split("\t")
        if len(parts) >= 11:
            try:
                conf = float(parts[10])
                if conf >= 0:  # -1 means not a word token
                    confidences.append(conf)
            except ValueError:
                continue
    if not confidences:
        return 0.0
    return round(sum(confidences) / len(confidences), 2)


def _straighten(gray: Image.Image) -> Image.Image:
    """Undo a small tilt. When text lines are level, rows of pixels alternate sharply
    between "ink" and "blank", so we keep the angle where that contrast is highest."""
    small = gray.resize((gray.width // 2, gray.height // 2))
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-3, 3.01, 0.25):
        ink_per_row = (np.asarray(small.rotate(angle, fillcolor=255)) < 140).sum(axis=1).astype(float)
        score = float((np.diff(ink_per_row) ** 2).sum())
        if score > best_score:
            best_angle, best_score = float(angle), score
    return gray.rotate(best_angle, fillcolor=255, resample=Image.BICUBIC)


def _remove_table_lines(gray: Image.Image) -> Image.Image:
    """Erase long straight lines (table borders), which make Tesseract skip whole tables.
    A dark run counts as a line only if it is far longer than any letter stroke."""
    pixels = np.asarray(gray).copy()
    dark = (pixels < 180).astype(np.uint8)
    lines = np.zeros_like(dark)
    for axis, length in ((1, gray.width // 12 | 1), (0, gray.width // 25 | 1)):   # odd lengths
        lines |= maximum_filter1d(minimum_filter1d(dark, length, axis=axis), length, axis=axis)
    lines = maximum_filter(lines, 3)
    if lines.mean() > 0.10:      # dark or shadowed photo: this is not a table grid
        return gray
    pixels[lines > 0] = 255
    return Image.fromarray(pixels)


def _clean_image(img: Image.Image) -> Image.Image:
    """Prepare a photo or scan for Tesseract: straighten, enlarge if small, drop table lines."""
    gray = _straighten(img.convert("L"))
    if gray.width < 2000:        # Tesseract works best at about 300 dpi
        gray = gray.resize((gray.width * 2, gray.height * 2), Image.LANCZOS)
    return _remove_table_lines(gray)


def _ocr_image(img: Image.Image) -> tuple[str, float]:
    """Run Tesseract on a single PIL image; return (text, confidence)."""
    img = _clean_image(img)
    # Get text
    text = pytesseract.image_to_string(img, config="--psm 6")
    # Get confidence via TSV output
    tsv = pytesseract.image_to_data(img, config="--psm 6", output_type=pytesseract.Output.STRING)
    confidence = _extract_confidence(tsv)
    return text.strip(), confidence


@timed("ocr_extraction")
def extract_text_from_file(
    file_bytes: bytes,
    filename: str,
) -> OCRResult:
    """
    Main entry point.  Accepts raw file bytes + filename.
    Supports: PDF, PNG, JPG, JPEG, TIFF, BMP.
    Returns an OCRResult with text, confidence, page_count, and warning flag.
    """
    settings = get_settings()
    suffix = Path(filename).suffix.lower()

    texts: list[str] = []
    confidences: list[float] = []

    if suffix == ".pdf":
        # Digital PDFs carry their own text: read it directly (fast, exact).
        # Only if EVERY page has text — a PDF mixing typed and scanned pages
        # goes to OCR so the scanned pages are not silently skipped.
        try:
            import pypdf
            reader = pypdf.PdfReader(io.BytesIO(file_bytes))
            if len(reader.pages) > MAX_PAGES:
                raise TooManyPages(f"PDF has {len(reader.pages)} pages; the limit is {MAX_PAGES}.")
            pdf_text = [(page.extract_text() or "").strip() for page in reader.pages]
            if pdf_text and all(len(t) > 20 for t in pdf_text):
                return OCRResult(
                    text="\n\n--- PAGE BREAK ---\n\n".join(pdf_text),
                    confidence=100.0,
                    page_count=len(reader.pages),
                    warning=False,
                )
        except TooManyPages:
            raise
        except Exception as e:
            logger.warning("pypdf extraction failed, falling back to OCR: %s", e)

        # Fallback to OCR if pypdf extracts no text (scanned PDF)
        if not PDF2IMAGE_AVAILABLE:
            raise RuntimeError(
                "pdf2image is not installed or poppler is missing. "
                "Please install poppler and retry."
            )
        # POPPLER_PATH in .env if Poppler is not on PATH (common on Windows)
        pages = convert_from_bytes(file_bytes, dpi=300, last_page=MAX_PAGES,
                                   poppler_path=settings.poppler_path or None)
        for page_img in pages:
            t, c = _ocr_image(page_img)
            texts.append(t)
            confidences.append(c)
    elif suffix in {".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".gif"}:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        t, c = _ocr_image(img)
        texts.append(t)
        confidences.append(c)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    full_text = "\n\n--- PAGE BREAK ---\n\n".join(texts)
    avg_confidence = round(sum(confidences) / len(confidences), 2) if confidences else 0.0
    below_threshold = avg_confidence < settings.ocr_confidence_threshold

    if below_threshold:
        logger.warning(
            "OCR confidence %.1f%% is below threshold %.1f%% for file '%s'",
            avg_confidence,
            settings.ocr_confidence_threshold,
            filename,
        )

    return OCRResult(
        text=full_text,
        confidence=avg_confidence,
        page_count=len(texts),
        warning=below_threshold,
    )
