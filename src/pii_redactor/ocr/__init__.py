"""OCR backend abstractions and coordinate-preserving line reconstruction."""

from pii_redactor.ocr.base import OCRBackend, deduplicate_word_boxes
from pii_redactor.ocr.line_builder import (
    boxes_for_char_range,
    build_lines,
    estimate_dominant_angle,
    word_boxes_for_char_range,
)
from pii_redactor.ocr.rapidocr_backend import RapidOCRBackend
from pii_redactor.ocr.tesseract_backend import TesseractBackend

__all__ = [
    "OCRBackend",
    "RapidOCRBackend",
    "TesseractBackend",
    "boxes_for_char_range",
    "build_lines",
    "deduplicate_word_boxes",
    "estimate_dominant_angle",
    "word_boxes_for_char_range",
]
