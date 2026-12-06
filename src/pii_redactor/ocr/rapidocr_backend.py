"""RapidOCR (ONNXRuntime CPU) implementation of OCRBackend."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from pii_redactor.models import WordBox
from pii_redactor.ocr.base import (
    extract_with_dark_fallback,
    polygon_to_xywh,
    split_phrase_into_words,
)
from pii_redactor.prep import PreparedImage

RapidOCREngine = Callable[..., tuple[Sequence[Sequence[Any]] | None, Any]]


class RapidOCRBackend:
    """Local CPU OCR backend powered by rapidocr-onnxruntime."""

    def __init__(
        self,
        *,
        min_confidence: float = 0.35,
        engine: RapidOCREngine | None = None,
    ) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0.0, 1.0]")
        self._min_confidence = min_confidence
        self._engine: RapidOCREngine | None = engine

    @property
    def name(self) -> str:
        """Backend identifier."""
        return "rapidocr"

    def _get_engine(self) -> RapidOCREngine:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-untyped]

            self._engine = RapidOCR()
        return self._engine

    def _run_on_rgb(self, rgb_image: NDArray[np.uint8], prepared: PreparedImage) -> list[WordBox]:
        # RapidOCR treats numpy ndarray inputs as BGR (per LoadImage.convert_img).
        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        engine = self._get_engine()
        raw_results, _ = engine(bgr_image, return_word_box=True)
        if not raw_results:
            return []

        words: list[WordBox] = []
        for item in raw_results:
            if len(item) < 3:
                continue
            phrase_poly = item[0]
            text = str(item[1])
            score = float(item[2])
            if score < self._min_confidence or not text.strip():
                continue

            phrase_xywh = polygon_to_xywh(phrase_poly)
            if phrase_xywh is None:
                continue

            char_polys = item[3] if len(item) > 3 else None
            words.extend(
                split_phrase_into_words(
                    text=text,
                    phrase_xywh=phrase_xywh,
                    confidence=score,
                    prepared=prepared,
                    char_polygons=char_polys,
                )
            )
        return words

    def extract_words(self, prepared: PreparedImage) -> list[WordBox]:
        """Extract word-level boxes, merging a dark-mode pass when needed."""
        return extract_with_dark_fallback(prepared, self._run_on_rgb)
