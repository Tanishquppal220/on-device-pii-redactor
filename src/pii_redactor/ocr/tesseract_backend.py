"""Tesseract 5 (`pytesseract`) implementation of OCRBackend."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pii_redactor.models import WordBox
from pii_redactor.ocr.base import extract_with_dark_fallback, split_phrase_into_words
from pii_redactor.prep import PreparedImage

TesseractDataFn = Callable[[NDArray[np.uint8]], Mapping[str, list[Any]]]


class TesseractBackend:
    """Secondary/benchmark local OCR backend using system Tesseract via pytesseract."""

    def __init__(
        self,
        *,
        lang: str = "eng",
        config: str = "--psm 6",
        min_confidence: float = 0.35,
        data_fn: TesseractDataFn | None = None,
    ) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0.0, 1.0]")
        self._lang = lang
        self._config = config
        self._min_confidence = min_confidence
        self._data_fn = data_fn

    @property
    def name(self) -> str:
        """Backend identifier."""
        return "tesseract"

    def _query_tesseract(self, rgb_image: NDArray[np.uint8]) -> Mapping[str, list[Any]]:
        if self._data_fn is not None:
            return self._data_fn(rgb_image)
        import pytesseract  # type: ignore[import-untyped]

        result: Mapping[str, list[Any]] = pytesseract.image_to_data(
            rgb_image,
            lang=self._lang,
            config=self._config,
            output_type=pytesseract.Output.DICT,
        )
        return result

    def _run_on_rgb(self, rgb_image: NDArray[np.uint8], prepared: PreparedImage) -> list[WordBox]:
        data = self._query_tesseract(rgb_image)
        texts = data.get("text", [])
        confs = data.get("conf", [])
        lefts = data.get("left", [])
        tops = data.get("top", [])
        widths = data.get("width", [])
        heights = data.get("height", [])

        row_count = min(len(texts), len(confs), len(lefts), len(tops), len(widths), len(heights))
        words: list[WordBox] = []
        for idx in range(row_count):
            raw_text = str(texts[idx])
            if not raw_text.strip():
                continue

            try:
                raw_conf = float(confs[idx])
            except (TypeError, ValueError):
                continue
            if raw_conf < 0.0:
                continue

            conf = max(0.0, min(1.0, raw_conf / 100.0))
            if conf < self._min_confidence:
                continue

            w = float(widths[idx])
            h = float(heights[idx])
            if w <= 0.0 or h <= 0.0:
                continue

            words.extend(
                split_phrase_into_words(
                    text=raw_text,
                    phrase_xywh=(float(lefts[idx]), float(tops[idx]), w, h),
                    confidence=conf,
                    prepared=prepared,
                )
            )
        return words

    def extract_words(self, prepared: PreparedImage) -> list[WordBox]:
        """Extract word-level boxes, merging a dark-mode pass when needed."""
        return extract_with_dark_fallback(prepared, self._run_on_rgb)
