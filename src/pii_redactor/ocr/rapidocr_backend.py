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
        cls_upside_down_threshold: float = 0.92,
        engine: RapidOCREngine | None = None,
    ) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0.0, 1.0]")
        self._min_confidence = min_confidence
        self._cls_threshold = cls_upside_down_threshold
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

    def _detect_upside_down_flags(
        self,
        engine: Any,
        bgr_image: NDArray[np.uint8],
        phrase_polys: Sequence[Sequence[Sequence[float]]],
    ) -> list[bool]:
        """Batch-query RapidOCR text_cls to detect 180-deg crops whose char_polys are reversed."""
        if not phrase_polys:
            return []
        if not (hasattr(engine, "get_crop_img_list") and hasattr(engine, "text_cls")):
            return [False] * len(phrase_polys)

        np_polys = [np.asarray(poly, dtype=np.float32) for poly in phrase_polys]
        crops = engine.get_crop_img_list(bgr_image, np_polys)
        _, cls_res, _ = engine.text_cls(crops)
        upright_votes = sum(
            1 for entry in cls_res if str(entry[0]) == "0" and float(entry[1]) >= 0.90
        )
        effective_threshold = (
            max(self._cls_threshold, 0.98)
            if len(cls_res) >= 3 and upright_votes > 0.6 * len(cls_res)
            else self._cls_threshold
        )
        flags: list[bool] = []
        for entry in cls_res:
            label = str(entry[0])
            score = float(entry[1])
            flags.append(label == "180" and score >= effective_threshold)
        return flags

    def _run_on_rgb(self, rgb_image: NDArray[np.uint8], prepared: PreparedImage) -> list[WordBox]:
        # RapidOCR treats numpy ndarray inputs as BGR (per LoadImage.convert_img).
        bgr_image: NDArray[np.uint8] = np.asarray(
            cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR),
            dtype=np.uint8,
        )
        engine = self._get_engine()
        raw_results, _ = engine(bgr_image, return_word_box=True)
        if not raw_results:
            return []

        valid_items: list[tuple[Any, str, float, Any, tuple[float, float, float, float]]] = []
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
            valid_items.append((phrase_poly, text, score, char_polys, phrase_xywh))

        if not valid_items:
            return []

        upside_down_flags = self._detect_upside_down_flags(
            engine,
            bgr_image,
            [entry[0] for entry in valid_items],
        )

        words: list[WordBox] = []
        for (phrase_poly, text, score, char_polys, phrase_xywh), is_upside_down in zip(
            valid_items, upside_down_flags, strict=True
        ):
            words.extend(
                split_phrase_into_words(
                    text=text,
                    phrase_xywh=phrase_xywh,
                    confidence=score,
                    prepared=prepared,
                    char_polygons=char_polys,
                    phrase_polygon=phrase_poly,
                    is_upside_down=is_upside_down,
                )
            )
        return words

    def extract_words(self, prepared: PreparedImage) -> list[WordBox]:
        """Extract word-level boxes, merging a dark-mode pass when needed."""
        return extract_with_dark_fallback(prepared, self._run_on_rgb)
