"""NERBackend protocol and offline Presidio/spaCy baseline detector for benchmarking."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pii_redactor.detectors.base import merge_word_geometry
from pii_redactor.models import Detection, DetectionType, TextLine
from pii_redactor.ocr.line_builder import word_boxes_for_char_range
from pii_redactor.prep import PreparedImage

_PRESIDIO_ENTITY_MAP: dict[str, DetectionType] = {
    "PERSON": DetectionType.PERSON,
    "LOCATION": DetectionType.ADDRESS,
    "ORGANIZATION": DetectionType.ORG,
    "NRP": DetectionType.ORG,
}


class NERModelUnavailableError(RuntimeError):
    """Raised when a required local spaCy/Presidio model is missing offline."""


@runtime_checkable
class NERBackend(Protocol):
    """Pluggable protocol implemented by LayoutLMv3Detector and PresidioBaselineDetector."""

    @property
    def name(self) -> str:
        """Human-readable identifier of the NER/multimodal backend."""
        ...

    def detect(self, prepared: PreparedImage, lines: Sequence[TextLine]) -> list[Detection]:
        """Detect unstructured PII entities and return original-grid Detections."""
        ...


@dataclass(frozen=True, slots=True)
class BaselineEntitySpan:
    """Minimal span returned by Presidio or injected test doubles."""

    entity_type: str
    start: int
    end: int
    score: float


AnalyzeTextFn = Callable[[str], Sequence[BaselineEntitySpan]]


class PresidioBaselineDetector:
    """Strictly offline Presidio + spaCy baseline detector (L-MM4)."""

    def __init__(
        self,
        *,
        spacy_model: str = "en_core_web_sm",
        min_confidence: float = 0.5,
        entities: Sequence[str] = ("PERSON", "LOCATION", "ORGANIZATION"),
        analyze_fn: AnalyzeTextFn | None = None,
    ) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0.0, 1.0]")
        self._spacy_model = spacy_model
        self._min_confidence = min_confidence
        self._entities = tuple(entities)
        self._analyze_fn = analyze_fn
        self._engine: Any | None = None

    @property
    def name(self) -> str:
        """Backend identifier."""
        return "presidio_spacy"

    def is_available(self) -> bool:
        """Return True iff local spaCy model exists (or test double is injected)."""
        if self._analyze_fn is not None:
            return True
        if Path(self._spacy_model).is_dir():
            return True
        import spacy

        return bool(spacy.util.is_package(self._spacy_model))

    def _get_analyze_fn(self) -> AnalyzeTextFn:
        if self._analyze_fn is not None:
            return self._analyze_fn

        if not self.is_available():
            raise NERModelUnavailableError(
                f"Local spaCy model '{self._spacy_model}' is not installed. "
                "Runtime auto-downloads are disabled; install it manually before benchmarking."
            )

        if self._engine is None:
            from presidio_analyzer import AnalyzerEngine
            from presidio_analyzer.nlp_engine import NlpEngineProvider

            nlp_config = {
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": self._spacy_model}],
            }
            nlp_engine = NlpEngineProvider(nlp_configuration=nlp_config).create_engine()
            self._engine = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])

        engine = self._engine

        def _analyze(text: str) -> list[BaselineEntitySpan]:
            results = engine.analyze(
                text=text,
                language="en",
                entities=list(self._entities),
                score_threshold=self._min_confidence,
            )
            return [
                BaselineEntitySpan(
                    entity_type=str(res.entity_type),
                    start=int(res.start),
                    end=int(res.end),
                    score=float(res.score),
                )
                for res in results
            ]

        return _analyze

    def detect(self, prepared: PreparedImage, lines: Sequence[TextLine]) -> list[Detection]:
        """Run local Presidio NER on reconstructed lines and map spans to WordBox pixels."""
        del prepared  # Presidio operates purely on reconstructed OCR TextLines.
        if not lines:
            return []

        analyze = self._get_analyze_fn()
        detections: list[Detection] = []
        for line in lines:
            spans = analyze(line.text)
            for span in spans:
                if span.score < self._min_confidence or span.end <= span.start:
                    continue
                det_type = _PRESIDIO_ENTITY_MAP.get(span.entity_type)
                if det_type is None:
                    continue
                matched_words = word_boxes_for_char_range(line, span.start, span.end)
                if not matched_words:
                    continue
                box, polygon = merge_word_geometry(matched_words)
                detections.append(
                    Detection(
                        category=det_type,
                        method=self.name,
                        box=box,
                        confidence=min(1.0, max(0.0, span.score)),
                        polygon=polygon,
                    )
                )
        return detections
