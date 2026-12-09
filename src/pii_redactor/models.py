"""Typed data contracts shared across all layers of the redaction pipeline."""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Point2D = tuple[int, int]
Polygon = tuple[Point2D, ...]


def _validate_polygon_points(poly: Polygon | None) -> Polygon | None:
    """Validate optional polygon has >= 3 non-negative pixel vertices."""
    if poly is None:
        return None
    if len(poly) < 3:
        raise ValueError("Polygon must contain at least 3 vertices")
    for px, py in poly:
        if px < 0 or py < 0:
            raise ValueError(f"Polygon vertex ({px}, {py}) must be non-negative")
    return poly


class DetectionType(StrEnum):
    """Supported sensitive data, credential, and visual entity categories."""

    AADHAAR = "AADHAAR"
    PAN = "PAN"
    CREDIT_CARD = "CREDIT_CARD"
    DRIVING_LICENSE = "DRIVING_LICENSE"
    PASSPORT = "PASSPORT"
    DOB = "DOB"
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    API_KEY = "API_KEY"
    PASSWORD = "PASSWORD"
    CVV = "CVV"
    PIN = "PIN"
    PERSON = "PERSON"
    ADDRESS = "ADDRESS"
    ORG = "ORG"
    FACE = "FACE"
    SIGNATURE = "SIGNATURE"
    QR_CODE = "QR_CODE"


class BoundingBox(BaseModel):
    """Axis-aligned pixel bounding box in original image coordinates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)

    @property
    def x2(self) -> int:
        """Right edge pixel coordinate (exclusive)."""
        return self.x + self.width

    @property
    def y2(self) -> int:
        """Bottom edge pixel coordinate (exclusive)."""
        return self.y + self.height

    @property
    def area(self) -> int:
        """Pixel area of the bounding box."""
        return self.width * self.height

    def clamp(self, image_width: int, image_height: int) -> BoundingBox | None:
        """Clamp box to [0, image_width] x [0, image_height]; return None if empty."""
        if image_width <= 0 or image_height <= 0:
            return None
        x1 = max(0, min(self.x, image_width))
        y1 = max(0, min(self.y, image_height))
        x2 = max(0, min(self.x2, image_width))
        y2 = max(0, min(self.y2, image_height))
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            return None
        return BoundingBox(x=x1, y=y1, width=w, height=h)

    def pad(self, padding: int, image_width: int, image_height: int) -> BoundingBox | None:
        """Expand box outward by `padding` pixels and clamp to image bounds."""
        if image_width <= 0 or image_height <= 0:
            return None
        x1 = max(0, self.x - padding)
        y1 = max(0, self.y - padding)
        x2 = min(image_width, self.x2 + padding)
        y2 = min(image_height, self.y2 + padding)
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            return None
        return BoundingBox(x=x1, y=y1, width=w, height=h)

    def to_normalized_1000(self, image_width: int, image_height: int) -> tuple[int, int, int, int]:
        """Convert box to LayoutLMv3-style [0, 1000] (x1, y1, x2, y2) coordinates."""
        if image_width <= 0 or image_height <= 0:
            raise ValueError("Image dimensions must be positive")
        nx1 = max(0, min(1000, round(self.x * 1000 / image_width)))
        ny1 = max(0, min(1000, round(self.y * 1000 / image_height)))
        nx2 = max(nx1, min(1000, round(self.x2 * 1000 / image_width)))
        ny2 = max(ny1, min(1000, round(self.y2 * 1000 / image_height)))
        return (nx1, ny1, nx2, ny2)

    @classmethod
    def from_polygon(
        cls,
        polygon: Sequence[Point2D],
        image_width: int,
        image_height: int,
    ) -> BoundingBox | None:
        """Return axis-aligned BoundingBox enclosing a polygon, clamped to image bounds."""
        if not polygon or image_width <= 0 or image_height <= 0:
            return None
        xs = [pt[0] for pt in polygon]
        ys = [pt[1] for pt in polygon]
        x1 = max(0, min(xs))
        y1 = max(0, min(ys))
        x2 = min(image_width, max(xs))
        y2 = min(image_height, max(ys))
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            return None
        return cls(x=x1, y=y1, width=w, height=h)

    @classmethod
    def from_unscaled(
        cls,
        x: float,
        y: float,
        width: float,
        height: float,
        scale_x: float,
        scale_y: float,
        image_width: int,
        image_height: int,
    ) -> BoundingBox | None:
        """Map scaled coordinates back to original pixels via conservative outer rounding."""
        if scale_x <= 0.0 or scale_y <= 0.0:
            raise ValueError("Scale factors must be positive")
        if width <= 0.0 or height <= 0.0 or image_width <= 0 or image_height <= 0:
            return None

        # Use floor on top-left and ceil on bottom-right so scaled chars never clip outside masks.
        orig_x1 = max(0, math.floor(x / scale_x))
        orig_y1 = max(0, math.floor(y / scale_y))
        orig_x2 = min(image_width, math.ceil((x + width) / scale_x))
        orig_y2 = min(image_height, math.ceil((y + height) / scale_y))

        orig_w = orig_x2 - orig_x1
        orig_h = orig_y2 - orig_y1
        if orig_w <= 0 or orig_h <= 0:
            return None
        return cls(x=orig_x1, y=orig_y1, width=orig_w, height=orig_h)


class WordBox(BaseModel):
    """Single OCR word detection with secret-redacted string representation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1, repr=False)
    box: BoundingBox
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    polygon: Polygon | None = Field(default=None, repr=False)

    @field_validator("polygon")
    @classmethod
    def _check_polygon(cls, value: Polygon | None) -> Polygon | None:
        return _validate_polygon_points(value)

    def __repr__(self) -> str:
        return (
            f"WordBox(len={len(self.text)}, box={self.box!r}, "
            f"confidence={self.confidence:.2f})"
        )

    def __str__(self) -> str:
        return self.__repr__()


class CharSpan(BaseModel):
    """Character index range [start, end) inside a TextLine mapped to a WordBox index."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    start: int = Field(ge=0)
    end: int = Field(gt=0)
    word_index: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_range(self) -> CharSpan:
        if self.end <= self.start:
            raise ValueError("CharSpan end must be strictly greater than start")
        return self


class TextLine(BaseModel):
    """Reconstructed horizontal line preserving exact mapping to OCR WordBoxes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(repr=False)
    words: tuple[WordBox, ...] = Field(repr=False)
    spans: tuple[CharSpan, ...]
    box: BoundingBox

    @model_validator(mode="after")
    def _validate_spans(self) -> TextLine:
        word_count = len(self.words)
        text_len = len(self.text)
        for span in self.spans:
            if span.word_index >= word_count:
                raise ValueError(f"Span word_index {span.word_index} out of range")
            if span.end > text_len:
                raise ValueError(f"Span end {span.end} exceeds text length {text_len}")
        return self

    def __repr__(self) -> str:
        return f"TextLine(len={len(self.text)}, words={len(self.words)}, box={self.box!r})"

    def __str__(self) -> str:
        return self.__repr__()


class Detection(BaseModel):
    """Single redaction finding; raw sensitive text is structurally forbidden."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    category: DetectionType
    method: str = Field(min_length=1)
    box: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)
    polygon: Polygon | None = Field(default=None, repr=False)

    @field_validator("polygon")
    @classmethod
    def _check_polygon(cls, value: Polygon | None) -> Polygon | None:
        return _validate_polygon_points(value)


class StageTimingMs(BaseModel):
    """Per-stage execution timings in milliseconds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prep: float = Field(default=0.0, ge=0.0)
    ocr: float = Field(default=0.0, ge=0.0)
    rules: float = Field(default=0.0, ge=0.0)
    multimodal: float = Field(default=0.0, ge=0.0)
    faces_qr: float = Field(default=0.0, ge=0.0)
    masking: float = Field(default=0.0, ge=0.0)
    verification: float = Field(default=0.0, ge=0.0)
    total: float = Field(default=0.0, ge=0.0)


class RedactionAuditLog(BaseModel):
    """Secret-free structured summary emitted after redaction and verification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    counts: dict[DetectionType, int] = Field(default_factory=dict)
    detections: tuple[Detection, ...] = ()
    timings_ms: StageTimingMs = Field(default_factory=StageTimingMs)
    zero_leak_passed: bool
    residual_leaks_count: int = Field(default=0, ge=0)
