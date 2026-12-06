"""Image loading, EXIF/alpha normalization, conditional upscaling, and dark-mode prep."""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps, UnidentifiedImageError

from pii_redactor.models import BoundingBox, Polygon

MAX_IMAGE_PIXELS = 40_000_000
DEFAULT_UPSCALE_MIN_WIDTH = 1400
DEFAULT_UPSCALE_MIN_DIM = 1200
DEFAULT_TARGET_SCALE = 2.0
DEFAULT_MAX_SCALED_EDGE = 2800
DARK_MODE_LUMA_THRESHOLD = 90.0


class ImagePrepError(ValueError):
    """Raised when an input image cannot be decoded or exceeds safe limits."""


@dataclass(frozen=True, slots=True)
class PreparedImage:
    """Normalized original-grid image and OCR-ready scaled view(s)."""

    original_rgb: NDArray[np.uint8]
    ocr_rgb: NDArray[np.uint8]
    dark_variant_rgb: NDArray[np.uint8] | None
    orig_width: int
    orig_height: int
    ocr_width: int
    ocr_height: int
    scale_x: float
    scale_y: float
    is_dark_mode: bool

    def map_box_to_original(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> BoundingBox | None:
        """Map an OCR-space bounding box back to original image pixels."""
        return BoundingBox.from_unscaled(
            x=x,
            y=y,
            width=width,
            height=height,
            scale_x=self.scale_x,
            scale_y=self.scale_y,
            image_width=self.orig_width,
            image_height=self.orig_height,
        )

    def map_polygon_to_original(
        self,
        polygon: Sequence[Sequence[float]],
    ) -> Polygon | None:
        """Map an OCR-space polygon back to clamped original integer pixel coordinates."""
        if len(polygon) < 3 or self.orig_width <= 0 or self.orig_height <= 0:
            return None
        mapped: list[tuple[int, int]] = []
        for pt in polygon:
            ox = max(0, min(self.orig_width, round(float(pt[0]) / self.scale_x)))
            oy = max(0, min(self.orig_height, round(float(pt[1]) / self.scale_y)))
            mapped.append((ox, oy))
        return tuple(mapped)


def _pil_to_opaque_rgb(pil_image: Image.Image, max_pixels: int) -> NDArray[np.uint8]:
    """Apply EXIF orientation, composite transparency onto white, and convert to RGB."""
    width, height = pil_image.size
    if width <= 0 or height <= 0:
        raise ImagePrepError("Image has empty dimensions")
    if width * height > max_pixels:
        raise ImagePrepError(
            f"Image pixel count {width * height} exceeds safety limit {max_pixels}"
        )

    transposed = ImageOps.exif_transpose(pil_image)
    if transposed.mode in ("RGBA", "LA") or (
        transposed.mode == "P" and "transparency" in transposed.info
    ):
        rgba = transposed.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(background, rgba).convert("RGB")
    else:
        rgb = transposed.convert("RGB")

    return np.asarray(rgb, dtype=np.uint8)


def _array_to_opaque_rgb(array: NDArray[np.uint8], max_pixels: int) -> NDArray[np.uint8]:
    """Normalize a grayscale, RGB, or RGBA uint8 NumPy array to opaque RGB."""
    if array.ndim not in (2, 3) or array.size == 0:
        raise ImagePrepError("Input array must be non-empty 2D or 3D image data")
    if array.dtype != np.uint8:
        raise ImagePrepError(f"Expected uint8 image array, got {array.dtype}")

    height, width = array.shape[:2]
    if width <= 0 or height <= 0:
        raise ImagePrepError("Image array has empty dimensions")
    if width * height > max_pixels:
        raise ImagePrepError(
            f"Image pixel count {width * height} exceeds safety limit {max_pixels}"
        )

    if array.ndim == 2:
        pil_img = Image.fromarray(array, mode="L")
        return _pil_to_opaque_rgb(pil_img, max_pixels=max_pixels)

    channels = array.shape[2]
    if channels == 3:
        return np.ascontiguousarray(array, dtype=np.uint8)
    if channels == 4:
        pil_img = Image.fromarray(array, mode="RGBA")
        return _pil_to_opaque_rgb(pil_img, max_pixels=max_pixels)
    raise ImagePrepError(f"Unsupported channel count: {channels}")


def _build_dark_variant(ocr_rgb: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Invert dark-mode RGB and apply mild CLAHE on luminance for secondary OCR."""
    inverted = cv2.bitwise_not(ocr_rgb)
    lab = cv2.cvtColor(inverted, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    merged = cv2.merge((enhanced_l, a_channel, b_channel))
    return np.asarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB), dtype=np.uint8)


def load_and_prepare(
    source: str | Path | bytes | NDArray[np.uint8],
    *,
    max_pixels: int = MAX_IMAGE_PIXELS,
    upscale_min_width: int = DEFAULT_UPSCALE_MIN_WIDTH,
    upscale_min_dim: int = DEFAULT_UPSCALE_MIN_DIM,
    target_scale: float = DEFAULT_TARGET_SCALE,
    max_scaled_edge: int = DEFAULT_MAX_SCALED_EDGE,
) -> PreparedImage:
    """Load an image (path, bytes, or RGB/RGBA array) and prepare it for local OCR.

    Note: NumPy array inputs are expected in RGB (or grayscale / RGBA) channel order.
    """
    if target_scale < 1.0:
        raise ValueError("target_scale must be >= 1.0")
    if max_scaled_edge <= 0 or max_pixels <= 0:
        raise ValueError("max_scaled_edge and max_pixels must be positive")

    original_rgb: NDArray[np.uint8]
    if isinstance(source, np.ndarray):
        original_rgb = _array_to_opaque_rgb(source, max_pixels=max_pixels)
    elif isinstance(source, bytes):
        if not source:
            raise ImagePrepError("Input image bytes are empty")
        try:
            with Image.open(io.BytesIO(source)) as img:
                original_rgb = _pil_to_opaque_rgb(img, max_pixels=max_pixels)
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
            raise ImagePrepError(f"Failed to decode image bytes: {exc}") from exc
    elif isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise ImagePrepError(f"Image file not found: {path}")
        try:
            with Image.open(path) as img:
                original_rgb = _pil_to_opaque_rgb(img, max_pixels=max_pixels)
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
            raise ImagePrepError(f"Failed to decode image file '{path}': {exc}") from exc
    else:
        raise TypeError(f"Unsupported image source type: {type(source).__name__}")

    orig_height, orig_width = original_rgb.shape[:2]

    # Upscale only smaller/lower-DPI screenshots, capped to keep CPU OCR memory/latency bounded.
    should_upscale = (
        orig_width < upscale_min_width or min(orig_width, orig_height) < upscale_min_dim
    )
    long_edge = max(orig_width, orig_height)
    if should_upscale and target_scale > 1.0 and long_edge < max_scaled_edge:
        max_allowed_scale = max_scaled_edge / long_edge
        chosen_scale = min(target_scale, max_allowed_scale)
        ocr_width = max(orig_width, round(orig_width * chosen_scale))
        ocr_height = max(orig_height, round(orig_height * chosen_scale))
        ocr_rgb = np.asarray(
            cv2.resize(original_rgb, (ocr_width, ocr_height), interpolation=cv2.INTER_CUBIC),
            dtype=np.uint8,
        )
    else:
        ocr_width = orig_width
        ocr_height = orig_height
        ocr_rgb = original_rgb

    scale_x = ocr_width / orig_width
    scale_y = ocr_height / orig_height

    gray = cv2.cvtColor(ocr_rgb, cv2.COLOR_RGB2GRAY)
    median_luma = float(np.median(gray))
    is_dark_mode = median_luma < DARK_MODE_LUMA_THRESHOLD
    dark_variant_rgb = _build_dark_variant(ocr_rgb) if is_dark_mode else None

    return PreparedImage(
        original_rgb=original_rgb,
        ocr_rgb=ocr_rgb,
        dark_variant_rgb=dark_variant_rgb,
        orig_width=orig_width,
        orig_height=orig_height,
        ocr_width=ocr_width,
        ocr_height=ocr_height,
        scale_x=scale_x,
        scale_y=scale_y,
        is_dark_mode=is_dark_mode,
    )
