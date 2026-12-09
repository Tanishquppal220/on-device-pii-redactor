"""CLI entrypoint (`pii-redact`) for offline screenshot and document redaction."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from pii_redactor.detectors import ModelNotFoundError
from pii_redactor.masking import RedactionStyle
from pii_redactor.ocr import OCRBackend, RapidOCRBackend, TesseractBackend
from pii_redactor.pipeline import PipelineMode, redact_image
from pii_redactor.prep import ImagePrepError

app = typer.Typer(
    name="pii-redact",
    help="100% local, offline PII, credential, QR, and face redactor for screenshots.",
    add_completion=False,
)


class OCRChoice(StrEnum):
    """Supported CLI OCR backends."""

    RAPIDOCR = "rapidocr"
    TESSERACT = "tesseract"


def _build_ocr_backend(choice: OCRChoice) -> OCRBackend:
    if choice == OCRChoice.TESSERACT:
        return TesseractBackend()
    return RapidOCRBackend()


@app.command()
def redact_cmd(
    input_path: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=True, dir_okay=False, readable=True),
    ],
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Output sanitized image path (default: *_redacted.png)."),
    ] = None,
    audit: Annotated[
        Path | None,
        typer.Option("--audit", "-a", help="Optional path to save secret-free audit JSON."),
    ] = None,
    mode: Annotated[
        PipelineMode,
        typer.Option("--mode", "-m", help="Pipeline mode: auto, fast, or full."),
    ] = PipelineMode.AUTO,
    style: Annotated[
        RedactionStyle,
        typer.Option(
            "--style",
            "-s",
            help="Replacement style: placeholder (<TAG> badges) or black (solid black boxes).",
        ),
    ] = RedactionStyle.PLACEHOLDER,
    strict_verify: Annotated[
        bool,
        typer.Option(
            "--strict-verify",
            help="Re-scan the full image (OCR + NER) instead of fast cropped-region verify.",
        ),
    ] = False,
    ocr: Annotated[
        OCRChoice,
        typer.Option("--ocr", help="Local OCR engine: rapidocr or tesseract."),
    ] = OCRChoice.RAPIDOCR,
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Local LayoutLMv3 ONNX bundle directory."),
    ] = Path("models/pii_ner_onnx"),
    in_place: Annotated[
        bool,
        typer.Option("--in-place", help="Allow overwriting the original input image."),
    ] = False,
    quiet: Annotated[
        bool,
        typer.Option("--quiet", "-q", help="Suppress summary output on stdout."),
    ] = False,
) -> None:
    """Redact sensitive data, credentials, QR codes, and faces locally on-device."""
    resolved_out = (
        out if out is not None else input_path.with_name(f"{input_path.stem}_redacted.png")
    )
    if resolved_out.resolve() == input_path.resolve() and not in_place:
        typer.echo(
            "Error: refusing to overwrite input image in place without --in-place.",
            err=True,
        )
        raise typer.Exit(code=2)

    try:
        result = redact_image(
            input_path,
            out_path=resolved_out,
            audit_path=audit,
            mode=mode,
            style=style,
            strict_verify=strict_verify,
            ocr_backend=_build_ocr_backend(ocr),
            model_dir=model_dir,
        )
    except (ImagePrepError, ModelNotFoundError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    if not quiet:
        counts_summary = ", ".join(
            f"{count} {cat.value}" for cat, count in sorted(result.audit.counts.items())
        )
        summary = counts_summary if counts_summary else "0 detections"
        typer.echo(
            f"Saved {resolved_out} ({summary}; zero_leak={result.audit.zero_leak_passed}; "
            f"{result.audit.timings_ms.total:.1f} ms)"
        )

    if not result.audit.zero_leak_passed:
        typer.echo(
            f"Zero-Leak Verification FAILED: {result.audit.residual_leaks_count} residual leak(s).",
            err=True,
        )
        raise typer.Exit(code=1)


def main() -> None:
    """Entrypoint wrapper for console script."""
    app()


if __name__ == "__main__":
    main()
