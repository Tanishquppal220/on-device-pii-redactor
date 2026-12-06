# ARCHITECTURE — on-device-pii-redactor

> **What this is:** The high-level map of the stack, data model, and component layout. The AI reads this to know where things live and how they fit together.
> **Update when:** a new service, table, route, or major component is added or renamed.

## Stack
| Layer | Choice | Version |
|---|---|---|
| Language / Runtime | Python (`uv`) | `3.12` |
| CLI & Validation | `typer`, `pydantic` | `0.29.x`, `2.14.x` |
| Image Processing & Masking | `opencv-python-headless`, `pillow`, `numpy` | `5.1.x`, `13.0.x`, `2.5.x` |
| Local OCR (Pluggable `OCRBackend`) | `rapidocr-onnxruntime` (primary), `pytesseract` + `tesseract` (optional) | `1.4.4`, `0.3.13` / `5.5.5` |
| Local Multimodal / NER | `LayoutLMv3` INT8 ONNX (`onnxruntime` via `T-007b`) + `presidio-analyzer` / `spacy` baseline | `1.32.x`, `2.2.x` / `3.8.x` |
| Local Face & QR Detection | `mediapipe` (BlazeFace) + `opencv` (`QRCodeDetector`) | `1.3.x`, `5.1.x` |
| Lint / Typecheck / Test | `ruff`, `mypy`, `pytest` | `0.17.x`, `2.4.x`, `9.2.x` |

## Folder structure
```
.
├── .editorconfig
├── .gitattributes
├── .gitignore
├── .python-version
├── AGENTS.md
├── README.md
├── pyproject.toml
├── uv.lock
├── ai/                  # Agent context, constraints, roadmap, decisions, handover
├── src/
│   └── pii_redactor/    # Core 4-layer redaction package + CLI
├── tests/               # Unit, integration, and zero-leak verification tests
└── benchmarks/          # Synthetic screenshot generator & F1/latency evaluator (planned)
```

## Database schema
- None (stateless local image-in / image+audit-JSON-out pipeline).

## Components / modules
| Module | Responsibility | Depends on |
|---|---|---|
| `models.py` | Typed contracts (`BoundingBox`, `WordBox`, `TextLine`, `Detection`, `RedactionAuditLog`) | `pydantic` |
| `prep.py` | Image loading, upscaling with scale tracking, dark-mode preprocessing | `opencv-python-headless`, `numpy` |
| `ocr/` | Pluggable `OCRBackend` protocol (`RapidOCR`, `Tesseract`) + `line_builder.py` char-to-box mapping | `rapidocr-onnxruntime`, `pytesseract` |
| `detectors/` | Checksums (Verhoeff/Luhn + typo norm), patterns/entropy, Label-Neighbor, Multimodal `LayoutLMv3` ONNX / Presidio baseline, BlazeFace + QR | `onnxruntime`, `presidio-analyzer`, `mediapipe` |
| `masking.py` | Box merge/padding, solid black rectangles, pixelate + Gaussian face blur | `opencv-python-headless` |
| `verifier.py` | Zero-leak re-scan pass on sanitized output | `ocr/`, `detectors/` |
| `pipeline.py` & `cli.py` | End-to-end orchestrator, timings, secret-free audit log, CLI | All internal modules, `typer` |

## External services & APIs
- None — 100% offline on-device execution.
