# DEPENDENCIES — on-device-pii-redactor

> **What this is:** The approved dependency list. The AI may only use what is here. Anything else must be *proposed* with a reason, and I add it myself.
> **Why:** Stops hallucinated or bloated packages (typo-squats included).

## Approved
| Package | Version | Purpose | Approved on |
|---|---|---|---|
| `opencv-python-headless` | `>=5.1,<6.0` | Image prep, black box masking, pixelate + Gaussian face blur | 2026-12-06 |
| `pillow` | `>=12.0,<14.0` | PNG/JPG image I/O and synthetic screenshot rendering | 2026-12-06 |
| `numpy` | `>=2.4,<3.0` | Pixel array manipulation | 2026-12-06 |
| `rapidocr-onnxruntime` | `>=1.4,<2.0` | Primary local CPU OCR engine (via ONNXRuntime) | 2026-12-06 |
| `pytesseract` | `>=0.3.13,<0.4` | Optional/benchmark OCR backend wrapping local `tesseract` 5.5.5 | 2026-12-06 |
| `presidio-analyzer` | `>=2.2,<3.0` | Local PII NER analyzer | 2026-12-06 |
| `spacy` | `>=3.8,<4.0` | NLP backend for Presidio (`en_core_web_sm`) | 2026-12-06 |
| `mediapipe` | `>=1.3,<2.0` | Local BlazeFace face detection | 2026-12-06 |
| `pydantic` | `>=2.14,<3.0` | Typed models and secret-free `RedactionAuditLog` schema | 2026-12-06 |
| `typer` | `>=0.29,<1.0` | CLI entrypoint (`pii-redact`) | 2026-12-06 |
| `onnxruntime` | `>=1.32,<2.0` | Offline INT8 ONNX inference (`LayoutLMv3`) | 2026-12-06 |
| `tokenizers` | `>=0.23,<1.0` | Fast Rust tokenizer for offline `LayoutLMv3` inference | 2026-12-06 |
| `streamlit` | `>=1.40,<2.0` | Local interactive showcase UI (`T-012`) with telemetry disabled | 2026-12-09 |
| `pytest` (dev) | `>=9.2,<10.0` | Unit, integration, and zero-leak verification tests | 2026-12-06 |
| `ruff` (dev) | `>=0.17,<1.0` | Linter and formatter | 2026-12-06 |
| `mypy` (dev) | `>=2.4,<3.0` | Static type checker | 2026-12-06 |

## Proposed (awaiting my approval)
| Package | Why needed | Alternatives considered |
|---|---|---|
| `fastapi` + `uvicorn` | Optional local HTTP sidecar for AI browser agents (later phase) | CLI invocation (`pii-redact`) |

## Banned
| Package | Reason |
|---|---|
| Cloud LLM / external API SDKs (`openai`, `anthropic`, `google-genai`) | Violates 100% offline on-device privacy constraint |
