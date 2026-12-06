# On-Device Visual PII & Credential Redactor

100% local, offline image-redaction filter for screenshots and document images (`PNG`/`JPG`). Before an image leaves the device (e.g., to a cloud AI assistant or browser agent), the pipeline detects sensitive personal data, credentials, and human faces, masks them irreversibly, emits a secret-free Redaction Audit Log, and runs a Zero-Leak Verification pass.

## 4-Layer Local Pipeline

1. **Image Prep & Coordinate-Preserving OCR** — Upscales/enhances UI & dark-mode text and reconstructs horizontal lines while preserving character-to-word bounding boxes (`OCRBackend` pluggable protocol: `rapidocr-onnxruntime` primary, `tesseract` optional).
2. **Deterministic Rules, Checksums & Context Neighbors** — Verhoeff checksum (Aadhaar), Luhn checksum (Credit/Debit cards), PAN/Email/Phone/API-key regexes + entropy, OCR lookalike normalization (`O→0`, `I/l→1`, `S→5`), and spatial Label-Neighbor rules for visible passwords/PINs/CVVs/secrets.
3. **Local AI for Unstructured PII & Faces** — Presidio + spaCy NER for names/addresses/organizations and MediaPipe BlazeFace for human faces.
4. **Pixel Masking, Zero-Leak Verification & Benchmarking** — Solid black OpenCV rectangles for sensitive text, irreversible pixelation + Gaussian blur for faces, second-pass zero-leak check, and synthetic screenshot evaluation (Precision, Recall, F1, latency).

## Development

- Python `3.12` managed via `uv`
- Agent instructions: [AGENTS.md](AGENTS.md)
- AI context index: [ai/README.md](ai/README.md)
