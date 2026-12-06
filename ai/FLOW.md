# FLOW — on-device-pii-redactor

> **What this is:** How user data moves through the system — client, APIs, auth, state, database. Use Mermaid so the AI can read and edit it.
> **Update when:** an endpoint, auth step, or state store changes.

## Auth flow
- No user authentication or remote API calls; runs strictly locally on-device.

## Main data flow
```mermaid
flowchart LR
  Img["Input Screenshot (PNG/JPG)"] --> Prep["prep.py: Upscale & Dark-Mode Normalize"]
  Prep --> OCR["OCRBackend: WordBoxes (x,y,w,h)"]
  OCR --> Lines["line_builder.py: Horizontal Lines + Char-to-Box Map"]
  Lines --> DetRules["detectors/patterns.py + checksums.py (Verhoeff/Luhn + Typo Norm)"]
  Lines --> DetNeighbor["detectors/label_neighbor.py (Password/CVV/PIN/API Key)"]
  Lines --> DetMM["detectors/multimodal_ner.py (LayoutLMv3 INT8 ONNX: Pixels + Boxes + Text)"]
  Img --> DetMM
  Img --> DetFace["detectors/faces.py (MediaPipe BlazeFace + QRCodeDetector)"]
  DetRules --> Mask["masking.py: Pad + Merge + Black Box / Face Blur"]
  DetNeighbor --> Mask
  DetMM --> Mask
  DetFace --> Mask
  Mask --> Sanitized["Sanitized Image"]
  Sanitized --> Verify["verifier.py: Zero-Leak Re-Scan"]
  Verify --> Output["Sanitized Image + Secret-Free RedactionAuditLog"]
```

## State management
- Stateless per-image processing; temporary normalized/upscaled buffers stay in memory only and raw text is discarded after redaction (never persisted in audit logs).

## CLI / Library surface
| Interface | Target | Purpose |
|---|---|---|
| Python API | `pii_redactor.redact_image(...)` | Library call for local agents/scripts |
| CLI | `pii-redact <input> --out <path> --audit <json>` | Local file redaction + JSON audit report |
| Benchmark | `python -m pii_redactor.benchmark` | Synthetic dataset Precision/Recall/F1 & latency |
