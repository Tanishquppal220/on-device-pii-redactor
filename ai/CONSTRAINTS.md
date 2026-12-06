# CONSTRAINTS — on-device-pii-redactor

> **What this is:** A hard blacklist. Anything listed here, the AI must NEVER touch, install, or rewrite without my explicit written approval in the current prompt.
> **Who reads it:** The AI, before every task. **Who edits it:** Me (the AI may only *propose* additions).

## Never-touch files
<!-- Example: `src/auth/**`, `prisma/migrations/**`, `.env*` -->
- `.env*`

## Never-touch dependencies / versions
- Python version pinned to `3.12` (`.python-version`) — do not switch to 3.14 without confirming all CV/ML wheels work.
- Do not add cloud AI SDKs (`openai`, `anthropic`, `google-genai`, etc.) or telemetry packages.

## Never-change logic
- Never replace solid black text masking with blur/transparency (black boxes must be irreversible).
- Never bypass or weaken Verhoeff / Luhn checksum validation or Zero-Leak Verification failure checks.
- Never log, serialize, or return raw detected PII strings in `RedactionAuditLog` or error messages.

## Forbidden behaviours
- Never make outbound network calls during redaction/inference runtime.
- Never commit real personal screenshots, real Aadhaar/PAN/card numbers, or real credentials in `tests/` or `benchmarks/`.
- Never rewrite a whole file when a targeted edit works.
- Never delete tests to make them pass.
- Never add a dependency that is not in `ai/DEPENDENCIES.md`.
- Never hardcode secrets, keys, or URLs.
- Never touch more than the files named in the current task.
