# DECISIONS — on-device-pii-redactor

> **What this is:** A log of WHY a library, pattern, or approach was chosen — not just what. Prevents the AI (or future me) from silently reversing a deliberate choice.
> **Rule:** Append-only. To change a decision, add a new entry that supersedes the old one.

## Template
```
### D-000 — Title (YYYY-MM-DD)
- Decision:
- Why:
- Alternatives rejected (and why):
- Chosen by: me / Gemini 4 Hydrogen / both
- Status: active | superseded by D-xxx
```

## Log
### D-001 — Project scaffolded with AI context files (2026-12-06)
- Decision: Keep AI context in `ai/` plus a root agent file (`AGENTS.md`).
- Why: Fresh agent sessions need the same ground truth every time.
- Alternatives rejected: Relying on chat history only.
- Chosen by: me
- Status: active

### D-002 — Stack-agnostic repository hygiene baseline (2026-12-06)
- Decision: Initialize `.gitignore`, `.gitattributes`, `.editorconfig`, and `README.md` before selecting a language or framework.
- Why: Ensures consistent line endings, editor formatting, and secret exclusion from the first commit without prematurely locking in a tech stack.
- Alternatives rejected: Waiting to add git/editor hygiene until after stack scaffolding.
- Chosen by: both
- Status: active
