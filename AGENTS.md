# on-device-pii-redactor — Agent Instructions

You are working on **on-device-pii-redactor** using **Gemini 4 Hydrogen**. Follow this file on every task.

## Before you do anything
Read, in this order: `ai/HANDOVER.md` → `ai/CONSTRAINTS.md` → `ai/ARCHITECTURE.md` → `ai/ROADMAP.md`. Read others (`FLOW.md`, `DEPENDENCIES.md`, `DECISIONS.md`) only when relevant.

## Working rules
0. **Pair Programming & Loophole Gate (before coding any `ROADMAP.md` task):**
   - Present the feature brief (files, data contracts, assumptions) to the user first.
   - Collaboratively identify loopholes (privacy/security, geometry/OCR accuracy, edge cases, performance) and agree on fixes *before* writing implementation code.
1. One task per prompt, taken from `ai/ROADMAP.md`. Do not start the next one.
2. Obey `ai/CONSTRAINTS.md` absolutely. If a task needs to break it, stop and ask.
3. Make the smallest diff that works. No full-file rewrites unless I ask.
4. Do not add dependencies not listed in `ai/DEPENDENCIES.md`. Propose them instead.
5. If unsure, say so. Never invent APIs, packages, flags, or file contents — check the code.
6. Finish by running the steps in `ai/CHECKLIST.md` and reporting the result honestly.
7. At the end of a task, update `HANDOVER.md`, and log changes in `DIFFS.md`, new choices in `DECISIONS.md`, mistakes in `BUGS.md`.

## Style & conventions
- Language / framework: Python 3.12 (`uv`), CLI (`typer`) + library (`src/pii_redactor`)
- Formatting / lint: `ruff` (line length 100, target `py312`), strict type annotations checked by `mypy`
- Naming: `snake_case` modules/functions, `PascalCase` classes/dataclasses/enums, `UPPER_SNAKE_CASE` constants
- Styling (UI): N/A (CLI / local library first)
- Testing: `pytest` in `tests/`; never use real PII in tests or logs

## Communication
- Explain changes in plain English, briefly.
- List every file you touched.
- Flag anything you were unsure about.
