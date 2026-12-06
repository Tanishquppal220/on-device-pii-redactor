# AI Context Index — on-device-pii-redactor

Created 2026-12-06. These files are the project's shared memory for AI coding agents.

| File | Purpose |
|---|---|
| ../AGENTS.md | Global rules, stack conventions, styling, instructions for the AI |
| CONSTRAINTS.md | Blacklist: files, deps, logic the AI must never touch |
| ARCHITECTURE.md | Stack, DB schema, component map |
| DECISIONS.md | WHY each library/pattern was chosen |
| FLOW.md | How user data moves across APIs, auth, state |
| HANDOVER.md | Current state so a fresh chat can continue |
| CHECKLIST.md | Verification steps before approving a diff |
| BUGS.md | Ledger of hallucinations, regressions, fixes |
| ROADMAP.md | Atomic tasks, one per prompt |
| ROLLBACK.md | Git recovery recipes |
| DEPENDENCIES.md | Approved package list |
| DIFFS.md | Audit trail of approved changes + commit hashes |
| ENV.template.md | What each secret / API key is (no real values) |
| MODELS.md | Which model built which subsystem |
| MENTAL-MODEL.md | Plain-English system logic for the human |
