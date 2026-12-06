# CHECKLIST — on-device-pii-redactor

> **What this is:** Hard verification steps to PROVE AI-written code works before I approve a diff. "It looks right" does not count.
> **Rule:** The AI must run these and paste real output, not claim success.

## Always
- [ ] Project builds / imports cleanly with no new errors
- [ ] Lint (`ruff`) and type-check (`mypy`) pass
- [ ] Existing tests (`pytest`) pass; no tests deleted or weakened
- [ ] Only the files named in the task were changed (`git diff --stat`)
- [ ] No new dependencies, or they were approved in `ai/DEPENDENCIES.md`
- [ ] No secrets, raw PII values, or debug leftovers in code, logs, or diff
- [ ] `ai/CONSTRAINTS.md` not violated

## Per task
- [ ] Pre-implementation loophole review completed with user and edge-case tests added
- [ ] Task's acceptance criteria (from `ai/ROADMAP.md`) manually exercised
- [ ] One happy path and one failure/edge case tried
- [ ] New behaviour has a test, or a stated reason why not

## Commands
```bash
uv run ruff check src tests
uv run mypy src
uv run pytest -v
```
