# CHECKLIST — on-device-pii-redactor

> **What this is:** Hard verification steps to PROVE AI-written code works before I approve a diff. "It looks right" does not count.
> **Rule:** The AI must run these and paste real output, not claim success.

## Always
- [ ] Project builds / compiles with no new errors
- [ ] Lint and type-check pass
- [ ] Existing tests pass; no tests deleted or weakened
- [ ] Only the files named in the task were changed (`git diff --stat`)
- [ ] No new dependencies, or they were approved in DEPENDENCIES.md
- [ ] No secrets, keys, or debug leftovers in the diff
- [ ] CONSTRAINTS.md not violated

## Per task
- [ ] Task's acceptance criteria (from ROADMAP.md) manually exercised
- [ ] One happy path and one failure/edge case tried
- [ ] New behaviour has a test, or a stated reason why not

## Commands
```
# fill in: build, lint, typecheck, test
```
