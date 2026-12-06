# ROADMAP — on-device-pii-redactor

> **What this is:** Scoped, atomic tasks. Each task is small enough for ONE prompt and has a clear "done" test. The AI does one at a time.
> **Rule:** If a task touches more than ~3 files or has "and" in the title, split it.

## Task template
```
- [ ] T-000 Title
  - Goal:
  - Files likely touched:
  - Done when:
```

## Now
- [ ] T-001 Define project purpose and requirements
  - Goal: Record what the app does, target users, and core constraints once shared by the user.
  - Files likely touched: `README.md`, `ai/MENTAL-MODEL.md`, `ai/CONSTRAINTS.md`
  - Done when: `MENTAL-MODEL.md` has a plain-English summary and `CONSTRAINTS.md` reflects user rules.

## Next
- [ ] T-002 Select tech stack and toolchain
  - Goal: Choose language, framework, package manager, linter, and test runner, then log choices.
  - Files likely touched: `AGENTS.md`, `ai/ARCHITECTURE.md`, `ai/DECISIONS.md`, `ai/DEPENDENCIES.md`, `ai/CHECKLIST.md`
  - Done when: Stack table, build/test commands, and approved initial dependencies are documented.
- [ ] T-003 Initialize language/framework project skeleton
  - Goal: Create manifest, source layout, and smoke test for the chosen stack.
  - Files likely touched: Stack manifest, `.gitignore`, `ai/ARCHITECTURE.md`
  - Done when: Baseline build/lint/test command runs cleanly.

## Later / ideas
-

## Done
-
