# CONSTRAINTS — on-device-pii-redactor

> **What this is:** A hard blacklist. Anything listed here, the AI must NEVER touch, install, or rewrite without my explicit written approval in the current prompt.
> **Who reads it:** The AI, before every task. **Who edits it:** Me (the AI may only *propose* additions).

## Never-touch files
<!-- Example: `src/auth/**`, `prisma/migrations/**`, `.env*` -->
- (none yet)

## Never-touch dependencies / versions
<!-- Example: Do not upgrade `next` past 14.x -->
- (none yet)

## Never-change logic
<!-- Example: Do not alter the pricing calculation in `lib/billing.ts` -->
- (none yet)

## Forbidden behaviours
- Never rewrite a whole file when a targeted edit works.
- Never delete tests to make them pass.
- Never add a dependency that is not in DEPENDENCIES.md.
- Never hardcode secrets, keys, or URLs.
- Never touch more than the files named in the current task.
