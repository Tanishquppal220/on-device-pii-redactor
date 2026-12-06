# ROLLBACK — on-device-pii-redactor

> **What this is:** Ready-to-paste git recipes for when an AI refactor goes sideways. Read it BEFORE you need it.
> **Habit:** commit (or stash) before every AI task so there is always a clean point to return to.

## Before every task
```bash
git status            # must be clean
git switch -c ai/<task-id>   # work on a branch
```

## Undo uncommitted changes
```bash
git restore <file>            # one file
git restore .                 # everything tracked
git clean -fd                 # remove new untracked files (check with -n first)
```

## Undo the last commit (keep changes)
```bash
git reset --soft HEAD~1
```

## Undo a commit safely (already pushed)
```bash
git revert <hash>
```

## Throw away the whole AI branch
```bash
git switch main && git branch -D ai/<task-id>
```

## Recover "lost" work
```bash
git reflog            # find the hash, then:
git switch -c rescue <hash>
```

## Restore one file from an earlier commit
```bash
git restore --source=<hash> -- <file>
```

## Known good commits
| Date | Hash | What worked |
|---|---|---|
| 2026-12-06 | `3eb1d5e` | scaffold |
| 2026-12-06 | `b16c3b8` | T-001, T-002 spec + Python 3.12 skeleton (`ruff`, `mypy`, `pytest` passing) |
| 2026-12-06 | `3255281` | T-003 models & image prep + Pair gate (`ruff`, `mypy`, `pytest` 8/8 passing) |
| 2026-12-06 | `97ea0ed` | T-004 pluggable `OCRBackend` (`RapidOCR`, `Tesseract`) & `line_builder.py` (15/15 passing) |
| 2026-12-06 | `15a7b84` | T-004b rotated-polygon preservation & virtual-upright deskewing (`19/19` passing) |
| 2026-12-06 | `efc9762` | T-005 deterministic checksums, typo tolerance, and rule detectors (`25/25` passing) |
| 2026-12-06 | `09ff1f0` | T-006 spatial Label-Neighbor detector (`29/29` passing) |
| 2026-12-06 | `0c4e24a` | T-007a Colab `LayoutLMv3` training & hybrid HF/synthetic corpus (`33/33` passing) |
| 2026-12-06 | `343360d` | T-007b offline `LayoutLMv3` ONNX & Presidio baseline (`37/37` passing) |
| 2026-12-06 | `dafeb91` | T-008 BlazeFace, Haar fallback, & multi-QR detector (`41/41` passing) |
| 2026-12-07 | `6ecfe9e` | T-009 pixel masking & Zero-Leak Verification (`44/44` passing) |
| 2026-12-07 | `64fd3fd` | T-010 end-to-end `RedactionPipeline` & `pii-redact` CLI (`48/48` passing) |
