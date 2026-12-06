# ENV.template — on-device-pii-redactor

> **What this is:** Plain-English explanation of every environment variable, secret, and API key. NEVER put real values here. Real values live in `.env` (git-ignored).

| Variable | Required? | What it is | Where to get it | Used in |
|---|---|---|---|---|
| `EXAMPLE_API_KEY` | yes | Key for the example service | Dashboard → API keys | `lib/example.ts` |

## Rules
- `.env` must be in `.gitignore`.
- The AI must never print, log, or commit real values.
- New variable? Add a row here in the same change.
