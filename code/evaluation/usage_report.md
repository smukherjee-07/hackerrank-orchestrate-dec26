# Token Usage and Cost Report

- **Billing tier:** Google AI Studio Free Tier
- **Requests in run:** 500
- **Total model calls:** 552
- **Total input tokens:** 1,070,362
- **Total output tokens (candidates + thoughts):** 240,162 (candidates: 200,778, thoughts: 39,384)
- **Total tokens:** 1,310,524
- **Average tokens per request:** 2,621.05
- **Actual total cost (Free Tier):** $0.0000
- **Actual cost per request (Free Tier):** $0.000000
- **Estimated paid-tier list-price cost (reference only):** $0.7313 ($0.001463 / request)

## Per-Model Breakdown

| Provider | Model | Calls | Input Tokens | Output Tokens (Cand + Thoughts) | Total Tokens | Actual Cost (Free Tier) | Ref. Paid-Tier List Cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| google-genai | `gemini-3.5-flash-lite` | 275 | 528,441 | 77,051 (77,051 + 0) | 605,492 | $0.0000 | $0.3512 |
| google-genai | `gemini-3.1-flash-lite` | 277 | 541,921 | 163,111 (123,727 + 39,384) | 705,032 | $0.0000 | $0.3801 |

## Pricing Basis (Free Tier vs. Paid-Tier List Prices)

- `gemini-3.5-flash-lite`: Free Tier actual `$0.00`; paid-tier list price `$0.30` / 1M input tokens, `$2.50` / 1M output tokens (including thinking tokens).
- `gemini-3.1-flash-lite`: Free Tier actual `$0.00`; paid-tier list price `$0.25` / 1M input tokens, `$1.50` / 1M output tokens (including thinking tokens).
