# Marketing Campaign Optimization Agent & Evaluator

## Setup

From the repository root:

```bash
pip install -r code/requirements.txt
```

Set your Gemini API key in your shell before running (never store keys in files):

```powershell
$env:GEMINI_API_KEY = "YOUR_KEY_HERE"
```

## Reproduce `output.csv` (500 Scored Requests)

```powershell
python code/main.py --models gemini-3.1-flash-lite,gemini-3.5-flash-lite --fallback-models gemma-4-31b-it,gemma-4-26b-a4b-it,ollama --workers 8
```

The runner:
- Splits requests round-robin across `gemini-3.1-flash-lite` and `gemini-3.5-flash-lite` (12 RPM, 200k TPM, 450/day cap each), overflowing automatically to `gemma-4-31b-it`, `gemma-4-26b-a4b-it`, and local Ollama if daily caps or transient quota errors occur.
- Checkpoints progress to `code/cache/checkpoint_full.jsonl`, logs every call to `code/cache/usage_full.jsonl`, writes per-case traces to `code/traces/<case_id>.json`, and always rewrites `output.csv` at the repository root on exit (including `Ctrl+C`).
- Writes token and cost reporting to `code/evaluation/usage_report.md`.

Validate `output.csv` and generate `code/evaluation/evaluation.md`:

```powershell
python code/src/validate_output.py
python code/evaluation/main.py
```

## Architecture & Design

- **Deterministic Data & Math (`code/src/db_tools.py`, `code/src/assembler.py`)**: Enforces strict `as_of` cutoffs across all 8 SQLite databases (`delivery_report`, `outcome_reports`, `secondary_reports`, `case_scopes`, `ad_limits`, `ab_tests`, `video_segment_metrics`, `ads`), pools numerators/denominators before computing rates, ranks and allocates budgets deterministically within per-ad and per-scope caps, and computes `decision_metrics_json`, `evidence_refs_json`, analyzed A/B findings, and test feasibility numbers in code.
- **LLM Reasoning (`code/src/agent.py`, `code/prompts/compact_prompt.md`)**: One compact call per case (plus optional cached multimodal VLM inspection on the 56/500 decision-critical creative/video/peer cases) produces the `rationale`, `creative_recommendations_json`, proposed A/B test design, and any creative-handoff exclusions.
- **Verification & Evaluation (`code/src/verifier.py`, `code/src/evaluator.py`)**: `PlanVerifier` enforces budget reconciliation, eligibility, caps, secondary limits, and valid JSON schema; `PlanEvaluator` independently recomputes metrics from raw SQLite tables, checks `as_of` cutoff compliance on every `evidence_refs_json` ID, and emits one verdict per `case_id` in `evaluation/evaluation.md`.

## Nondeterminism & Cost Notes

- Numeric metrics, budget splits, `unallocated_budget_usd`, `decision_metrics_json`, analyzed comparison findings, and `evidence_refs_json` are deterministic.
- LLM-generated `rationale`, `creative_recommendations_json`, and proposed test wording can vary slightly across runs (`temperature=0.1`) and across overflow models if daily quotas shift calls between models.
- All Google AI Studio calls run on the Free Tier (`$0.00` actual cost); `evaluation/usage_report.md` also reports equivalent Standard Paid Tier list-price estimates for reference.
