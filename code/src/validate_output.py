"""Validate generated output.csv against dataset/marketing_requests.csv and dataset/output.csv."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.db_tools import MarketingDB


EXPECTED_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

JSON_COLUMNS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-csv", type=Path, default=REPO_ROOT / "output.csv")
    parser.add_argument("--requests-csv", type=Path, default=REPO_ROOT / "dataset" / "marketing_requests.csv")
    args = parser.parse_args()

    if not args.output_csv.exists():
        print(f"ERROR: {args.output_csv} does not exist.")
        sys.exit(1)

    db = MarketingDB()
    reqs = {r["case_id"]: r for r in db.load_requests(args.requests_csv)}

    with args.output_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != EXPECTED_HEADER:
            print(f"BAD HEADER:\n  got:      {header}\n  expected: {EXPECTED_HEADER}")
            sys.exit(1)

    with args.output_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    seen_ids: list[str] = []
    dup_ids: list[str] = []
    bad_rows: dict[str, list[str]] = {}

    for row in rows:
        cid = row["case_id"]
        if cid in seen_ids:
            dup_ids.append(cid)
        seen_ids.append(cid)

        errs: list[str] = []
        if cid not in reqs:
            errs.append("unknown case_id")
            bad_rows[cid] = errs
            continue

        budget = float(reqs[cid]["budget_usd"])
        parsed_allocs = []
        for col in JSON_COLUMNS:
            try:
                val = json.loads(row[col])
                if not isinstance(val, list):
                    errs.append(f"{col} is not a JSON array")
                elif col == "allocations_json":
                    parsed_allocs = val
            except Exception as exc:
                errs.append(f"{col} invalid JSON: {exc}")

        try:
            unalloc = float(row["unallocated_budget_usd"])
        except Exception:
            unalloc = -1.0
            errs.append("unallocated_budget_usd not numeric")

        total_alloc = sum(float(a.get("allocation_usd", 0) or 0) for a in parsed_allocs if isinstance(a, dict))
        if total_alloc > budget + 1e-6:
            errs.append(f"allocations {total_alloc} > budget {budget}")
        if abs((budget - total_alloc) - unalloc) > 0.02:
            errs.append(f"unallocated {unalloc} != budget {budget} - alloc {total_alloc}")
        if not str(row.get("rationale") or "").strip():
            errs.append("empty rationale")

        if errs:
            bad_rows[cid] = errs

    missing_ids = [cid for cid in reqs if cid not in set(seen_ids)]
    print(f"File: {args.output_csv}")
    print(f"  Rows: {len(rows)} (expected {len(reqs)}) | Unique case_ids: {len(set(seen_ids))} | Duplicates: {len(dup_ids)}")
    print(f"  Missing case_ids: {len(missing_ids)}")
    print(f"  Bad rows: {len(bad_rows)}")

    if dup_ids:
        print("  Duplicate IDs:", dup_ids)
    if missing_ids:
        print("  Missing IDs:", missing_ids[:30], ("..." if len(missing_ids) > 30 else ""))
    for cid, errs in bad_rows.items():
        print(f"  BAD {cid}: {errs}")

    rerun_ids = sorted(set(missing_ids) | set(bad_rows.keys()))
    if rerun_ids:
        print("\nRerun failed/missing cases with:")
        print(
            f"python code/main.py --models gemini-3.1-flash-lite,gemini-3.5-flash-lite "
            f"--fallback-models gemma-4-31b-it,gemma-4-26b-a4b-it,ollama --workers 8 --cases {','.join(rerun_ids)}"
        )
        sys.exit(1)
    print(f"VALIDATION PASSED: {len(rows)}/{len(reqs)} rows valid.")


if __name__ == "__main__":
    main()
