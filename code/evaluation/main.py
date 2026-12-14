"""CLI entry point to run the evaluator and write evaluation/evaluation.md."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.db_tools import MarketingDB
from src.evaluator import PlanEvaluator


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate generated output.csv and traces.")
    parser.add_argument("--samples", action="store_true", help="Evaluate sample_output or sample prediction.")
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--requests-csv", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--traces-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.samples:
        req_csv = args.requests_csv or (REPO_ROOT / "dataset" / "sample_marketing_requests.csv")
        out_csv = args.output_csv or (CODE_DIR / "cache" / "sample_pred_output.csv")
        rep_md = args.report or (CODE_DIR / "cache" / "evaluation_samples.md")
        tr_dir = args.traces_dir or (CODE_DIR / "traces_samples")
    else:
        req_csv = args.requests_csv or (REPO_ROOT / "dataset" / "marketing_requests.csv")
        out_csv = args.output_csv or (REPO_ROOT / "output.csv")
        rep_md = args.report or (EVAL_DIR / "evaluation.md")
        tr_dir = args.traces_dir or (CODE_DIR / "traces")

    db = MarketingDB()
    evaluator = PlanEvaluator(db=db)
    summary = evaluator.evaluate_file(
        output_csv=out_csv,
        requests_csv=req_csv,
        evaluation_md=rep_md,
        traces_dir=tr_dir if tr_dir.exists() else None,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
