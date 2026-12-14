"""CLI entry point to run the campaign planning agent with multi-model splitting, overflow fallback, and checkpointing."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.agent import CampaignAgent
from src.db_tools import MarketingDB
from src.usage_tracker import DEFAULT_MODEL, LLMClient, UsageTracker
from src.verifier import PlanVerifier


OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _plan_to_csv_row(plan: dict[str, Any]) -> dict[str, str]:
    """Serialize a verified plan dict to compact single-line JSON CSV cells."""
    return {
        "case_id": str(plan["case_id"]),
        "allocations_json": json.dumps(plan["allocations_json"], separators=(",", ":"), ensure_ascii=False),
        "unallocated_budget_usd": str(plan["unallocated_budget_usd"]),
        "decision_metrics_json": json.dumps(plan["decision_metrics_json"], separators=(",", ":"), ensure_ascii=False),
        "creative_recommendations_json": json.dumps(plan["creative_recommendations_json"], separators=(",", ":"), ensure_ascii=False),
        "comparisons_json": json.dumps(plan["comparisons_json"], separators=(",", ":"), ensure_ascii=False),
        "evidence_refs_json": json.dumps(plan["evidence_refs_json"], separators=(",", ":"), ensure_ascii=False),
        "rationale": str(plan["rationale"]).replace("\r", " ").replace("\n", " ").strip(),
    }


def write_output_csv(rows_by_id: dict[str, dict[str, Any]], ordered_case_ids: list[str], out_path: Path) -> None:
    """Write output CSV in UTF-8 with LF line endings matching dataset/output.csv schema."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for cid in ordered_case_ids:
            if cid in rows_by_id:
                writer.writerow(_plan_to_csv_row(rows_by_id[cid]))


def _load_checkpoint(checkpoint_path: Path) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    if checkpoint_path.exists():
        with checkpoint_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                completed[obj["case_id"]] = obj
    return completed


def run_pipeline(
    *,
    input_csv: Path,
    output_csv: Path,
    checkpoint_path: Path,
    usage_log_path: Path,
    usage_report_path: Path,
    traces_dir: Path,
    models: Optional[list[str]] = None,
    fallback_models: Optional[list[str]] = None,
    workers: int = 8,
    limit: Optional[int] = None,
    resume: bool = True,
    disable_vlm: bool = False,
    from_checkpoint: bool = False,
    only_cases: Optional[list[str]] = None,
) -> dict[str, Any]:
    db = MarketingDB()
    requests = db.load_requests(input_csv)
    if limit is not None:
        requests = requests[:limit]
    ordered_ids = [r["case_id"] for r in requests]

    primary_models = [m for m in (models or [DEFAULT_MODEL]) if m]
    overflow_models = [m for m in (fallback_models or []) if m]

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if from_checkpoint:
        completed = _load_checkpoint(checkpoint_path)
        write_output_csv(completed, ordered_ids, output_csv)
        tracker = UsageTracker(log_path=usage_log_path if usage_log_path.exists() else None)
        if usage_log_path.exists():
            tracker.write_markdown_report(usage_report_path, num_requests=len(completed) or len(requests))
        print(f"Rebuilt {output_csv} from {checkpoint_path}: {len([c for c in ordered_ids if c in completed])}/{len(requests)} cases.")
        return {
            "total_requests": len(requests),
            "completed": len([c for c in ordered_ids if c in completed]),
            "errors": [],
            "output_csv": str(output_csv),
            "usage_report_md": str(usage_report_path),
        }

    if not resume:
        if checkpoint_path.exists():
            checkpoint_path.unlink()
        if usage_log_path.exists():
            usage_log_path.unlink()

    completed = _load_checkpoint(checkpoint_path) if resume else {}

    if only_cases:
        target_set = set(only_cases)
        pending = [r for r in requests if r["case_id"] in target_set]
    else:
        pending = [r for r in requests if r["case_id"] not in completed]

    print(
        f"Loaded {len(requests)} requests from {input_csv}. "
        f"Primary models={primary_models}, overflow={overflow_models}. "
        f"Already checkpointed: {len(completed)}. To run: {len(pending)}.",
        flush=True,
    )

    tracker = UsageTracker(log_path=usage_log_path)
    llm = LLMClient(tracker=tracker, model=primary_models[0], fallback_models=overflow_models)
    verifier = PlanVerifier(db=db)
    agent = CampaignAgent(
        db=db, llm=llm, verifier=verifier, traces_dir=traces_dir, enable_vlm_media=not disable_vlm
    )

    ckpt_lock = threading.Lock()
    errors: list[tuple[str, str]] = []

    def _run_one(idx_and_req: tuple[int, dict[str, Any]]) -> tuple[str, Optional[dict[str, Any]], Optional[str]]:
        idx, req = idx_and_req
        cid = req["case_id"]
        chosen_primary = primary_models[idx % len(primary_models)]
        other_primaries = [m for m in primary_models if m != chosen_primary]
        per_case_fallbacks = other_primaries + [m for m in overflow_models if m not in primary_models]
        try:
            plan = agent.run_case(
                cid,
                csv_path=input_csv,
                primary_model=chosen_primary,
                fallback_models=per_case_fallbacks,
            )
            return cid, plan, None
        except Exception as exc:
            return cid, None, repr(exc)

    try:
        if pending:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futs = {pool.submit(_run_one, (i, r)): r["case_id"] for i, r in enumerate(pending)}
                done_count = 0
                for fut in as_completed(futs):
                    cid, plan, err = fut.result()
                    done_count += 1
                    if err is not None or plan is None:
                        errors.append((cid, err or "unknown error"))
                        print(f"[{done_count}/{len(pending)}] ERROR {cid}: {err}", flush=True)
                        continue
                    with ckpt_lock:
                        completed[cid] = plan
                        with checkpoint_path.open("a", encoding="utf-8", newline="\n") as cf:
                            cf.write(json.dumps(plan, ensure_ascii=False) + "\n")
                        if done_count % 5 == 0 or done_count == len(pending):
                            write_output_csv(completed, ordered_ids, output_csv)
                            s = tracker.summary(num_requests=len(completed))
                            print(
                                f"[{done_count}/{len(pending)}] Checkpointed {len(completed)}/{len(requests)} | "
                                f"calls={s['total_calls']} tokens={s['total_tokens']:,} actual=$0.0000 (ref=${s['reference_paid_tier_total_cost_usd']:.4f})",
                                flush=True,
                            )
    except KeyboardInterrupt:
        print("\nInterrupted (Ctrl+C). Flushing checkpointed results to CSV...", flush=True)
    finally:
        write_output_csv(completed, ordered_ids, output_csv)
        tracker.write_markdown_report(usage_report_path, num_requests=len(completed) or len(requests))

    return {
        "total_requests": len(requests),
        "completed": len([c for c in ordered_ids if c in completed]),
        "errors": errors,
        "output_csv": str(output_csv),
        "usage_report_md": str(usage_report_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the campaign planning agent.")
    parser.add_argument("--samples", action="store_true", help="Run on dataset/sample_marketing_requests.csv instead of full 500.")
    parser.add_argument("--from-checkpoint", action="store_true", help="Rebuild output CSV and usage report from existing checkpoint without LLM calls.")
    parser.add_argument("--input", type=Path, default=None, help="Override input CSV path.")
    parser.add_argument("--output", type=Path, default=None, help="Override output CSV path.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Single primary model ID (ignored if --models is set).")
    parser.add_argument("--models", type=str, default="", help="Comma-separated primary models to split cases across in parallel.")
    parser.add_argument("--fallback-models", type=str, default="", help="Comma-separated overflow fallback model IDs (e.g. gemma-4-31b-it,gemma-4-26b-a4b-it,ollama).")
    parser.add_argument("--cases", type=str, default="", help="Comma-separated case_ids to run/rerun specifically.")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent worker threads.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of requests to run.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore and clear existing checkpoint/usage log and start fresh.")
    parser.add_argument("--disable-vlm", action="store_true", help="Disable on-demand VLM media inspection.")
    args = parser.parse_args()

    primary_models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else [args.model]
    fallbacks = [m.strip() for m in args.fallback_models.split(",") if m.strip()]
    only_cases = [c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else None

    if args.samples:
        input_csv = args.input or (REPO_ROOT / "dataset" / "sample_marketing_requests.csv")
        output_csv = args.output or (CODE_DIR / "cache" / "sample_pred_output.csv")
        checkpoint_path = CODE_DIR / "cache" / "checkpoint_samples.jsonl"
        usage_log_path = CODE_DIR / "cache" / "usage_samples.jsonl"
        usage_report_path = CODE_DIR / "cache" / "usage_report_samples.md"
        traces_dir = CODE_DIR / "traces_samples"
    else:
        input_csv = args.input or (REPO_ROOT / "dataset" / "marketing_requests.csv")
        output_csv = args.output or (REPO_ROOT / "output.csv")
        checkpoint_path = CODE_DIR / "cache" / "checkpoint_full.jsonl"
        usage_log_path = CODE_DIR / "cache" / "usage_full.jsonl"
        usage_report_path = CODE_DIR / "evaluation" / "usage_report.md"
        traces_dir = CODE_DIR / "traces"

    res = run_pipeline(
        input_csv=input_csv,
        output_csv=output_csv,
        checkpoint_path=checkpoint_path,
        usage_log_path=usage_log_path,
        usage_report_path=usage_report_path,
        traces_dir=traces_dir,
        models=primary_models,
        fallback_models=fallbacks,
        workers=args.workers,
        limit=args.limit,
        resume=not args.no_resume,
        disable_vlm=args.disable_vlm,
        from_checkpoint=args.from_checkpoint,
        only_cases=only_cases,
    )
    print(json.dumps(res, indent=2))
    if res["errors"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
