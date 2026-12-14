"""Diff predicted CSV against dataset/sample_output.csv (supports partial checkpoints)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _norm_allocs(raw: str) -> list[tuple[str, str, float]]:
    arr = json.loads(raw)
    items = [(x["ad_variant_id"], x["scope"]["scope_id"], round(float(x["allocation_usd"]), 2)) for x in arr]
    return sorted(items)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", type=Path, default=Path("code/cache/sample_pred_output.csv"))
    parser.add_argument("--gold", type=Path, default=Path("dataset/sample_output.csv"))
    parser.add_argument("--show-missing", action="store_true", help="Also list gold cases not yet in pred.")
    args = parser.parse_args()

    gold = {r["case_id"]: r for r in csv.DictReader(args.gold.open("r", encoding="utf-8", newline=""))}
    pred = {r["case_id"]: r for r in csv.DictReader(args.pred.open("r", encoding="utf-8", newline=""))}

    present_ids = [cid for cid in gold if cid in pred]
    missing_ids = [cid for cid in gold if cid not in pred]

    exact_alloc = 0
    exact_unalloc = 0
    exact_ab = 0
    exact_prop = 0
    exact_cr = 0
    diffs = []

    for cid in present_ids:
        g = gold[cid]
        p = pred[cid]
        ga = _norm_allocs(g["allocations_json"])
        pa = _norm_allocs(p["allocations_json"])
        gu = round(float(g["unallocated_budget_usd"]), 2)
        pu = round(float(p["unallocated_budget_usd"]), 2)
        g_ab = {c.get("comparison_id") for c in json.loads(g["comparisons_json"]) if c.get("status") == "analyzed"}
        p_ab = {c.get("comparison_id") for c in json.loads(p["comparisons_json"]) if c.get("status") == "analyzed"}
        g_prop = sum(1 for c in json.loads(g["comparisons_json"]) if c.get("status") == "proposed")
        p_prop = sum(1 for c in json.loads(p["comparisons_json"]) if c.get("status") == "proposed")
        g_cr = len(json.loads(g["creative_recommendations_json"]))
        p_cr = len(json.loads(p["creative_recommendations_json"]))

        if ga == pa:
            exact_alloc += 1
        if abs(gu - pu) < 1e-6:
            exact_unalloc += 1
        if g_ab == p_ab:
            exact_ab += 1
        if (g_prop > 0) == (p_prop > 0):
            exact_prop += 1
        if (g_cr > 0) == (p_cr > 0):
            exact_cr += 1

        if ga != pa or abs(gu - pu) >= 1e-6 or g_ab != p_ab or (g_prop > 0) != (p_prop > 0) or (g_cr > 0) != (p_cr > 0):
            diffs.append(
                {
                    "case_id": cid,
                    "alloc_match": ga == pa,
                    "unalloc_match": abs(gu - pu) < 1e-6,
                    "gold_alloc": ga,
                    "pred_alloc": pa,
                    "gold_unalloc": gu,
                    "pred_unalloc": pu,
                    "gold_ab": sorted(x for x in g_ab if x),
                    "pred_ab": sorted(x for x in p_ab if x),
                    "gold_prop": g_prop,
                    "pred_prop": p_prop,
                    "gold_cr": g_cr,
                    "pred_cr": p_cr,
                }
            )

    n = len(present_ids)
    print(f"Compared {n} predicted cases (out of {len(gold)} gold; missing={len(missing_ids)}):")
    if n:
        print(f"  Exact allocations match:        {exact_alloc}/{n}")
        print(f"  Exact unallocated match:        {exact_unalloc}/{n}")
        print(f"  Analyzed AB comparison match:   {exact_ab}/{n}")
        print(f"  Proposed-test presence match:   {exact_prop}/{n}")
        print(f"  Creative-rec presence match:    {exact_cr}/{n}")
        print(f"  Present cases with any diff:    {len(diffs)}")
        for d in diffs:
            print(" ", json.dumps(d, ensure_ascii=False))
    if args.show_missing and missing_ids:
        print("Missing case_ids:", missing_ids)


if __name__ == "__main__":
    main()
