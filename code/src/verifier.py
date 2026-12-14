"""Deterministic verification and repair of LLM-generated campaign plans."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Optional

from src.db_tools import MarketingDB, _connect_ro


def _format_num(val: float) -> int | float:
    r = round(float(val), 2)
    if abs(r - round(r)) < 1e-9:
        return int(round(r))
    return r


class PlanVerifier:
    """Validates and repairs hard constraints on a campaign plan using MarketingDB ground truth."""

    def __init__(self, db: MarketingDB) -> None:
        self.db = db
        self._valid_source_ids = self._load_all_source_ids()

    def _load_all_source_ids(self) -> set[str]:
        ids: set[str] = set()
        queries = [
            ("ads.sqlite", "SELECT ad_id FROM ads UNION SELECT campaign_id FROM ads"),
            ("case_scopes.sqlite", "SELECT scope_id FROM case_scopes UNION SELECT case_id FROM case_scopes WHERE case_id IS NOT NULL"),
            ("ad_limits.sqlite", "SELECT limit_id FROM ad_limits"),
            ("delivery_report.sqlite", "SELECT delivery_id FROM delivery_report"),
            ("outcome_reports.sqlite", "SELECT report_id FROM outcome_reports"),
            ("secondary_reports.sqlite", "SELECT report_id FROM secondary_reports"),
            ("ab_tests.sqlite", "SELECT comparison_id FROM ab_tests UNION SELECT arm_id FROM ab_tests"),
            ("video_segment_metrics.sqlite", "SELECT segment_report_id FROM video_segment_metrics"),
        ]
        for db_name, sql in queries:
            with _connect_ro(self.db.dataset_dir / db_name) as conn:
                for row in conn.execute(sql).fetchall():
                    if row[0]:
                        ids.add(str(row[0]))
        return ids

    def verify_and_repair(
        self,
        plan: dict[str, Any],
        case_id: str,
        csv_path: Optional[Path] = None,
    ) -> tuple[dict[str, Any], list[str]]:
        """Verify hard rules and repair/normalize schema & arithmetic violations. Returns (plan, issues)."""
        issues: list[str] = []
        rb = self.db.get_request_and_brief(case_id, csv_path=csv_path)
        req = rb["request"]
        perf = self.db.get_scope_performance(case_id, csv_path=csv_path)
        budget = float(req["budget_usd"])

        pmap = {(p["ad_variant_id"], p["scope"]["scope_id"]): p for p in perf["placements"]}
        scope_map = {s["scope_id"]: s for s in perf["scopes"]}

        # 1. Validate & repair allocations_json
        raw_allocs = plan.get("allocations_json")
        if not isinstance(raw_allocs, list):
            issues.append("allocations_json was not a list; reset to []")
            raw_allocs = []

        cleaned_allocs: list[dict[str, Any]] = []
        seen_pairs: set[tuple[str, str]] = set()
        scope_spent: dict[str, float] = {}
        total_spent = 0.0

        # Check if this is a full-budget reservation case (at most one allocation)
        is_reservation_case = (
            req["objective"] == "net_value"
            and req["outcome_value_usd"] is None
            and req["incentive_cost_usd"] is not None
        )

        for item in raw_allocs:
            if not isinstance(item, dict):
                issues.append("Dropped non-dict allocation item")
                continue
            ad_id = item.get("ad_variant_id")
            scope_obj = item.get("scope")
            scope_id = scope_obj.get("scope_id") if isinstance(scope_obj, dict) else item.get("scope_id")
            amt_raw = item.get("allocation_usd")
            if not ad_id or not scope_id or amt_raw is None:
                issues.append(f"Dropped incomplete allocation: {item}")
                continue
            amt = float(amt_raw)
            if amt <= 0:
                continue

            key = (str(ad_id), str(scope_id))
            if key in seen_pairs:
                issues.append(f"Dropped duplicate allocation for {key}")
                continue
            p = pmap.get(key)
            if p is None:
                issues.append(f"Removed unknown placement {key}")
                continue
            if not p["eligible_for_funding"]:
                issues.append(
                    f"Removed ineligible/failing/pending placement {key} "
                    f"(scope_elig={p['scope']['eligible']}, sec_meets={p['secondary']['meets_limit']}, "
                    f"pri={p['primary']['value']})"
                )
                continue

            # Enforce per-(ad, scope) cap, per-scope cap, and remaining total budget
            ad_scope_cap = float(p["effective_max_spend_usd"])
            scope_cap = float(scope_map[scope_id]["max_spend_usd"] or budget)
            room_in_scope = max(0.0, scope_cap - scope_spent.get(scope_id, 0.0))
            room_in_budget = max(0.0, budget - total_spent)
            allowed = min(amt, ad_scope_cap, room_in_scope, room_in_budget)

            if is_reservation_case:
                # Full-budget reservation must be funded at exact reservation_price_usd (or skipped)
                res_proj = p.get("reservation_projection")
                if res_proj:
                    res_price = float(res_proj["reservation_price_usd"])
                    if allowed + 1e-9 < res_price or not res_proj["positive_net_value"]:
                        issues.append(f"Removed reservation {key}: insufficient room or non-positive net value")
                        continue
                    allowed = res_price

            if allowed <= 0:
                issues.append(f"Removed {key} due to 0 remaining cap/budget")
                continue
            if allowed < amt - 1e-6:
                issues.append(f"Capped {key} from {amt} to {allowed}")

            seen_pairs.add(key)
            scope_spent[scope_id] = scope_spent.get(scope_id, 0.0) + allowed
            total_spent += allowed
            cleaned_allocs.append(
                {
                    "ad_variant_id": str(ad_id),
                    "scope": {"scope_id": str(scope_id)},
                    "allocation_usd": _format_num(allowed),
                }
            )
            if is_reservation_case:
                if len(raw_allocs) > 1:
                    issues.append("Reservation case allows at most one booking; kept first valid")
                break

        unallocated = _format_num(max(0.0, budget - total_spent))

        # 2. Rebuild / verify decision_metrics_json strictly from ground truth for eligible=1 scopes
        # Preserve any LLM-added valid placements from eligible=1 scopes, and ensure all eligible=1 placements are covered accurately
        gt_dm: list[dict[str, Any]] = []
        for p in perf["placements"]:
            if p["scope"]["eligible"] != 1:
                continue
            sec = p["secondary"]
            pri = p["primary"]
            entry: dict[str, Any] = {
                "ad_variant_id": p["ad_variant_id"],
                "scope": {"scope_id": p["scope"]["scope_id"]},
                "spend_usd": p["spend_usd"],
                "qualifying_outcomes": p["qualifying_outcomes"],
                "primary": {
                    "name": pri["name"],
                    "value": pri["value"],
                    "unit": pri["unit"],
                    "status": pri["status"],
                },
                "secondary": {
                    "name": sec["name"],
                    "value": sec["value"],
                    "unit": sec["unit"],
                    "status": sec["status"],
                    "operator": sec["operator"],
                    "limit": _format_num(sec["limit"]),
                    "meets_limit": sec["meets_limit"],
                },
            }
            if sec.get("numerator") is not None:
                entry["secondary"]["numerator"] = sec["numerator"]
            if sec.get("denominator") is not None:
                entry["secondary"]["denominator"] = sec["denominator"]
            gt_dm.append(entry)

        # Check if LLM decision_metrics_json had value mismatches for logging
        raw_dm = plan.get("decision_metrics_json")
        if isinstance(raw_dm, list):
            gt_by_key = {(x["ad_variant_id"], x["scope"]["scope_id"]): x for x in gt_dm}
            for x in raw_dm:
                if not isinstance(x, dict):
                    continue
                aid = x.get("ad_variant_id")
                sid = (x.get("scope") or {}).get("scope_id") if isinstance(x.get("scope"), dict) else None
                if (aid, sid) in gt_by_key:
                    g = gt_by_key[(aid, sid)]
                    rp = (x.get("primary") or {}).get("value")
                    gp = g["primary"]["value"]
                    if rp is not None and gp is not None and abs(float(rp) - float(gp)) > 0.05:
                        issues.append(f"Repaired primary metric for {(aid, sid)} from {rp} to {gp}")

        # 3. Validate creative_recommendations_json
        raw_cr = plan.get("creative_recommendations_json")
        if not isinstance(raw_cr, list):
            issues.append("creative_recommendations_json was not a list; reset to []")
            raw_cr = []
        cleaned_cr: list[dict[str, Any]] = []
        for item in raw_cr:
            if not isinstance(item, dict):
                continue
            if not item.get("element") or not item.get("proposed_change"):
                continue
            rec: dict[str, Any] = {
                "ad_variant_id": item.get("ad_variant_id"),
                "element": str(item["element"]),
                "proposed_change": str(item["proposed_change"]),
                "reference": item.get("reference"),
            }
            if item.get("reason"):
                rec["reason"] = str(item["reason"])
            if item.get("source_id"):
                rec["source_id"] = str(item["source_id"])
            cleaned_cr.append(rec)

        # 4. Validate comparisons_json & reconcile test budget fields deterministically
        raw_cmp = plan.get("comparisons_json")
        if not isinstance(raw_cmp, list):
            issues.append("comparisons_json was not a list; reset to []")
            raw_cmp = []
        cleaned_cmp: list[dict[str, Any]] = []
        for item in raw_cmp:
            if not isinstance(item, dict):
                continue
            status = item.get("status")
            if status not in ("analyzed", "proposed"):
                status = "analyzed" if item.get("comparison_id") else "proposed"
            arms = item.get("arms") if isinstance(item.get("arms"), list) else []
            varied = item.get("varied") if isinstance(item.get("varied"), list) else []
            held_fixed = item.get("held_fixed") if isinstance(item.get("held_fixed"), list) else []
            cmp_obj: dict[str, Any] = {
                "status": status,
                "comparison_id": item.get("comparison_id") if status == "analyzed" else None,
                "arms": [str(a) for a in arms],
                "varied": [str(v) for v in varied],
                "held_fixed": [str(h) for h in held_fixed],
            }
            if status == "analyzed":
                cmp_obj["finding"] = str(item.get("finding") or "")
            else:
                cmp_obj["decision_rule"] = str(item.get("decision_rule") or "")
                if item.get("estimated_cost_usd") is not None:
                    est_cost = float(item["estimated_cost_usd"])
                    cmp_obj["estimated_cost_usd"] = _format_num(est_cost)
                    cmp_obj["available_for_test_usd"] = unallocated
                    cmp_obj["fits_budget"] = float(unallocated) + 1e-9 >= est_cost
                if "fits_deadline" in item and item["fits_deadline"] is not None:
                    cmp_obj["fits_deadline"] = bool(item["fits_deadline"])
            cleaned_cmp.append(cmp_obj)

        # 5. Validate evidence_refs_json (keep only real source_ids + case_id)
        raw_refs = plan.get("evidence_refs_json")
        if not isinstance(raw_refs, list):
            issues.append("evidence_refs_json was not a list; reset to []")
            raw_refs = []
        cleaned_refs: list[dict[str, str]] = []
        seen_refs: set[tuple[str, str]] = set()
        valid_ids = self._valid_source_ids | {case_id}
        for item in raw_refs:
            if not isinstance(item, dict):
                continue
            sid = str(item.get("source_id") or "").strip()
            detail = str(item.get("detail") or "").strip()
            if not sid or not detail:
                continue
            if sid not in valid_ids:
                issues.append(f"Removed nonexistent evidence source_id: {sid}")
                continue
            if (sid, detail) in seen_refs:
                continue
            seen_refs.add((sid, detail))
            cleaned_refs.append({"source_id": sid, "detail": detail})

        if not cleaned_refs:
            cleaned_refs.append({"source_id": case_id, "detail": f"Budget ${ _format_num(budget) }, cutoff {req['as_of']}."})

        rationale = str(plan.get("rationale") or "").strip()
        if not rationale:
            rationale = "Allocation reflects eligible placements meeting secondary limits by the reporting cutoff."

        repaired = {
            "case_id": case_id,
            "allocations_json": cleaned_allocs,
            "unallocated_budget_usd": unallocated,
            "decision_metrics_json": gt_dm,
            "creative_recommendations_json": cleaned_cr,
            "comparisons_json": cleaned_cmp,
            "evidence_refs_json": cleaned_refs,
            "rationale": rationale,
        }
        return repaired, issues
