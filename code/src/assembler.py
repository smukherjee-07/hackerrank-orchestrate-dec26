"""Deterministic assembly of decision_metrics_json, evidence_refs_json, analyzed comparisons, and test feasibility."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from src.db_tools import MarketingDB


def _fmt_num(val: float) -> int | float:
    r = round(float(val), 2)
    return int(round(r)) if abs(r - round(r)) < 1e-9 else r


def build_decision_metrics(perf: dict[str, Any]) -> list[dict[str, Any]]:
    """Build exact decision_metrics_json for all eligible=1 placements."""
    out: list[dict[str, Any]] = []
    for p in perf["placements"]:
        if p["scope"]["eligible"] != 1:
            continue
        pri = p["primary"]
        sec = p["secondary"]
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
                "limit": _fmt_num(sec["limit"]),
                "meets_limit": sec["meets_limit"],
            },
        }
        if sec.get("numerator") is not None:
            entry["secondary"]["numerator"] = sec["numerator"]
        if sec.get("denominator") is not None:
            entry["secondary"]["denominator"] = sec["denominator"]
        out.append(entry)
    return out


def build_analyzed_comparisons(ab_data: dict[str, Any], req: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministically build status='analyzed' comparison objects from ab_tests.sqlite."""
    items: list[dict[str, Any]] = []
    obj = req["objective"]
    op = req["secondary_operator"]
    lim = _fmt_num(req["secondary_limit_pct"])

    for comp in ab_data.get("comparisons", []):
        arms = comp.get("arms", [])
        arm_ids = [a["arm_id"] for a in arms]
        # Extract concise varied / held_fixed phrases from recorded metadata
        varied_raw = arms[0].get("changed_element", "") if arms else ""
        held_raw = arms[0].get("held_fixed", "") if arms else ""

        varied = [varied_raw] if varied_raw else ["creative variant"]
        # Try extracting the specific 'Arm B contains the change. ...' sentence cleanly
        m_var = re.search(r"Arm B contains the change\.\s*(.+)$", varied_raw)
        if m_var:
            varied = [m_var.group(1).strip().rstrip(".")]

        held_fixed = [held_raw] if held_raw else ["audience", "placement", "spend"]
        m_held = re.search(r"Both arms shared\s+([^.]+)\.", held_raw)
        if m_held:
            parts = [x.strip() for x in re.split(r",\s*(?:and\s+)?|\s+and\s+", m_held.group(1)) if x.strip()]
            if parts:
                held_fixed = parts

        arm_summaries: list[str] = []
        for a in arms:
            ad_lbl = ",".join(a.get("ad_ids", []))
            dels_lbl = ",".join(a.get("delivery_ids", []))
            pri_txt = (
                f"${a['primary_value']}/outcome"
                if obj == "cost_per_outcome" and a["primary_value"] is not None
                else (
                    f"{int(a['primary_value'])} outcomes"
                    if obj == "max_confirmed_outcomes" and a["primary_value"] is not None
                    else (f"${a['primary_value']} net" if a["primary_value"] is not None else "pending")
                )
            )
            if a["secondary_status"] == "confirmed":
                pass_txt = "passed" if a["meets_secondary_limit"] else "failed"
                sec_txt = (
                    f"{a['secondary_value_pct']}% "
                    f"({a['secondary_numerator']}/{a['secondary_denominator']}, {pass_txt} {op} {lim}%)"
                )
            else:
                sec_txt = "secondary pending"
            arm_summaries.append(
                f"{a['arm_id']} ({ad_lbl}, {dels_lbl}): ${a['spend_usd']} spent, "
                f"{a['qualifying_outcomes']} outcomes ({pri_txt}), {sec_txt}"
            )

        items.append(
            {
                "status": "analyzed",
                "comparison_id": comp["comparison_id"],
                "arms": arm_ids,
                "varied": varied,
                "held_fixed": held_fixed,
                "finding": "; ".join(arm_summaries) + ".",
            }
        )
    return items


def build_base_evidence_refs(
    req: dict[str, Any],
    perf: dict[str, Any],
    ab_data: dict[str, Any],
    vids_data: dict[str, Any],
    extra_refs: Optional[list[dict[str, Any]]] = None,
    valid_source_ids: Optional[set[str]] = None,
) -> list[dict[str, str]]:
    """Deterministically assemble verified evidence_refs_json from retrieved records."""
    cid = req["case_id"]
    refs: list[dict[str, str]] = []
    seen: set[str] = set()

    def _add(sid: Optional[str], detail: str) -> None:
        if not sid or sid in seen:
            return
        if valid_source_ids is not None and sid != cid and sid not in valid_source_ids:
            return
        seen.add(sid)
        refs.append({"source_id": sid, "detail": detail})

    _add(
        cid,
        f"Objective {req['objective']} on {req['success_event']}, budget ${_fmt_num(req['budget_usd'])}, "
        f"cutoff {req['as_of']}, limit {req['secondary_metric']} {req['secondary_operator']} {_fmt_num(req['secondary_limit_pct'])}%.",
    )

    for s in perf["scopes"]:
        elig_txt = "Eligible" if s["eligible"] == 1 else "Ineligible"
        cap_txt = f", cap ${_fmt_num(s['max_spend_usd'])}" if s["max_spend_usd"] is not None else ""
        _add(s["scope_id"], f"{elig_txt} scope in {s.get('region') or s['country']} ({s['channel']}, {s['audience']}){cap_txt}.")

    for comp in ab_data.get("comparisons", []):
        _add(comp["comparison_id"], f"Completed A/B comparison reported {comp['reported_on']}.")

    for p in perf["placements"]:
        lim = p.get("ad_limit")
        if lim:
            _add(lim["limit_id"], lim["reason"][:160])
        if p["scope"]["eligible"] != 1:
            continue
        aid = p["ad_variant_id"]
        sid = p["scope"]["scope_id"]
        rids = p["report_ids"]
        for did in rids["delivery_ids"]:
            _add(did, f"{aid} in {sid}: ${p['spend_usd']} spent, {p['impressions']} imps, {p['clicks']} clicks.")
        for oid in rids["outcome_report_ids"]:
            _add(oid, f"{aid} in {sid} qualifying outcomes: {p['qualifying_outcomes']} ({p['primary']['status']}).")
        for sec_id in rids["secondary_report_ids"]:
            sec = p["secondary"]
            if sec["status"] == "confirmed":
                _add(sec_id, f"{aid} in {sid} {sec['name']}: {sec['numerator']}/{sec['denominator']} ({sec['value']}%).")
            else:
                _add(sec_id, f"{aid} in {sid} {sec['name']}: {sec['status']} (settles {sec.get('settles_on')}).")

    for seg in vids_data.get("segments", []):
        if seg.get("cta_clicks") and seg["cta_clicks"] > 0:
            _add(
                seg["segment_report_id"],
                f"Video segment {seg['timestamp_range']} on {seg['delivery_id']}: {seg['playbacks_at_start']}->{seg['playbacks_at_end']} playbacks, {seg['cta_clicks']} CTA clicks.",
            )

    for er in extra_refs or []:
        if isinstance(er, dict) and er.get("source_id") and er.get("detail"):
            _add(str(er["source_id"]).strip(), str(er["detail"]).strip())

    return refs


def finalize_proposed_comparisons(
    db: MarketingDB,
    req: dict[str, Any],
    unallocated_usd: int | float,
    proposed_tests: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge LLM-designed proposed tests with deterministic budget & deadline feasibility calculations."""
    out: list[dict[str, Any]] = []
    for pt in proposed_tests:
        if not isinstance(pt, dict):
            continue
        arms = [str(x) for x in (pt.get("arms") or []) if x]
        varied = [str(x) for x in (pt.get("varied") or []) if x]
        held_fixed = [str(x) for x in (pt.get("held_fixed") or []) if x]
        rule = str(pt.get("decision_rule") or "").strip()
        if not arms or not rule:
            continue

        obj: dict[str, Any] = {
            "status": "proposed",
            "comparison_id": None,
            "arms": arms,
            "varied": varied or ["proposed creative/targeting change"],
            "held_fixed": held_fixed or ["audience", "placement", "offer"],
            "decision_rule": rule,
        }

        arm_cost = pt.get("test_arm_cost_usd")
        one_time_fee = float(pt.get("one_time_fee_usd") or 0.0)
        num_arms = int(pt.get("num_arms") or max(len(arms), 2))
        del_days = pt.get("test_delivery_days")
        rep_days = pt.get("test_reporting_days")
        res_deadline = pt.get("test_result_deadline")

        if arm_cost is not None or (del_days is not None and rep_days is not None and res_deadline):
            calc = db.compute_budget_and_test_feasibility(
                budget_usd=float(req["budget_usd"]),
                allocations=[{"allocation_usd": float(req["budget_usd"]) - float(unallocated_usd)}],
                test_arm_cost_usd=float(arm_cost) if arm_cost is not None else None,
                num_arms=num_arms,
                one_time_fee_usd=one_time_fee,
                as_of=req["as_of"],
                test_delivery_days=int(del_days) if del_days is not None else None,
                test_reporting_days=int(rep_days) if rep_days is not None else None,
                test_result_deadline=str(res_deadline) if res_deadline else None,
            )
            if "estimated_test_cost_usd" in calc:
                obj["estimated_cost_usd"] = calc["estimated_test_cost_usd"]
                obj["available_for_test_usd"] = calc["available_for_test_usd"]
                obj["fits_budget"] = calc["fits_budget"]
            if "fits_deadline" in calc:
                obj["fits_deadline"] = calc["fits_deadline"]

        out.append(obj)
    return out
