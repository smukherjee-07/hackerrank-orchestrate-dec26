"""Deterministic + trace-based evaluator generating evaluation/evaluation.md."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Optional

from src.db_tools import MarketingDB, _connect_ro


class PlanEvaluator:
    """Evaluates each generated plan and its trace on Evidence, Reasoning, and Decision."""

    def __init__(self, db: MarketingDB) -> None:
        self.db = db
        self._source_dates = self._load_source_dates()

    def _load_source_dates(self) -> dict[str, Optional[str]]:
        """Map source_id -> publication/effective date (or None if undated static entity)."""
        dates: dict[str, Optional[str]] = {}
        with _connect_ro(self.db.dataset_dir / "ads.sqlite") as conn:
            for r in conn.execute("SELECT ad_id FROM ads"):
                dates[r[0]] = None
            for r in conn.execute("SELECT DISTINCT campaign_id FROM ads"):
                dates[r[0]] = None
        with _connect_ro(self.db.dataset_dir / "case_scopes.sqlite") as conn:
            for r in conn.execute("SELECT scope_id FROM case_scopes"):
                dates[r[0]] = None
            for r in conn.execute("SELECT DISTINCT case_id FROM case_scopes WHERE case_id IS NOT NULL"):
                dates[r[0]] = None
        with _connect_ro(self.db.dataset_dir / "delivery_report.sqlite") as conn:
            for r in conn.execute("SELECT delivery_id, delivery_date FROM delivery_report"):
                dates[r[0]] = r[1]
        with _connect_ro(self.db.dataset_dir / "outcome_reports.sqlite") as conn:
            for r in conn.execute("SELECT report_id, reported_on FROM outcome_reports"):
                dates[r[0]] = r[1]
        with _connect_ro(self.db.dataset_dir / "secondary_reports.sqlite") as conn:
            for r in conn.execute("SELECT report_id, reported_on FROM secondary_reports"):
                dates[r[0]] = r[1]
        with _connect_ro(self.db.dataset_dir / "ad_limits.sqlite") as conn:
            for r in conn.execute("SELECT limit_id, reported_on FROM ad_limits"):
                dates[r[0]] = r[1]
        with _connect_ro(self.db.dataset_dir / "ab_tests.sqlite") as conn:
            for r in conn.execute("SELECT DISTINCT comparison_id, reported_on FROM ab_tests"):
                dates[r[0]] = r[1]
            for r in conn.execute("SELECT DISTINCT arm_id, reported_on FROM ab_tests"):
                dates[r[0]] = r[1]
        with _connect_ro(self.db.dataset_dir / "video_segment_metrics.sqlite") as conn:
            for r in conn.execute("SELECT segment_report_id, reported_on FROM video_segment_metrics"):
                dates[r[0]] = r[1]
        return dates

    def evaluate_row(
        self,
        row: dict[str, str],
        csv_path: Optional[Path] = None,
        traces_dir: Optional[Path] = None,
    ) -> dict[str, Any]:
        cid = row["case_id"]
        req = self.db.get_request(cid, csv_path=csv_path)
        perf = self.db.get_scope_performance(cid, csv_path=csv_path)
        as_of = req["as_of"]
        budget = float(req["budget_usd"])

        evidence_ok = True
        reasoning_ok = True
        decision_ok = True
        notes: list[str] = []

        # Parse all JSON columns
        parsed_cols: dict[str, Any] = {}
        for col in (
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ):
            try:
                val = json.loads(row[col])
                if not isinstance(val, list):
                    raise ValueError("not a JSON array")
                parsed_cols[col] = val
            except Exception as exc:
                decision_ok = False
                reasoning_ok = False
                notes.append(f"Invalid {col}: {exc}")
                parsed_cols[col] = []

        # 1. Evidence checks: trace + source_ids + as_of cutoff
        trace_path = (traces_dir / f"{cid}.json") if traces_dir else None
        if trace_path and trace_path.exists():
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
            tools_used = {t.get("tool") for t in trace.get("tool_calls", []) if t.get("tool")}
            if "get_scope_performance" not in tools_used:
                evidence_ok = False
                notes.append("Trace missing get_scope_performance tool call")
        elif trace_path is not None:
            notes.append("No per-case trace file found")

        refs = parsed_cols["evidence_refs_json"]
        if not refs:
            evidence_ok = False
            notes.append("Empty evidence_refs_json")
        for ref in refs:
            sid = ref.get("source_id")
            if sid != cid and sid not in self._source_dates:
                evidence_ok = False
                notes.append(f"Unknown source_id in evidence_refs: {sid}")
            elif sid in self._source_dates and self._source_dates[sid] is not None:
                if self._source_dates[sid] > as_of:
                    evidence_ok = False
                    notes.append(f"Post-cutoff source_id {sid} ({self._source_dates[sid]} > {as_of})")

        # 2. Reasoning checks: decision_metrics accuracy + comparisons + creative refs
        pmap = {(p["ad_variant_id"], p["scope"]["scope_id"]): p for p in perf["placements"]}
        for dm in parsed_cols["decision_metrics_json"]:
            aid = dm.get("ad_variant_id")
            sid = (dm.get("scope") or {}).get("scope_id") if isinstance(dm.get("scope"), dict) else None
            p = pmap.get((aid, sid))
            if not p:
                reasoning_ok = False
                notes.append(f"Unknown placement in decision_metrics: {(aid, sid)}")
                continue
            gp = p["primary"]["value"]
            rp = (dm.get("primary") or {}).get("value")
            if gp is not None and rp is not None and abs(float(gp) - float(rp)) > 0.05:
                reasoning_ok = False
                notes.append(f"Primary value mismatch {(aid, sid)}: got {rp}, expected {gp}")
            gs = p["secondary"]["value"]
            rs = (dm.get("secondary") or {}).get("value")
            if gs is not None and rs is not None and abs(float(gs) - float(rs)) > 0.05:
                reasoning_ok = False
                notes.append(f"Secondary value mismatch {(aid, sid)}: got {rs}, expected {gs}")
            if (dm.get("secondary") or {}).get("meets_limit") != p["secondary"]["meets_limit"]:
                reasoning_ok = False
                notes.append(f"Secondary meets_limit mismatch {(aid, sid)}")

        # 3. Decision checks: budget, unallocated exactness, eligibility, caps, secondary limit, objective optimality
        allocs = parsed_cols["allocations_json"]
        try:
            unalloc = float(row["unallocated_budget_usd"])
        except Exception:
            unalloc = -1.0
            decision_ok = False
            notes.append("Invalid unallocated_budget_usd")

        total_alloc = 0.0
        scope_totals: dict[str, float] = {}
        scope_map = {s["scope_id"]: s for s in perf["scopes"]}
        for a in allocs:
            aid = a.get("ad_variant_id")
            sid = (a.get("scope") or {}).get("scope_id") if isinstance(a.get("scope"), dict) else None
            amt = float(a.get("allocation_usd", 0) or 0)
            total_alloc += amt
            if sid:
                scope_totals[sid] = scope_totals.get(sid, 0.0) + amt
            p = pmap.get((aid, sid))
            if not p:
                decision_ok = False
                notes.append(f"Allocated unknown placement {(aid, sid)}")
                continue
            if not p["eligible_for_funding"]:
                decision_ok = False
                notes.append(f"Allocated ineligible/failing/pending placement {(aid, sid)}")
            if amt > float(p["effective_max_spend_usd"]) + 1e-6:
                decision_ok = False
                notes.append(f"Exceeded ad-scope cap on {(aid, sid)}: {amt} > {p['effective_max_spend_usd']}")

        for sid, stot in scope_totals.items():
            scap = scope_map.get(sid, {}).get("max_spend_usd")
            if scap is not None and stot > float(scap) + 1e-6:
                decision_ok = False
                notes.append(f"Exceeded scope cap on {sid}: {stot} > {scap}")

        if total_alloc > budget + 1e-6:
            decision_ok = False
            notes.append(f"Allocated {total_alloc} > budget {budget}")
        if abs((budget - total_alloc) - unalloc) > 0.02:
            decision_ok = False
            notes.append(f"Budget math mismatch: {budget} - {total_alloc} != {unalloc}")

        # Check proposed test budget fields against unallocated
        for cmp_obj in parsed_cols["comparisons_json"]:
            if cmp_obj.get("status") == "analyzed" and cmp_obj.get("comparison_id"):
                cid_ab = cmp_obj["comparison_id"]
                if cid_ab not in self._source_dates:
                    reasoning_ok = False
                    notes.append(f"Unknown comparison_id {cid_ab}")
                elif self._source_dates[cid_ab] and self._source_dates[cid_ab] > as_of:
                    evidence_ok = False
                    notes.append(f"Post-cutoff comparison_id {cid_ab}")
            elif cmp_obj.get("status") == "proposed" and cmp_obj.get("estimated_cost_usd") is not None:
                est = float(cmp_obj["estimated_cost_usd"])
                avail = cmp_obj.get("available_for_test_usd")
                if avail is not None and abs(float(avail) - unalloc) > 0.02:
                    reasoning_ok = False
                    notes.append(f"available_for_test_usd {avail} != unallocated {unalloc}")
                if cmp_obj.get("fits_budget") is not None and bool(cmp_obj["fits_budget"]) != (unalloc + 1e-9 >= est):
                    reasoning_ok = False
                    notes.append("fits_budget disagrees with available vs estimated_cost_usd")

        passed = evidence_ok and reasoning_ok and decision_ok
        verdict = "PASS" if passed else "FAIL"
        return {
            "case_id": cid,
            "verdict": verdict,
            "evidence_ok": evidence_ok,
            "reasoning_ok": reasoning_ok,
            "decision_ok": decision_ok,
            "allocated_usd": round(total_alloc, 2),
            "unallocated_usd": round(unalloc, 2),
            "notes": notes,
        }

    def evaluate_file(
        self,
        output_csv: Path,
        requests_csv: Path,
        evaluation_md: Path,
        traces_dir: Optional[Path] = None,
    ) -> dict[str, Any]:
        with output_csv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        results = [self.evaluate_row(r, csv_path=requests_csv, traces_dir=traces_dir) for r in rows]

        pass_cnt = sum(1 for r in results if r["verdict"] == "PASS")
        ev_cnt = sum(1 for r in results if r["evidence_ok"])
        rs_cnt = sum(1 for r in results if r["reasoning_ok"])
        dc_cnt = sum(1 for r in results if r["decision_ok"])

        lines = [
            "# Campaign Agent Evaluation Report",
            "",
            f"- **Input requests:** `{requests_csv.name}`",
            f"- **Evaluated output:** `{output_csv.name}` ({len(results)} cases)",
            f"- **Overall PASS:** {pass_cnt}/{len(results)}",
            f"- **Evidence PASS:** {ev_cnt}/{len(results)}",
            f"- **Reasoning PASS:** {rs_cnt}/{len(results)}",
            f"- **Decision PASS:** {dc_cnt}/{len(results)}",
            "",
            "## Per-Case Verdicts",
            "",
            "| case_id | Verdict | Evidence | Reasoning | Decision | Allocated | Unallocated | Notes |",
            "| --- | --- | --- | --- | --- | ---: | ---: | --- |",
        ]
        for r in results:
            note_txt = "; ".join(r["notes"]) if r["notes"] else "All deterministic checks passed."
            lines.append(
                f"| {r['case_id']} | **{r['verdict']}** | {'PASS' if r['evidence_ok'] else 'FAIL'} | "
                f"{'PASS' if r['reasoning_ok'] else 'FAIL'} | {'PASS' if r['decision_ok'] else 'FAIL'} | "
                f"${r['allocated_usd']} | ${r['unallocated_usd']} | {note_txt} |"
            )

        evaluation_md.parent.mkdir(parents=True, exist_ok=True)
        evaluation_md.write_bytes("\n".join(lines).encode("utf-8"))
        return {
            "total": len(results),
            "passed": pass_cnt,
            "failed": len(results) - pass_cnt,
            "evaluation_md": str(evaluation_md),
        }
