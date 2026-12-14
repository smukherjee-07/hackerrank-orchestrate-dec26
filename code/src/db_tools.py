"""Read-only SQLite and campaign brief tools with strict as_of cutoffs and deterministic math."""

from __future__ import annotations

import csv
import math
import re
import sqlite3
from pathlib import Path
from typing import Any, Optional


REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite database in read-only mode."""
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _ms_to_timestamp(ms: int) -> str:
    """Format milliseconds from video start as MM:SS (or MM:SS.s if sub-second)."""
    total_sec = ms / 1000.0
    mins = int(total_sec // 60)
    secs = total_sec - mins * 60
    if abs(secs - round(secs)) < 1e-6:
        return f"{mins:02d}:{int(round(secs)):02d}"
    return f"{mins:02d}:{secs:05.2f}"


def _parse_signed_contribution(reason: str) -> Optional[float]:
    """Extract signed per-order contribution USD from ad_limits.reason if present."""
    m = re.search(r"contribution\s+(?:is\s+)?\$([0-9]+(?:\.[0-9]+)?)", reason, re.IGNORECASE)
    if m:
        return float(m.group(1))
    return None


def _is_unapproved_or_future_limit(reason: str) -> bool:
    """Check whether an ad_limits reason marks a non-current / next-cycle / unapproved revision."""
    low = reason.lower()
    if low.startswith("next-cycle") or low.startswith("next cycle") or low.startswith("next release") or low.startswith("next booking"):
        return True
    if "not approved for the current booking" in low:
        return True
    return False


def _eval_secondary_operator(num: int, den: int, operator: str, limit_pct: float) -> bool:
    """Exact comparison of percentage (100 * num / den) against limit_pct without float drift."""
    lhs = num * 100.0
    rhs = limit_pct * den
    if operator == "<=":
        return lhs <= rhs + 1e-9
    if operator == ">=":
        return lhs >= rhs - 1e-9
    if operator == "<":
        return lhs < rhs - 1e-9
    if operator == ">":
        return lhs > rhs + 1e-9
    raise ValueError(f"Unsupported secondary_operator: {operator}")


class MarketingDB:
    """Deterministic read-only access layer over all dataset SQLite files, CSVs, and briefs."""

    def __init__(self, dataset_dir: Path = DATASET_DIR) -> None:
        self.dataset_dir = dataset_dir
        self._brief_by_campaign: dict[str, tuple[str, str]] = {}
        self._requests_cache: dict[str, dict[str, Any]] = {}
        self._load_briefs()

    def _load_briefs(self) -> None:
        briefs_dir = self.dataset_dir / "campaign_briefs"
        for md_path in sorted(briefs_dir.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            m = re.search(r"\*\*Campaign ID\*\*\s*`([^`]+)`", text)
            if m:
                cid = m.group(1).strip()
                self._brief_by_campaign[cid] = (md_path.name, text)

    def load_requests(self, csv_path: Optional[Path] = None) -> list[dict[str, Any]]:
        path = csv_path or (self.dataset_dir / "marketing_requests.csv")
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                parsed = {
                    "case_id": row["case_id"],
                    "campaign_id": row["campaign_id"],
                    "question": row["question"],
                    "as_of": row["as_of"],
                    "decision_deadline": row["decision_deadline"],
                    "budget_usd": float(row["budget_usd"]),
                    "objective": row["objective"],
                    "success_event": row["success_event"],
                    "outcome_value_usd": float(row["outcome_value_usd"]) if row["outcome_value_usd"] else None,
                    "incentive_cost_usd": float(row["incentive_cost_usd"]) if row["incentive_cost_usd"] else None,
                    "secondary_metric": row["secondary_metric"],
                    "secondary_operator": row["secondary_operator"],
                    "secondary_limit_pct": float(row["secondary_limit_pct"]),
                }
                rows.append(parsed)
                self._requests_cache[parsed["case_id"]] = parsed
        return rows

    def get_request(self, case_id: str, csv_path: Optional[Path] = None) -> dict[str, Any]:
        if csv_path is not None:
            self.load_requests(csv_path)
        elif case_id not in self._requests_cache:
            for candidate in ("marketing_requests.csv", "sample_marketing_requests.csv"):
                p = self.dataset_dir / candidate
                if p.exists():
                    self.load_requests(p)
                if case_id in self._requests_cache:
                    break
        if case_id not in self._requests_cache:
            raise KeyError(f"Unknown case_id: {case_id}")
        return dict(self._requests_cache[case_id])

    def get_request_and_brief(self, case_id: str, csv_path: Optional[Path] = None) -> dict[str, Any]:
        req = self.get_request(case_id, csv_path=csv_path)
        fname, brief_text = self._brief_by_campaign.get(req["campaign_id"], ("", ""))
        return {
            "request": req,
            "brief_file": fname,
            "campaign_brief": brief_text,
        }

    def get_case_scopes_and_limits(self, case_id: str, as_of: str) -> dict[str, Any]:
        """Return scopes for case_id and active ad_limits with effective_on <= as_of and reported_on <= as_of."""
        with _connect_ro(self.dataset_dir / "case_scopes.sqlite") as conn:
            scope_rows = conn.execute(
                """
                SELECT scope_id, case_id, country, region, audience, platform, channel,
                       device, os, language, age_band, eligible, max_spend_usd
                FROM case_scopes
                WHERE case_id = ?
                ORDER BY scope_id
                """,
                (case_id,),
            ).fetchall()
        scopes = [dict(r) for r in scope_rows]
        scope_ids = [s["scope_id"] for s in scopes]

        active_limits: list[dict[str, Any]] = []
        if scope_ids:
            ph = ",".join("?" for _ in scope_ids)
            with _connect_ro(self.dataset_dir / "ad_limits.sqlite") as conn:
                lim_rows = conn.execute(
                    f"""
                    SELECT limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity,
                           effective_on, reported_on, reason
                    FROM ad_limits
                    WHERE scope_id IN ({ph})
                      AND effective_on <= ?
                      AND reported_on <= ?
                    ORDER BY effective_on DESC, reported_on DESC, limit_id DESC
                    """,
                    (*scope_ids, as_of, as_of),
                ).fetchall()

            seen_pairs: set[tuple[str, str]] = set()
            for r in lim_rows:
                d = dict(r)
                if _is_unapproved_or_future_limit(d["reason"]):
                    continue
                pair = (d["scope_id"], d["ad_id"])
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                d["signed_contribution_usd"] = _parse_signed_contribution(d["reason"])
                active_limits.append(d)

        return {
            "case_id": case_id,
            "as_of": as_of,
            "scopes": scopes,
            "active_ad_limits": active_limits,
        }

    def _latest_outcome_snapshot(
        self, conn: sqlite3.Connection, delivery_id: str, as_of: str
    ) -> dict[str, dict[str, Any]]:
        rows = conn.execute(
            """
            SELECT report_id, delivery_id, event, stage, count, reported_on, settles_on, measurement_definition
            FROM outcome_reports
            WHERE delivery_id = ? AND reported_on <= ?
            ORDER BY reported_on DESC, report_id DESC
            """,
            (delivery_id, as_of),
        ).fetchall()
        latest: dict[str, dict[str, Any]] = {}
        for r in rows:
            ev = r["event"]
            if ev not in latest:
                latest[ev] = dict(r)
        return latest

    def _latest_secondary_snapshot(
        self, conn: sqlite3.Connection, delivery_id: str, metric: str, as_of: str
    ) -> Optional[dict[str, Any]]:
        row = conn.execute(
            """
            SELECT report_id, delivery_id, metric, numerator, denominator, window_days, reported_on, settles_on
            FROM secondary_reports
            WHERE delivery_id = ? AND metric = ? AND reported_on <= ?
            ORDER BY reported_on DESC, report_id DESC
            LIMIT 1
            """,
            (delivery_id, metric, as_of),
        ).fetchone()
        return dict(row) if row is not None else None

    def get_scope_performance(
        self,
        case_id: str,
        as_of: Optional[str] = None,
        csv_path: Optional[Path] = None,
    ) -> dict[str, Any]:
        """Compute pooled funnel, primary, secondary metrics, caps, and eligibility per (ad_id, scope_id)."""
        req = self.get_request(case_id, csv_path=csv_path)
        cutoff = as_of or req["as_of"]
        scopes_info = self.get_case_scopes_and_limits(case_id, cutoff)
        scopes = scopes_info["scopes"]
        scope_map = {s["scope_id"]: s for s in scopes}
        limit_map = {(l["scope_id"], l["ad_id"]): l for l in scopes_info["active_ad_limits"]}
        scope_ids = list(scope_map.keys())

        if not scope_ids:
            return {"case_id": case_id, "as_of": cutoff, "placements": [], "scopes": []}

        ph = ",".join("?" for _ in scope_ids)
        with _connect_ro(self.dataset_dir / "delivery_report.sqlite") as conn:
            del_rows = [
                dict(r)
                for r in conn.execute(
                    f"""
                    SELECT delivery_id, scope_id, delivery_date, impressions, clicks,
                           interactions, video_starts, spend_usd, ad_id
                    FROM delivery_report
                    WHERE scope_id IN ({ph}) AND delivery_date <= ?
                    ORDER BY scope_id, ad_id, delivery_date, delivery_id
                    """,
                    (*scope_ids, cutoff),
                ).fetchall()
            ]

        # Group deliveries by (ad_id, scope_id)
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for d in del_rows:
            grouped.setdefault((d["ad_id"], d["scope_id"]), []).append(d)

        # Also include any (scope_id, ad_id) that has an active limit even if zero deliveries (rare, safe)
        with _connect_ro(self.dataset_dir / "outcome_reports.sqlite") as oc_conn, _connect_ro(
            self.dataset_dir / "secondary_reports.sqlite"
        ) as sr_conn, _connect_ro(self.dataset_dir / "ads.sqlite") as ad_conn:
            ad_meta = {
                r["ad_id"]: dict(r)
                for r in ad_conn.execute(
                    "SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand FROM ads WHERE campaign_id = ?",
                    (req["campaign_id"],),
                ).fetchall()
            }

            placements: list[dict[str, Any]] = []
            for (ad_id, scope_id), dels in sorted(grouped.items(), key=lambda kv: (kv[0][1], kv[0][0])):
                sc = scope_map[scope_id]
                lim = limit_map.get((scope_id, ad_id))

                impressions = sum(d["impressions"] for d in dels)
                clicks = sum(d["clicks"] for d in dels)
                interactions = sum((d["interactions"] or 0) for d in dels) if any(d["interactions"] is not None for d in dels) else None
                video_starts = sum((d["video_starts"] or 0) for d in dels) if any(d["video_starts"] is not None for d in dels) else None
                spend_usd = round(sum(d["spend_usd"] for d in dels), 2)
                ctr_pct = round(100.0 * clicks / impressions, 2) if impressions > 0 else None

                # Funnel + outcome snapshots
                funnel_counts: dict[str, Optional[int]] = {}
                outcome_total = 0
                outcome_pending = False
                outcome_missing = False
                outcome_settles_on: list[str] = []
                outcome_report_ids: list[str] = []
                funnel_report_ids: list[str] = []

                for d in dels:
                    snaps = self._latest_outcome_snapshot(oc_conn, d["delivery_id"], cutoff)
                    for ev_name, snap in snaps.items():
                        if snap["stage"] == "funnel":
                            funnel_report_ids.append(snap["report_id"])
                            if snap["count"] is None:
                                funnel_counts[ev_name] = None
                            elif ev_name not in funnel_counts:
                                funnel_counts[ev_name] = snap["count"]
                            elif funnel_counts[ev_name] is not None:
                                funnel_counts[ev_name] += snap["count"]
                    target_ev = req["success_event"]
                    if target_ev not in snaps:
                        outcome_missing = True
                    else:
                        tsnap = snaps[target_ev]
                        outcome_report_ids.append(tsnap["report_id"])
                        if tsnap["count"] is None:
                            outcome_pending = True
                            if tsnap["settles_on"]:
                                outcome_settles_on.append(tsnap["settles_on"])
                        else:
                            outcome_total += tsnap["count"]

                # Secondary metric pooling
                sec_metric_name = req["secondary_metric"]
                sec_num = 0
                sec_den = 0
                sec_pending = False
                sec_missing = False
                sec_settles_on: list[str] = []
                sec_window_days: list[int] = []
                sec_report_ids: list[str] = []

                for d in dels:
                    ssnap = self._latest_secondary_snapshot(sr_conn, d["delivery_id"], sec_metric_name, cutoff)
                    if ssnap is None:
                        sec_missing = True
                    else:
                        sec_report_ids.append(ssnap["report_id"])
                        sec_window_days.append(ssnap["window_days"])
                        if ssnap["numerator"] is None:
                            sec_pending = True
                            if ssnap["settles_on"]:
                                sec_settles_on.append(ssnap["settles_on"])
                        else:
                            sec_num += ssnap["numerator"]
                            sec_den += ssnap["denominator"]

                # Primary metric calculation
                obj = req["objective"]
                ov = req["outcome_value_usd"]
                ic = req["incentive_cost_usd"] or 0.0
                primary_unit = "count" if obj == "max_confirmed_outcomes" else "USD"
                primary_status: str
                primary_value: Optional[float] = None
                qualifying_outcomes: Optional[int] = None

                if outcome_pending:
                    primary_status = "pending"
                elif outcome_missing:
                    primary_status = "unavailable"
                else:
                    qualifying_outcomes = outcome_total
                    if obj == "cost_per_outcome":
                        if outcome_total > 0:
                            primary_value = round(spend_usd / outcome_total, 2)
                            primary_status = "confirmed"
                        else:
                            primary_status = "unavailable"
                    elif obj == "max_confirmed_outcomes":
                        primary_value = float(outcome_total)
                        primary_status = "confirmed"
                    elif obj == "net_value":
                        if ov is not None:
                            primary_value = round(outcome_total * (ov - ic) - spend_usd, 2)
                            primary_status = "confirmed"
                        else:
                            # Reservation net_value cases where outcome_value_usd is blank and signed contribution is in ad_limits.reason
                            primary_status = "confirmed"
                            primary_value = None
                    else:
                        primary_status = "unavailable"

                net_value_per_spend = (
                    round(primary_value / spend_usd, 2)
                    if (obj == "net_value" and primary_value is not None and spend_usd > 0)
                    else None
                )
                outcomes_per_spend = (
                    round(qualifying_outcomes / spend_usd, 4)
                    if (qualifying_outcomes is not None and spend_usd > 0)
                    else None
                )

                # Reservation projection (for incentive_cost_usd cases with signed contribution in ad_limits)
                reservation_projection: Optional[dict[str, Any]] = None
                if (
                    obj == "net_value"
                    and ov is None
                    and lim is not None
                    and lim.get("signed_contribution_usd") is not None
                    and qualifying_outcomes is not None
                    and spend_usd > 0
                ):
                    res_price = lim["max_spend_usd"] if lim["max_spend_usd"] is not None else req["budget_usd"]
                    signed_c = lim["signed_contribution_usd"]
                    proj_outcomes = math.floor(res_price * qualifying_outcomes / spend_usd)
                    net_per_order = round(signed_c - ic, 4)
                    proj_net_value = round(proj_outcomes * (signed_c - ic) - res_price, 2)
                    reservation_projection = {
                        "reservation_price_usd": res_price,
                        "historical_outcomes": qualifying_outcomes,
                        "historical_spend_usd": spend_usd,
                        "projected_outcomes_floor": proj_outcomes,
                        "signed_contribution_per_order_usd": signed_c,
                        "incentive_cost_per_order_usd": ic,
                        "net_contribution_per_order_usd": net_per_order,
                        "projected_net_value_usd": proj_net_value,
                        "positive_net_value": proj_net_value > 0,
                        "limit_id": lim["limit_id"],
                    }
                    # Also populate primary_value as projected net value if ov is None
                    primary_value = proj_net_value
                    primary_status = "projected"

                # Secondary metric evaluation
                if sec_pending:
                    sec_block = {
                        "name": sec_metric_name,
                        "value": None,
                        "unit": "percent",
                        "status": "pending",
                        "operator": req["secondary_operator"],
                        "limit": req["secondary_limit_pct"],
                        "meets_limit": None,
                        "numerator": None,
                        "denominator": sec_den if sec_den > 0 else None,
                        "window_days": sec_window_days[0] if sec_window_days else None,
                        "settles_on": max(sec_settles_on) if sec_settles_on else None,
                    }
                elif sec_missing or sec_den == 0:
                    sec_block = {
                        "name": sec_metric_name,
                        "value": None,
                        "unit": "percent",
                        "status": "unavailable",
                        "operator": req["secondary_operator"],
                        "limit": req["secondary_limit_pct"],
                        "meets_limit": None,
                        "numerator": None,
                        "denominator": sec_den if sec_den > 0 else 0,
                        "window_days": sec_window_days[0] if sec_window_days else None,
                        "settles_on": None,
                    }
                else:
                    sec_val = round(100.0 * sec_num / sec_den, 2)
                    meets = _eval_secondary_operator(
                        sec_num, sec_den, req["secondary_operator"], req["secondary_limit_pct"]
                    )
                    sec_block = {
                        "name": sec_metric_name,
                        "value": sec_val,
                        "unit": "percent",
                        "status": "confirmed",
                        "operator": req["secondary_operator"],
                        "limit": req["secondary_limit_pct"],
                        "meets_limit": meets,
                        "numerator": sec_num,
                        "denominator": sec_den,
                        "window_days": sec_window_days[0] if sec_window_days else None,
                        "settles_on": None,
                    }

                # Effective spend cap combining scope cap and ad limit
                scope_cap = sc["max_spend_usd"]
                ad_cap = lim["max_spend_usd"] if lim is not None else None
                rem_cap = lim["remaining_capacity"] if lim is not None else None
                caps = [c for c in (scope_cap, ad_cap) if c is not None]
                effective_cap = min(caps) if caps else req["budget_usd"]
                if rem_cap is not None and rem_cap == 0:
                    effective_cap = 0.0

                eligible_for_funding = (
                    sc["eligible"] == 1
                    and effective_cap > 0
                    and primary_status in ("confirmed", "projected")
                    and primary_value is not None
                    and sec_block["status"] == "confirmed"
                    and sec_block["meets_limit"] is True
                )
                if obj == "net_value" and primary_value is not None and primary_value <= 0:
                    eligible_for_funding = False

                placements.append(
                    {
                        "ad_variant_id": ad_id,
                        "scope": {
                            "scope_id": scope_id,
                            "country": sc["country"],
                            "region": sc["region"],
                            "audience": sc["audience"],
                            "platform": sc["platform"],
                            "channel": sc["channel"],
                            "device": sc["device"],
                            "os": sc["os"],
                            "language": sc["language"],
                            "age_band": sc["age_band"],
                            "eligible": sc["eligible"],
                            "scope_max_spend_usd": scope_cap,
                        },
                        "ad_info": ad_meta.get(ad_id, {"ad_id": ad_id}),
                        "delivery_ids": [d["delivery_id"] for d in dels],
                        "delivery_dates": [d["delivery_date"] for d in dels],
                        "impressions": impressions,
                        "clicks": clicks,
                        "ctr_pct": ctr_pct,
                        "interactions": interactions,
                        "video_starts": video_starts,
                        "spend_usd": spend_usd,
                        "funnel_counts": funnel_counts,
                        "qualifying_outcomes": qualifying_outcomes,
                        "primary": {
                            "name": obj,
                            "value": primary_value,
                            "unit": primary_unit,
                            "status": primary_status,
                            "settles_on": max(outcome_settles_on) if outcome_settles_on else None,
                            "settles_after_deadline": (
                                max(outcome_settles_on) > req["decision_deadline"]
                                if outcome_settles_on
                                else None
                            ),
                            "net_value_per_spend_usd": net_value_per_spend,
                            "outcomes_per_spend": outcomes_per_spend,
                        },
                        "secondary": {
                            **sec_block,
                            "settles_after_deadline": (
                                sec_block["settles_on"] > req["decision_deadline"]
                                if sec_block.get("settles_on")
                                else None
                            ),
                        },
                        "ad_limit": lim,
                        "effective_max_spend_usd": effective_cap,
                        "eligible_for_funding": eligible_for_funding,
                        "reservation_projection": reservation_projection,
                        "report_ids": {
                            "delivery_ids": [d["delivery_id"] for d in dels],
                            "funnel_report_ids": sorted(set(funnel_report_ids)),
                            "outcome_report_ids": sorted(set(outcome_report_ids)),
                            "secondary_report_ids": sorted(set(sec_report_ids)),
                            "limit_id": lim["limit_id"] if lim else None,
                        },
                    }
                )

        return {
            "case_id": case_id,
            "as_of": cutoff,
            "decision_deadline": req["decision_deadline"],
            "budget_usd": req["budget_usd"],
            "objective": req["objective"],
            "success_event": req["success_event"],
            "scopes": scopes,
            "placements": placements,
        }

    def get_ab_tests(
        self,
        campaign_id: str,
        as_of: str,
        success_event: str,
        secondary_metric: str,
        secondary_operator: str,
        secondary_limit_pct: float,
        objective: str,
        outcome_value_usd: Optional[float] = None,
        incentive_cost_usd: Optional[float] = None,
        case_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Return completed A/B comparisons reported by as_of for campaign_id, with pooled arm metrics."""
        ic = incentive_cost_usd or 0.0
        with _connect_ro(self.dataset_dir / "ads.sqlite") as ad_conn:
            camp_ads = {
                r["ad_id"]: dict(r)
                for r in ad_conn.execute("SELECT * FROM ads WHERE campaign_id = ?", (campaign_id,)).fetchall()
            }

        with _connect_ro(self.dataset_dir / "ab_tests.sqlite") as ab_conn:
            ab_rows = [
                dict(r)
                for r in ab_conn.execute(
                    "SELECT * FROM ab_tests WHERE reported_on <= ? ORDER BY comparison_id, arm_id, delivery_id",
                    (as_of,),
                ).fetchall()
            ]

        if not ab_rows:
            return {"campaign_id": campaign_id, "as_of": as_of, "comparisons": []}

        del_ids = sorted({r["delivery_id"] for r in ab_rows})
        ph = ",".join("?" for _ in del_ids)
        with _connect_ro(self.dataset_dir / "delivery_report.sqlite") as dr_conn:
            dels_by_id = {
                r["delivery_id"]: dict(r)
                for r in dr_conn.execute(
                    f"SELECT * FROM delivery_report WHERE delivery_id IN ({ph})", del_ids
                ).fetchall()
            }

        # Scope filter if case_id provided, else match campaign ads
        case_scope_ids: Optional[set[str]] = None
        if case_id:
            with _connect_ro(self.dataset_dir / "case_scopes.sqlite") as cs_conn:
                case_scope_ids = {
                    r["scope_id"]
                    for r in cs_conn.execute("SELECT scope_id FROM case_scopes WHERE case_id = ?", (case_id,)).fetchall()
                }

        comps: dict[str, list[dict[str, Any]]] = {}
        for r in ab_rows:
            d = dels_by_id.get(r["delivery_id"])
            if not d or d["ad_id"] not in camp_ads:
                continue
            if case_scope_ids is not None and d["scope_id"] not in case_scope_ids:
                continue
            comps.setdefault(r["comparison_id"], []).append({**r, "delivery": d})

        results: list[dict[str, Any]] = []
        with _connect_ro(self.dataset_dir / "outcome_reports.sqlite") as oc_conn, _connect_ro(
            self.dataset_dir / "secondary_reports.sqlite"
        ) as sr_conn:
            for comp_id, rows in sorted(comps.items()):
                arms_map: dict[str, list[dict[str, Any]]] = {}
                for row in rows:
                    arms_map.setdefault(row["arm_id"], []).append(row)

                arms_out: list[dict[str, Any]] = []
                for arm_id, arows in sorted(arms_map.items()):
                    spend = round(sum(x["delivery"]["spend_usd"] for x in arows), 2)
                    imps = sum(x["delivery"]["impressions"] for x in arows)
                    clicks = sum(x["delivery"]["clicks"] for x in arows)
                    out_sum = 0
                    out_pending = False
                    out_ids: list[str] = []
                    sec_num = 0
                    sec_den = 0
                    sec_pending = False
                    sec_ids: list[str] = []
                    for x in arows:
                        did = x["delivery_id"]
                        osnaps = self._latest_outcome_snapshot(oc_conn, did, as_of)
                        osnap = osnaps.get(success_event)
                        if osnap is None or osnap["count"] is None:
                            out_pending = True
                        else:
                            out_sum += osnap["count"]
                            out_ids.append(osnap["report_id"])
                        ssnap = self._latest_secondary_snapshot(sr_conn, did, secondary_metric, as_of)
                        if ssnap is None:
                            sec_pending = True
                        elif ssnap["numerator"] is None:
                            sec_pending = True
                            sec_ids.append(ssnap["report_id"])
                        else:
                            sec_num += ssnap["numerator"]
                            sec_den += ssnap["denominator"]
                            sec_ids.append(ssnap["report_id"])

                    pri_val: Optional[float] = None
                    if not out_pending:
                        if objective == "cost_per_outcome" and out_sum > 0:
                            pri_val = round(spend / out_sum, 2)
                        elif objective == "max_confirmed_outcomes":
                            pri_val = float(out_sum)
                        elif objective == "net_value" and outcome_value_usd is not None:
                            pri_val = round(out_sum * (outcome_value_usd - ic) - spend, 2)

                    sec_val = round(100.0 * sec_num / sec_den, 2) if (not sec_pending and sec_den > 0) else None
                    meets = (
                        _eval_secondary_operator(sec_num, sec_den, secondary_operator, secondary_limit_pct)
                        if (not sec_pending and sec_den > 0)
                        else None
                    )
                    arms_out.append(
                        {
                            "arm_id": arm_id,
                            "ad_ids": sorted({x["delivery"]["ad_id"] for x in arows}),
                            "scope_ids": sorted({x["delivery"]["scope_id"] for x in arows}),
                            "delivery_ids": [x["delivery_id"] for x in arows],
                            "spend_usd": spend,
                            "impressions": imps,
                            "clicks": clicks,
                            "qualifying_outcomes": None if out_pending else out_sum,
                            "primary_value": pri_val,
                            "secondary_numerator": None if sec_pending else sec_num,
                            "secondary_denominator": sec_den if sec_den > 0 else None,
                            "secondary_value_pct": sec_val,
                            "meets_secondary_limit": meets,
                            "secondary_status": "pending" if sec_pending else "confirmed",
                            "assignment_method": arows[0]["assignment_method"],
                            "changed_element": arows[0]["changed_element"],
                            "held_fixed": arows[0]["held_fixed"],
                            "outcome_report_ids": out_ids,
                            "secondary_report_ids": sec_ids,
                        }
                    )

                results.append(
                    {
                        "comparison_id": comp_id,
                        "reported_on": rows[0]["reported_on"],
                        "arms": arms_out,
                    }
                )

        return {"campaign_id": campaign_id, "as_of": as_of, "comparisons": results}

    def get_ads_and_creatives(
        self, campaign_id: str, ad_ids: Optional[list[str]] = None, include_peers: bool = True
    ) -> dict[str, Any]:
        """Return ad copy, CTA, media_path, brand, and ad_source from ads.sqlite."""
        with _connect_ro(self.dataset_dir / "ads.sqlite") as conn:
            sql = "SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand FROM ads WHERE campaign_id = ?"
            params: list[Any] = [campaign_id]
            if not include_peers:
                sql += " AND ad_source = 'campaign'"
            if ad_ids:
                ph = ",".join("?" for _ in ad_ids)
                sql += f" AND ad_id IN ({ph})"
                params.extend(ad_ids)
            sql += " ORDER BY ad_source, ad_id"
            rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
        for r in rows:
            mp = r["media_path"]
            r["media_exists"] = bool(mp and (self.dataset_dir / mp).exists())
            r["media_type"] = "video" if mp.endswith(".mp4") else ("image" if mp else "text")
        return {"campaign_id": campaign_id, "ads": rows}

    def get_peer_benchmarks(self, campaign_id: str, as_of: str) -> dict[str, Any]:
        """Return peer ad deliveries, scopes, outcome definitions, and secondary reports up to as_of."""
        peers = self.get_ads_and_creatives(campaign_id, include_peers=True)["ads"]
        peer_ads = {a["ad_id"]: a for a in peers if a["ad_source"] == "peer"}
        if not peer_ads:
            return {"campaign_id": campaign_id, "as_of": as_of, "peer_deliveries": []}

        pids = list(peer_ads.keys())
        ph = ",".join("?" for _ in pids)
        with _connect_ro(self.dataset_dir / "delivery_report.sqlite") as dr_conn:
            del_rows = [
                dict(r)
                for r in dr_conn.execute(
                    f"SELECT * FROM delivery_report WHERE ad_id IN ({ph}) AND delivery_date <= ? ORDER BY delivery_id",
                    (*pids, as_of),
                ).fetchall()
            ]
        if not del_rows:
            return {"campaign_id": campaign_id, "as_of": as_of, "peer_deliveries": []}

        sids = sorted({d["scope_id"] for d in del_rows})
        sph = ",".join("?" for _ in sids)
        with _connect_ro(self.dataset_dir / "case_scopes.sqlite") as cs_conn:
            scopes = {
                r["scope_id"]: dict(r)
                for r in cs_conn.execute(
                    f"SELECT * FROM case_scopes WHERE scope_id IN ({sph})", sids
                ).fetchall()
            }

        out_list: list[dict[str, Any]] = []
        with _connect_ro(self.dataset_dir / "outcome_reports.sqlite") as oc_conn, _connect_ro(
            self.dataset_dir / "secondary_reports.sqlite"
        ) as sr_conn:
            for d in del_rows:
                osnaps = list(self._latest_outcome_snapshot(oc_conn, d["delivery_id"], as_of).values())
                srows = [
                    dict(r)
                    for r in sr_conn.execute(
                        """
                        SELECT report_id, delivery_id, metric, numerator, denominator, window_days, reported_on, settles_on
                        FROM secondary_reports
                        WHERE delivery_id = ? AND reported_on <= ?
                        ORDER BY reported_on DESC
                        """,
                        (d["delivery_id"], as_of),
                    ).fetchall()
                ]
                out_list.append(
                    {
                        "ad": peer_ads[d["ad_id"]],
                        "delivery": d,
                        "scope": scopes.get(d["scope_id"]),
                        "outcome_reports": osnaps,
                        "secondary_reports": srows,
                    }
                )
        return {"campaign_id": campaign_id, "as_of": as_of, "peer_deliveries": out_list}

    def get_video_segments(self, delivery_ids: list[str], as_of: str) -> dict[str, Any]:
        """Return video segment metrics for delivery_ids reported on or before as_of."""
        if not delivery_ids:
            return {"as_of": as_of, "segments": []}
        ph = ",".join("?" for _ in delivery_ids)
        with _connect_ro(self.dataset_dir / "video_segment_metrics.sqlite") as conn:
            rows = [
                dict(r)
                for r in conn.execute(
                    f"""
                    SELECT segment_report_id, delivery_id, segment_start_ms, segment_end_ms,
                           playbacks_at_start, playbacks_at_end, cta_clicks, reported_on
                    FROM video_segment_metrics
                    WHERE delivery_id IN ({ph}) AND reported_on <= ?
                    ORDER BY delivery_id, segment_start_ms
                    """,
                    (*delivery_ids, as_of),
                ).fetchall()
            ]
        for r in rows:
            start_str = _ms_to_timestamp(r["segment_start_ms"])
            end_str = _ms_to_timestamp(r["segment_end_ms"])
            r["timestamp_range"] = f"{start_str}–{end_str}"
            p_start = r["playbacks_at_start"]
            p_end = r["playbacks_at_end"]
            r["retention_pct"] = round(100.0 * p_end / p_start, 2) if p_start > 0 else None
            r["cta_click_rate_pct"] = (
                round(100.0 * r["cta_clicks"] / p_start, 2)
                if (r["cta_clicks"] is not None and p_start > 0)
                else None
            )
        return {"as_of": as_of, "segments": rows}

    def compute_budget_and_test_feasibility(
        self,
        budget_usd: float,
        allocations: list[dict[str, Any]],
        test_arm_cost_usd: Optional[float] = None,
        num_arms: int = 2,
        one_time_fee_usd: float = 0.0,
        as_of: Optional[str] = None,
        test_delivery_days: Optional[int] = None,
        test_reporting_days: Optional[int] = None,
        test_result_deadline: Optional[str] = None,
    ) -> dict[str, Any]:
        """Deterministically compute total allocated, unallocated_budget_usd, and test budget/timing feasibility."""
        from datetime import date, timedelta

        total_alloc = round(sum(float(a.get("allocation_usd", 0) or 0) for a in allocations), 2)
        unallocated = round(budget_usd - total_alloc, 2)
        if abs(unallocated - round(unallocated)) < 1e-9:
            unallocated_clean: int | float = int(round(unallocated))
        else:
            unallocated_clean = unallocated
        res: dict[str, Any] = {
            "budget_usd": budget_usd,
            "total_allocated_usd": total_alloc,
            "unallocated_budget_usd": unallocated_clean,
            "within_budget": total_alloc <= budget_usd + 1e-9,
        }
        if test_arm_cost_usd is not None:
            est = round(num_arms * test_arm_cost_usd + one_time_fee_usd, 2)
            res["estimated_test_cost_usd"] = int(round(est)) if abs(est - round(est)) < 1e-9 else est
            res["available_for_test_usd"] = unallocated_clean
            res["fits_budget"] = unallocated + 1e-9 >= est
            res["shortfall_usd"] = round(max(0.0, est - unallocated), 2)
        if (
            as_of
            and test_delivery_days is not None
            and test_reporting_days is not None
            and test_result_deadline
        ):
            start = date.fromisoformat(as_of)
            total_days = int(test_delivery_days) + int(test_reporting_days)
            expected_settle = (start + timedelta(days=total_days)).isoformat()
            res["expected_test_settle_date"] = expected_settle
            res["total_test_days"] = total_days
            res["test_result_deadline"] = test_result_deadline
            res["fits_deadline"] = expected_settle <= test_result_deadline
        return res

    def allocate_budget_deterministic(
        self,
        case_id: str,
        perf: Optional[dict[str, Any]] = None,
        csv_path: Optional[Path] = None,
        excluded_pairs: Optional[set[tuple[str, str]]] = None,
    ) -> tuple[list[dict[str, Any]], int | float]:
        """Deterministically rank eligible placements by objective and allocate within caps and budget."""
        req = self.get_request(case_id, csv_path=csv_path)
        perf_data = perf or self.get_scope_performance(case_id, csv_path=csv_path)
        budget = float(req["budget_usd"])
        obj = req["objective"]
        excluded = excluded_pairs or set()

        def _fmt_num(val: float) -> int | float:
            r = round(float(val), 2)
            return int(round(r)) if abs(r - round(r)) < 1e-9 else r

        elig = [
            p
            for p in perf_data["placements"]
            if p["eligible_for_funding"] and (p["ad_variant_id"], p["scope"]["scope_id"]) not in excluded
        ]

        is_res = obj == "net_value" and req["outcome_value_usd"] is None and req["incentive_cost_usd"] is not None
        if is_res:
            best = None
            for p in elig:
                rp = p.get("reservation_projection")
                if rp and rp["positive_net_value"] and float(rp["reservation_price_usd"]) <= budget + 1e-9:
                    if best is None or rp["projected_net_value_usd"] > best["reservation_projection"]["projected_net_value_usd"]:
                        best = p
            if best is None:
                return [], _fmt_num(budget)
            amt = float(best["reservation_projection"]["reservation_price_usd"])
            allocs = [
                {
                    "ad_variant_id": best["ad_variant_id"],
                    "scope": {"scope_id": best["scope"]["scope_id"]},
                    "allocation_usd": _fmt_num(amt),
                }
            ]
            return allocs, _fmt_num(max(0.0, budget - amt))

        def _rank_key(p: dict[str, Any]) -> tuple[Any, ...]:
            if obj == "cost_per_outcome":
                return (
                    float(p["primary"]["value"]),
                    -(p["qualifying_outcomes"] or 0),
                    p["scope"]["scope_id"],
                    p["ad_variant_id"],
                )
            if obj == "max_confirmed_outcomes":
                return (
                    -(p["primary"]["outcomes_per_spend"] or 0.0),
                    -(p["qualifying_outcomes"] or 0),
                    p["scope"]["scope_id"],
                    p["ad_variant_id"],
                )
            if obj == "net_value":
                return (
                    -(p["primary"]["net_value_per_spend_usd"] or 0.0),
                    -(float(p["primary"]["value"]) if p["primary"]["value"] is not None else 0.0),
                    p["scope"]["scope_id"],
                    p["ad_variant_id"],
                )
            return (p["scope"]["scope_id"], p["ad_variant_id"])

        scope_caps = {
            s["scope_id"]: float(s["max_spend_usd"] if s["max_spend_usd"] is not None else budget)
            for s in perf_data["scopes"]
        }
        scope_used: dict[str, float] = {}
        rem = budget
        allocs: list[dict[str, Any]] = []

        for p in sorted(elig, key=_rank_key):
            if rem <= 1e-9:
                break
            sid = p["scope"]["scope_id"]
            aid = p["ad_variant_id"]
            ad_cap = float(p["effective_max_spend_usd"])
            s_room = max(0.0, scope_caps.get(sid, budget) - scope_used.get(sid, 0.0))
            amt = min(rem, ad_cap, s_room)
            if amt > 1e-9:
                allocs.append(
                    {
                        "ad_variant_id": aid,
                        "scope": {"scope_id": sid},
                        "allocation_usd": _fmt_num(amt),
                    }
                )
                scope_used[sid] = scope_used.get(sid, 0.0) + amt
                rem -= amt

        return allocs, _fmt_num(max(0.0, rem))
