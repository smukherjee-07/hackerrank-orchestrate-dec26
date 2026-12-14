"""Compact single-LLM-call campaign agent backed by deterministic SQLite tools and assembler."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Optional

from google.genai import types

from src.assembler import (
    build_analyzed_comparisons,
    build_base_evidence_refs,
    build_decision_metrics,
    finalize_proposed_comparisons,
)
from src.db_tools import MarketingDB
from src.usage_tracker import LLMClient
from src.verifier import PlanVerifier


CODE_DIR = Path(__file__).resolve().parents[1]
COMPACT_PROMPT_PATH = CODE_DIR / "prompts" / "compact_prompt.md"
MEDIA_CACHE_PATH = CODE_DIR / "cache" / "media_cache.json"


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, stripping markdown fences if present."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(cleaned[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not parse JSON object from response: {cleaned[:300]}")


def _select_ads_for_vlm(
    req: dict[str, Any],
    perf: dict[str, Any],
    vids_segments: list[dict[str, Any]],
    compact_ads: list[dict[str, Any]],
) -> list[str]:
    """Select ad_ids that require VLM inspection only when a creative detail changes the decision."""
    ad_ids: set[str] = set()

    # 1. Creative/visual handoff conflict across >=2 eligible ads in the same scope
    elig = [p for p in perf["placements"] if p["eligible_for_funding"]]
    by_scope: dict[str, list[dict[str, Any]]] = {}
    for p in elig:
        by_scope.setdefault(p["scope"]["scope_id"], []).append(p)
    handoff_kws = (
        "handoff", "does not satisfy", "not approved", "slot needs", "must show",
        "footage", "render", "side-on", "forward-facing", "cutout", "white sku",
        "dark device", "green-sweater", "artwork", "screen", "require",
    )
    for plist in by_scope.values():
        if len(plist) > 1:
            reasons = " ".join((p.get("ad_limit") or {}).get("reason", "") for p in plist).lower()
            if any(w in reasons for w in handoff_kws):
                ad_ids.update(p["ad_variant_id"] for p in plist)

    # 2. Peer creative detail asked -> inspect peer ad(s)
    q = req["question"].lower()
    if "peer creative" in q or "peer ad" in q or ("peer" in q and "idea" in q):
        ad_ids.update(a["ad_id"] for a in compact_ads if a["src"] == "peer")

    # 3. Video opening/scene/cut asked -> inspect only eligible video ad(s) that have segment reports
    if any(w in q for w in ("opening", "scene", "cut that opens", "video segment", "timestamp", "which portion")):
        seg_dels = {s["delivery_id"] for s in vids_segments}
        for p in perf["placements"]:
            if p["scope"]["eligible"] == 1 and any(d in seg_dels for d in p["delivery_ids"]):
                ad_ids.add(p["ad_variant_id"])

    return sorted(ad_ids)


def _extract_video_keyframes(video_path: Path, max_frames: int = 4) -> list[tuple[str, bytes]]:
    """Extract evenly spaced JPEG keyframes with timestamps using OpenCV as fallback for models without mp4 support."""
    import cv2  # type: ignore

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            return []
        indices = sorted({min(total_frames - 1, int(i * (total_frames - 1) / max(1, max_frames - 1))) for i in range(max_frames)})
        out: list[tuple[str, bytes]] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            sec = idx / fps
            ts = f"{int(sec // 60):02d}:{sec % 60:05.2f}"
            ok_enc, buf = cv2.imencode(".jpg", frame)
            if ok_enc:
                out.append((ts, buf.tobytes()))
        return out
    finally:
        cap.release()


class MediaInspectorCache:
    """Thread-safe on-demand VLM inspector cached by ad_id."""

    def __init__(self, db: MarketingDB, llm: LLMClient, cache_path: Path = MEDIA_CACHE_PATH) -> None:
        self.db = db
        self.llm = llm
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._ad_locks: dict[str, threading.Lock] = {}
        self._cache: dict[str, Any] = {}
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        if self.cache_path.exists():
            try:
                self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}

    def _get_ad_lock(self, ad_id: str) -> threading.Lock:
        with self._lock:
            if ad_id not in self._ad_locks:
                self._ad_locks[ad_id] = threading.Lock()
            return self._ad_locks[ad_id]

    def inspect_ad_media(
        self,
        campaign_id: str,
        ad_id: str,
        case_id: str = "media_cache",
        model: Optional[str] = None,
        fallback_models: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        ad_lock = self._get_ad_lock(ad_id)
        with ad_lock:
            with self._lock:
                cached = self._cache.get(ad_id)
            if cached is not None:
                return cached

            ads_res = self.db.get_ads_and_creatives(campaign_id, ad_ids=[ad_id], include_peers=True)
            if not ads_res["ads"]:
                return {"ad_id": ad_id, "error": f"Ad {ad_id} not found for {campaign_id}"}
            ad = ads_res["ads"][0]
            mp = ad["media_path"]
            if not mp:
                return {"ad_id": ad_id, "media_type": "text_only", "visual_description": "Text-only ad; no image or video file."}
            full_path = self.db.dataset_dir / mp
            if not full_path.exists():
                return {"ad_id": ad_id, "error": f"Media file missing: {mp}"}

            prompt_text = (
                f"Describe this marketing creative ({ad_id}, {ad['brand']}, media_path={mp}) accurately for media-buying review. "
                "List: (1) visual subject, colors/finish, camera angle (e.g., side-on vs front-facing), setting/scene, "
                "(2) any visible on-screen text, overlays, UI screens, "
                "(3) if video frames/video: scene progression with timestamps, "
                "(4) language of any text. Be concise, factual, and literal."
            )

            active_primary = model or self.llm.model
            parts: list[Any] = []
            if full_path.suffix.lower() == ".mp4":
                # On Gemma/Ollama models, extract 4 JPEG keyframes directly to avoid wasted failed .mp4 calls
                use_frames_directly = ("gemma" in active_primary.lower()) or ("ollama" in active_primary.lower())
                if not use_frames_directly:
                    raw_bytes = full_path.read_bytes()
                    try:
                        resp, model_used = self.llm.generate(
                            contents=[types.Part.from_bytes(data=raw_bytes, mime_type="video/mp4"), prompt_text],
                            config=types.GenerateContentConfig(temperature=0.0),
                            case_id=case_id,
                            purpose=f"media_inspect:{ad_id}",
                            model=model,
                            fallback_models=fallback_models,
                        )
                    except Exception:
                        use_frames_directly = True
                if use_frames_directly:
                    frames = _extract_video_keyframes(full_path, max_frames=4)
                    if not frames:
                        return {"ad_id": ad_id, "media_path": mp, "visual_description": f"Video file {mp} (could not inspect frames)."}
                    parts = []
                    for ts, jpg in frames:
                        parts.append(f"Frame at {ts}:")
                        parts.append(types.Part.from_bytes(data=jpg, mime_type="image/jpeg"))
                    parts.append(prompt_text)
                    resp, model_used = self.llm.generate(
                        contents=parts,
                        config=types.GenerateContentConfig(temperature=0.0),
                        case_id=case_id,
                        purpose=f"media_inspect_frames:{ad_id}",
                        model=model,
                        fallback_models=fallback_models,
                    )
            else:
                raw_bytes = full_path.read_bytes()
                resp, model_used = self.llm.generate(
                    contents=[types.Part.from_bytes(data=raw_bytes, mime_type="image/jpeg"), prompt_text],
                    config=types.GenerateContentConfig(temperature=0.0),
                    case_id=case_id,
                    purpose=f"media_inspect:{ad_id}",
                    model=model,
                    fallback_models=fallback_models,
                )

            desc = (resp.text or "").strip()
            entry = {
                "ad_id": ad_id,
                "media_path": mp,
                "media_type": ad["media_type"],
                "model": model_used,
                "visual_description": desc,
            }
            with self._lock:
                self._cache[ad_id] = entry
                self.cache_path.write_bytes(json.dumps(self._cache, indent=2, ensure_ascii=False).encode("utf-8"))
            return entry


class CampaignAgent:
    """Deterministic retrieval + assembly + single compact LLM reasoning call per case."""

    def __init__(
        self,
        db: MarketingDB,
        llm: LLMClient,
        verifier: PlanVerifier,
        traces_dir: Optional[Path] = None,
        enable_vlm_media: bool = True,
    ) -> None:
        self.db = db
        self.llm = llm
        self.verifier = verifier
        self.traces_dir = traces_dir or (CODE_DIR / "traces")
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.enable_vlm_media = enable_vlm_media
        self.instruction_template = COMPACT_PROMPT_PATH.read_text(encoding="utf-8")
        self.media_inspector = MediaInspectorCache(db=db, llm=llm)

    def _build_compact_evidence_pack(
        self,
        case_id: str,
        csv_path: Optional[Path],
        primary_model: Optional[str] = None,
        fallback_models: Optional[list[str]] = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run all deterministic tools and return (context_bundle, compact_pack_for_llm)."""
        rb = self.db.get_request_and_brief(case_id, csv_path=csv_path)
        req = rb["request"]
        perf = self.db.get_scope_performance(case_id, csv_path=csv_path)
        ab_data = self.db.get_ab_tests(
            campaign_id=req["campaign_id"],
            as_of=req["as_of"],
            success_event=req["success_event"],
            secondary_metric=req["secondary_metric"],
            secondary_operator=req["secondary_operator"],
            secondary_limit_pct=req["secondary_limit_pct"],
            objective=req["objective"],
            outcome_value_usd=req["outcome_value_usd"],
            incentive_cost_usd=req["incentive_cost_usd"],
            case_id=case_id,
        )
        ads_data = self.db.get_ads_and_creatives(req["campaign_id"], include_peers=True)
        del_ids = [d for p in perf["placements"] for d in p["delivery_ids"]]
        vids_data = self.db.get_video_segments(del_ids, req["as_of"])
        base_allocs, base_unalloc = self.db.allocate_budget_deterministic(case_id, perf=perf, csv_path=csv_path)

        include_peers = any(
            w in req["question"].lower() for w in ("peer", "competitor", "benchmark", "other brand")
        ) or bool(re.search(r"delivery_\d+", req["question"]))
        peer_data = (
            self.db.get_peer_benchmarks(req["campaign_id"], req["as_of"])
            if include_peers
            else {"peer_deliveries": []}
        )

        # Compact scopes summary (1 line per scope)
        compact_scopes = [
            f"{s['scope_id']}: {s.get('region') or s['country']} | {s['channel']} | lang={s['language']} | "
            f"aud={s['audience']} | elig={s['eligible']} | cap={s['max_spend_usd']}"
            for s in perf["scopes"]
        ]

        # Compact placement lines (only essential numbers & flags)
        compact_placements = []
        elig_delivery_ids: set[str] = set()
        for p in perf["placements"]:
            if p["scope"]["eligible"] == 1:
                elig_delivery_ids.update(p["delivery_ids"])
            pri = p["primary"]
            sec = p["secondary"]
            lim_r = p["ad_limit"]["reason"] if p.get("ad_limit") else None
            line = (
                f"{p['ad_variant_id']}@{p['scope']['scope_id']} (elig_scope={p['scope']['eligible']}, "
                f"fund_ok={p['eligible_for_funding']}, eff_cap={p['effective_max_spend_usd']}): "
                f"spend=${p['spend_usd']}, clicks={p['clicks']}, ctr={p['ctr_pct']}%, "
                f"out={p['qualifying_outcomes']}, pri={pri['value']}({pri['status']}), "
                f"sec={sec['value']}({sec['status']}, {sec.get('numerator')}/{sec.get('denominator')}, "
                f"meets={sec['meets_limit']}, settles={sec.get('settles_on')})"
            )
            if p.get("reservation_projection"):
                rp = p["reservation_projection"]
                line += f" | res_proj: price=${rp['reservation_price_usd']}, proj_out={rp['projected_outcomes_floor']}, net=${rp['projected_net_value_usd']}"
            if lim_r:
                line += f" | limit_note: {lim_r}"
            compact_placements.append(line)

        # Campaign ads (and peers if relevant)
        relevant_ad_ids = {p["ad_variant_id"] for p in perf["placements"]}
        compact_ads = [
            {
                "ad_id": a["ad_id"],
                "src": a["ad_source"],
                "copy": a["ad_copy"],
                "cta": a["cta"],
                "media": a["media_path"],
            }
            for a in ads_data["ads"]
            if a["ad_id"] in relevant_ad_ids or (include_peers and a["ad_source"] == "peer")
        ]

        # Video segments: keep only eligible=1 deliveries when relevant or when segments exist for funded/candidate ads
        compact_vids = [
            f"{s['segment_report_id']} ({s['delivery_id']}): {s['timestamp_range']} "
            f"play={s['playbacks_at_start']}->{s['playbacks_at_end']}, cta_clicks={s['cta_clicks']}"
            for s in vids_data["segments"]
            if s["delivery_id"] in elig_delivery_ids
        ]

        # Condense brief to qualifying outcome + deadline lines
        brief_lines = [
            ln.strip()
            for ln in rb["campaign_brief"].splitlines()
            if ln.strip() and not ln.startswith("#") and ("Qualifying" in ln or "Primary" in ln or "Deadline" in ln or "Total budget" in ln)
        ]

        media_descriptions: dict[str, Any] = {}
        if self.enable_vlm_media:
            vlm_ad_ids = _select_ads_for_vlm(req, perf, vids_data["segments"], compact_ads)
            for aid in vlm_ad_ids:
                try:
                    media_descriptions[aid] = self.media_inspector.inspect_ad_media(
                        req["campaign_id"], aid, case_id=case_id, model=primary_model, fallback_models=fallback_models
                    ).get("visual_description")
                except Exception as exc:
                    media_descriptions[aid] = f"(media inspect skipped: {type(exc).__name__})"

        compact_pack: dict[str, Any] = {
            "request": {
                "case_id": req["case_id"],
                "campaign_id": req["campaign_id"],
                "as_of": req["as_of"],
                "deadline": req["decision_deadline"],
                "budget_usd": req["budget_usd"],
                "objective": req["objective"],
                "success_event": req["success_event"],
                "sec_rule": f"{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%",
                "question": req["question"],
            },
            "brief_summary": " ".join(brief_lines),
            "baseline_allocations": base_allocs,
            "baseline_unallocated_usd": base_unalloc,
            "scopes": compact_scopes,
            "placements": compact_placements,
            "creatives": compact_ads,
        }
        if media_descriptions:
            compact_pack["visual_descriptions"] = media_descriptions
        if ab_data["comparisons"]:
            compact_pack["completed_ab_tests"] = ab_data["comparisons"]
        if compact_vids:
            compact_pack["video_segments"] = compact_vids
        if peer_data["peer_deliveries"]:
            compact_pack["peer_benchmarks"] = peer_data["peer_deliveries"]

        context = {
            "rb": rb,
            "perf": perf,
            "ab_data": ab_data,
            "vids_data": vids_data,
            "peer_data": peer_data,
            "base_allocs": base_allocs,
            "base_unalloc": base_unalloc,
        }
        return context, compact_pack

    def run_case(
        self,
        case_id: str,
        csv_path: Optional[Path] = None,
        primary_model: Optional[str] = None,
        fallback_models: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Retrieve deterministically, make 1 compact LLM call, assemble & verify final plan."""
        ctx, compact_pack = self._build_compact_evidence_pack(
            case_id, csv_path=csv_path, primary_model=primary_model, fallback_models=fallback_models
        )
        req = ctx["rb"]["request"]
        perf = ctx["perf"]
        ab_data = ctx["ab_data"]
        vids_data = ctx["vids_data"]

        prompt = (
            self.instruction_template
            + "\n\n## Evidence Pack\n```json\n"
            + json.dumps(compact_pack, ensure_ascii=False)
            + "\n```\n"
        )

        # Put all instructions inside the single user prompt (works across Gemma, Gemini, & Ollama)
        llm_out: dict[str, Any] = {}
        raw_text = ""
        model_used = primary_model or self.llm.model
        for attempt in range(2):
            cur_prompt = (
                prompt
                if attempt == 0
                else (
                    prompt
                    + "\nYour previous output was not valid JSON. Respond ONLY with one valid JSON object matching the schema."
                )
            )
            resp, model_used = self.llm.generate(
                contents=cur_prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    thinking_config=types.ThinkingConfig(thinking_budget=256),
                ),
                case_id=case_id,
                purpose="compact_plan_call" if attempt == 0 else "compact_plan_retry",
                model=primary_model,
                fallback_models=fallback_models,
            )
            raw_text = resp.text or ""
            try:
                llm_out = _extract_json_object(raw_text)
                break
            except Exception:
                if attempt == 1:
                    llm_out = {}

        # Apply any LLM-identified creative handoff exclusions and recompute deterministic allocations
        excluded_pairs: set[tuple[str, str]] = set()
        for ex in llm_out.get("creative_handoff_exclusions") or []:
            if isinstance(ex, dict) and ex.get("ad_variant_id") and ex.get("scope_id"):
                excluded_pairs.add((str(ex["ad_variant_id"]), str(ex["scope_id"])))

        if excluded_pairs:
            allocs, unalloc = self.db.allocate_budget_deterministic(
                case_id, perf=perf, csv_path=csv_path, excluded_pairs=excluded_pairs
            )
        else:
            allocs, unalloc = ctx["base_allocs"], ctx["base_unalloc"]

        # Deterministic code assembly of decision_metrics, analyzed comparisons, test feasibility, and evidence_refs
        decision_metrics = build_decision_metrics(perf)
        analyzed_cmps = build_analyzed_comparisons(ab_data, req)
        proposed_cmps = finalize_proposed_comparisons(
            self.db, req, unalloc, llm_out.get("proposed_tests") or []
        )
        comparisons = analyzed_cmps + proposed_cmps

        evidence_refs = build_base_evidence_refs(
            req=req,
            perf=perf,
            ab_data=ab_data,
            vids_data=vids_data,
            extra_refs=llm_out.get("extra_evidence_refs") or [],
            valid_source_ids=self.verifier._valid_source_ids,
        )

        assembled_plan = {
            "case_id": case_id,
            "allocations_json": allocs,
            "unallocated_budget_usd": unalloc,
            "decision_metrics_json": decision_metrics,
            "creative_recommendations_json": llm_out.get("creative_recommendations_json") or [],
            "comparisons_json": comparisons,
            "evidence_refs_json": evidence_refs,
            "rationale": str(llm_out.get("rationale") or "").strip(),
        }

        verified_plan, verifier_issues = self.verifier.verify_and_repair(
            assembled_plan, case_id=case_id, csv_path=csv_path
        )

        trace_obj = {
            "case_id": case_id,
            "campaign_id": req["campaign_id"],
            "as_of": req["as_of"],
            "model": model_used,
            "tool_calls": [
                {"tool": "get_request_and_brief", "args": {"case_id": case_id}},
                {"tool": "get_scope_performance", "args": {"case_id": case_id}},
                {"tool": "get_ab_tests", "args": {"case_id": case_id, "as_of": req["as_of"]}},
                {"tool": "get_ads_and_creatives", "args": {"campaign_id": req["campaign_id"]}},
                {"tool": "get_video_segments", "args": {"count": len(vids_data["segments"])}},
                {"tool": "allocate_budget_deterministic", "args": {"excluded": sorted(excluded_pairs)}},
            ],
            "llm_raw_text": raw_text[:1500],
            "llm_parsed": llm_out,
            "verifier_issues": verifier_issues,
            "final_plan": verified_plan,
        }
        trace_file = self.traces_dir / f"{case_id}.json"
        trace_file.write_bytes(json.dumps(trace_obj, indent=2, ensure_ascii=False).encode("utf-8"))
        return verified_plan
