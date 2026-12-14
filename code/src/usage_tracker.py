"""Single LLM wrapper with per-model config, rate limiting, persistent daily counters, jittered backoff, fallback, and token/cost tracking."""

from __future__ import annotations

import json
import os
import random
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Optional

import httpx
from google import genai
from google.genai import types


DEFAULT_MODEL = "gemma-4-31b-it"
DEFAULT_DAILY_COUNTER_PATH = Path(__file__).resolve().parents[1] / "cache" / "daily_calls.json"


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    rpm: int
    tpm: int
    daily_budget: int
    input_price_per_1m: float
    output_price_per_1m: float
    tier_label: str


# Per-model configuration matching user's AI Studio Free Tier dashboard limits.
# Pricing figures are the Standard Paid Tier list prices (USD per 1M tokens) from
# https://ai.google.dev/gemini-api/docs/pricing, tracked separately as reference cost
# while actual billed cost on Free Tier is $0.00.
MODEL_CONFIGS: dict[str, ModelConfig] = {
    "gemma-4-31b-it": ModelConfig(
        model_id="gemma-4-31b-it",
        rpm=24,
        tpm=14_000,
        daily_budget=14_000,
        input_price_per_1m=0.0,
        output_price_per_1m=0.0,
        tier_label="Free Tier (paid-tier list price: $0.00 / $0.00, not offered on paid tier)",
    ),
    "gemma-4-26b-a4b-it": ModelConfig(
        model_id="gemma-4-26b-a4b-it",
        rpm=24,
        tpm=14_000,
        daily_budget=14_000,
        input_price_per_1m=0.0,
        output_price_per_1m=0.0,
        tier_label="Free Tier (paid-tier list price: $0.00 / $0.00, not offered on paid tier)",
    ),
    "gemini-3.1-flash-lite": ModelConfig(
        model_id="gemini-3.1-flash-lite",
        rpm=12,
        tpm=200_000,
        daily_budget=450,
        input_price_per_1m=0.25,
        output_price_per_1m=1.50,
        tier_label="Free Tier ($0 actual; paid-tier list price $0.25 in / $1.50 out per 1M)",
    ),
    "gemini-3.5-flash-lite": ModelConfig(
        model_id="gemini-3.5-flash-lite",
        rpm=12,
        tpm=200_000,
        daily_budget=450,
        input_price_per_1m=0.30,
        output_price_per_1m=2.50,
        tier_label="Free Tier ($0 actual; paid-tier list price $0.30 in / $2.50 out per 1M)",
    ),
}


def get_model_config(model_id: str) -> ModelConfig:
    if model_id.startswith("ollama"):
        return ModelConfig(
            model_id=model_id,
            rpm=60,
            tpm=500_000,
            daily_budget=100_000,
            input_price_per_1m=0.0,
            output_price_per_1m=0.0,
            tier_label="Local Ollama ($0/1M)",
        )
    if model_id in MODEL_CONFIGS:
        return MODEL_CONFIGS[model_id]
    for k, cfg in MODEL_CONFIGS.items():
        if model_id.startswith(k):
            return cfg
    return ModelConfig(
        model_id=model_id,
        rpm=30,
        tpm=60_000,
        daily_budget=1_000,
        input_price_per_1m=0.30,
        output_price_per_1m=2.50,
        tier_label="Fallback Unlisted Rate",
    )


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    thoughts_tokens: int = 0,
) -> float:
    cfg = get_model_config(model)
    billable_output = output_tokens + thoughts_tokens
    return (
        input_tokens * cfg.input_price_per_1m + billable_output * cfg.output_price_per_1m
    ) / 1_000_000.0


def _estimate_prompt_tokens(contents: Any) -> int:
    if isinstance(contents, str):
        return max(1, len(contents) // 4 + 32)
    try:
        txt = json.dumps(contents, default=str)
        return max(1, len(txt) // 4 + 32)
    except Exception:
        return 512


class ModelRateLimiter:
    """Thread-safe 60-second sliding-window RPM and TPM limiter for a single model."""

    def __init__(self, rpm: int, tpm: int) -> None:
        self.rpm = max(1, rpm)
        self.tpm = max(1, tpm)
        self._lock = threading.Lock()
        self._events: deque[tuple[float, int]] = deque()

    def acquire(self, est_tokens: int) -> None:
        tokens = min(max(1, est_tokens), self.tpm)
        while True:
            wait_s = 0.0
            with self._lock:
                now = time.monotonic()
                cutoff = now - 60.0
                while self._events and self._events[0][0] <= cutoff:
                    self._events.popleft()
                cur_req = len(self._events)
                cur_tok = sum(t for _, t in self._events)
                if cur_req < self.rpm and cur_tok + tokens <= self.tpm:
                    self._events.append((now, tokens))
                    return
                if self._events:
                    oldest = self._events[0][0]
                    wait_s = max(0.05, (oldest + 60.05) - now)
                else:
                    wait_s = 0.2
            time.sleep(min(wait_s, 5.0))


class DailyCallCounter:
    """Thread-safe persistent daily call counter per model stored in JSON."""

    def __init__(self, path: Optional[Path] = DEFAULT_DAILY_COUNTER_PATH) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._counts: dict[str, dict[str, int]] = {}
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                try:
                    self._counts = json.loads(self.path.read_text(encoding="utf-8"))
                except Exception:
                    self._counts = {}

    def _today(self) -> str:
        return date.today().isoformat()

    def get_count(self, model_id: str) -> int:
        with self._lock:
            return int(self._counts.get(self._today(), {}).get(model_id, 0))

    def check_and_increment(self, model_id: str, daily_budget: int) -> int:
        with self._lock:
            day = self._today()
            day_map = self._counts.setdefault(day, {})
            cur = int(day_map.get(model_id, 0))
            if cur >= daily_budget:
                raise RuntimeError(f"Daily call budget ({daily_budget}) reached for model {model_id} on {day}.")
            day_map[model_id] = cur + 1
            if self.path is not None:
                self.path.write_bytes(json.dumps(self._counts, indent=2, sort_keys=True).encode("utf-8"))
            return cur + 1


@dataclass
class UsageRecord:
    timestamp: float
    case_id: str
    purpose: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    thoughts_tokens: int
    cached_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    latency_s: float


class UsageTracker:
    """Thread-safe accumulator for LLM calls, tokens, and estimated costs."""

    def __init__(self, log_path: Optional[Path] = None) -> None:
        self._lock = threading.Lock()
        self.records: list[UsageRecord] = []
        self.log_path = log_path
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            if self.log_path.exists():
                self._load_existing()

    def _load_existing(self) -> None:
        assert self.log_path is not None
        loaded: list[UsageRecord] = []
        with self.log_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                loaded.append(UsageRecord(**json.loads(line)))
        self.records = loaded

    def record(
        self,
        *,
        case_id: str,
        purpose: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        thoughts_tokens: int = 0,
        cached_tokens: int = 0,
        total_tokens: Optional[int] = None,
        latency_s: float = 0.0,
        provider: str = "google-genai",
    ) -> UsageRecord:
        if total_tokens is None:
            total_tokens = input_tokens + output_tokens + thoughts_tokens
        cost = estimate_cost_usd(model, input_tokens, output_tokens, thoughts_tokens)
        rec = UsageRecord(
            timestamp=time.time(),
            case_id=case_id,
            purpose=purpose,
            provider=provider,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thoughts_tokens=thoughts_tokens,
            cached_tokens=cached_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=cost,
            latency_s=latency_s,
        )
        with self._lock:
            self.records.append(rec)
            if self.log_path is not None:
                with self.log_path.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
        return rec

    def summary(self, num_requests: Optional[int] = None) -> dict[str, Any]:
        with self._lock:
            recs = list(self.records)
        by_model: dict[str, dict[str, Any]] = {}
        distinct_cases = {r.case_id for r in recs if r.case_id}
        denom = num_requests if num_requests and num_requests > 0 else max(len(distinct_cases), 1)

        total_calls = 0
        total_in = 0
        total_out_cand = 0
        total_thoughts = 0
        total_out_billable = 0
        total_tokens = 0
        total_cost = 0.0

        for r in recs:
            key = f"{r.provider}/{r.model}"
            m = by_model.setdefault(
                key,
                {
                    "provider": r.provider,
                    "model": r.model,
                    "calls": 0,
                    "input_tokens": 0,
                    "candidates_output_tokens": 0,
                    "thoughts_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
            )
            billable_out = r.output_tokens + r.thoughts_tokens
            rec_total = r.input_tokens + billable_out
            m["calls"] += 1
            m["input_tokens"] += r.input_tokens
            m["candidates_output_tokens"] += r.output_tokens
            m["thoughts_tokens"] += r.thoughts_tokens
            m["output_tokens"] += billable_out
            m["total_tokens"] += rec_total
            m["estimated_cost_usd"] += r.estimated_cost_usd

            total_calls += 1
            total_in += r.input_tokens
            total_out_cand += r.output_tokens
            total_thoughts += r.thoughts_tokens
            total_out_billable += billable_out
            total_tokens += rec_total
            total_cost += r.estimated_cost_usd

        return {
            "num_requests": denom,
            "total_calls": total_calls,
            "input_tokens": total_in,
            "candidates_output_tokens": total_out_cand,
            "thoughts_tokens": total_thoughts,
            "output_tokens": total_out_billable,
            "total_tokens": total_tokens,
            "avg_tokens_per_request": total_tokens / denom,
            "actual_total_cost_usd": 0.0,
            "actual_cost_per_request_usd": 0.0,
            "estimated_total_cost_usd": 0.0,
            "estimated_cost_per_request_usd": 0.0,
            "reference_paid_tier_total_cost_usd": total_cost,
            "reference_paid_tier_cost_per_request_usd": total_cost / denom,
            "by_model": list(by_model.values()),
        }

    def write_markdown_report(self, output_path: Path, num_requests: Optional[int] = None) -> str:
        s = self.summary(num_requests=num_requests)
        lines = [
            "# Token Usage and Cost Report",
            "",
            f"- **Billing tier:** Google AI Studio Free Tier",
            f"- **Requests in run:** {s['num_requests']}",
            f"- **Total model calls:** {s['total_calls']}",
            f"- **Total input tokens:** {s['input_tokens']:,}",
            f"- **Total output tokens (candidates + thoughts):** {s['output_tokens']:,} "
            f"(candidates: {s['candidates_output_tokens']:,}, thoughts: {s['thoughts_tokens']:,})",
            f"- **Total tokens:** {s['total_tokens']:,}",
            f"- **Average tokens per request:** {s['avg_tokens_per_request']:,.2f}",
            f"- **Actual total cost (Free Tier):** $0.0000",
            f"- **Actual cost per request (Free Tier):** $0.000000",
            f"- **Estimated paid-tier list-price cost (reference only):** ${s['reference_paid_tier_total_cost_usd']:.4f} "
            f"(${s['reference_paid_tier_cost_per_request_usd']:.6f} / request)",
            "",
            "## Per-Model Breakdown",
            "",
            "| Provider | Model | Calls | Input Tokens | Output Tokens (Cand + Thoughts) | Total Tokens | Actual Cost (Free Tier) | Ref. Paid-Tier List Cost |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for m in s["by_model"]:
            lines.append(
                f"| {m['provider']} | `{m['model']}` | {m['calls']:,} | {m['input_tokens']:,} | "
                f"{m['output_tokens']:,} ({m['candidates_output_tokens']:,} + {m['thoughts_tokens']:,}) | "
                f"{m['total_tokens']:,} | $0.0000 | ${m['estimated_cost_usd']:.4f} |"
            )
        if not s["by_model"]:
            lines.append("| google-genai | (none recorded) | 0 | 0 | 0 | 0 | $0.0000 | $0.0000 |")

        lines.extend(["", "## Pricing Basis (Free Tier vs. Paid-Tier List Prices)", ""])
        for m in s["by_model"]:
            cfg = get_model_config(m["model"])
            lines.append(
                f"- `{m['model']}`: Free Tier actual `$0.00`; paid-tier list price `${cfg.input_price_per_1m:.2f}` / 1M input tokens, "
                f"`${cfg.output_price_per_1m:.2f}` / 1M output tokens (including thinking tokens)."
            )
        lines.append("")

        text = "\n".join(lines)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(text.encode("utf-8"))
        return text


class _SimpleTextResponse:
    """Minimal response wrapper for non-Google fallback providers (e.g., local Ollama)."""

    def __init__(self, text: str) -> None:
        self.text = text


def _call_ollama_chat(model_spec: str, contents: Any, timeout_s: float) -> tuple[str, str, int, int]:
    """Call local Ollama server at localhost:11434; return (model_used, text, in_tok, out_tok)."""
    tags_resp = httpx.get("http://localhost:11434/api/tags", timeout=3.0)
    tags_resp.raise_for_status()
    available = [m.get("name") for m in tags_resp.json().get("models", []) if m.get("name")]
    if not available:
        raise RuntimeError("Local Ollama has no pulled models installed.")

    requested = model_spec.split(":", 1)[1] if ":" in model_spec else ""
    chosen = requested if (requested and requested in available) else available[0]

    # Convert contents (string or list with text/image parts) into Ollama message
    text_parts: list[str] = []
    images_b64: list[str] = []
    if isinstance(contents, str):
        text_parts.append(contents)
    elif isinstance(contents, list):
        import base64
        for item in contents:
            if isinstance(item, str):
                text_parts.append(item)
            elif hasattr(item, "inline_data") and item.inline_data is not None:
                data = item.inline_data.data
                if isinstance(data, (bytes, bytearray)):
                    images_b64.append(base64.b64encode(data).decode("ascii"))
    else:
        text_parts.append(str(contents))

    msg: dict[str, Any] = {"role": "user", "content": "\n".join(text_parts)}
    if images_b64:
        msg["images"] = images_b64

    payload = {
        "model": chosen,
        "messages": [msg],
        "stream": False,
        "options": {"temperature": 0.1},
    }
    resp = httpx.post("http://localhost:11434/api/chat", json=payload, timeout=timeout_s)
    resp.raise_for_status()
    data = resp.json()
    reply_text = (data.get("message") or {}).get("content") or ""
    in_tok = int(data.get("prompt_eval_count") or max(1, len(msg["content"]) // 4))
    out_tok = int(data.get("eval_count") or max(1, len(reply_text) // 4))
    return f"ollama:{chosen}", reply_text, in_tok, out_tok


class LLMClient:
    """Single LLM wrapper with per-model rate limiters, persistent daily counters, 60s timeout, jittered backoff, and fallback."""

    def __init__(
        self,
        tracker: Optional[UsageTracker] = None,
        model: str = DEFAULT_MODEL,
        fallback_models: Optional[list[str]] = None,
        max_retries_per_model: int = 2,
        timeout_ms: int = 60_000,
        daily_counter: Optional[DailyCallCounter] = None,
    ) -> None:
        self.tracker = tracker or UsageTracker()
        self.model = model
        self.fallback_models = list(fallback_models) if fallback_models else []
        self.max_retries_per_model = max(1, max_retries_per_model)
        self.timeout_ms = timeout_ms
        self.daily_counter = daily_counter or DailyCallCounter()
        self._limiters: dict[str, ModelRateLimiter] = {}
        self._limiter_lock = threading.Lock()
        self._client: Optional[genai.Client] = None
        self._client_lock = threading.Lock()
        self._print_lock = threading.Lock()

    def _log(self, msg: str) -> None:
        with self._print_lock:
            print(msg, flush=True)

    def _get_limiter(self, model_id: str) -> ModelRateLimiter:
        with self._limiter_lock:
            if model_id not in self._limiters:
                cfg = get_model_config(model_id)
                self._limiters[model_id] = ModelRateLimiter(rpm=cfg.rpm, tpm=cfg.tpm)
            return self._limiters[model_id]

    def _get_client(self) -> genai.Client:
        with self._client_lock:
            if self._client is None:
                api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
                if not api_key:
                    raise RuntimeError(
                        "GEMINI_API_KEY environment variable is not set. "
                        "Set it in your shell before running."
                    )
                self._client = genai.Client(
                    api_key=api_key,
                    http_options=types.HttpOptions(timeout=self.timeout_ms),
                )
            return self._client

    def generate(
        self,
        *,
        contents: Any,
        config: Optional[types.GenerateContentConfig] = None,
        case_id: str = "global",
        purpose: str = "agent_turn",
        model: Optional[str] = None,
        fallback_models: Optional[list[str]] = None,
    ) -> tuple[Any, str]:
        """Call model with rate limiting, daily cap, 60s timeout, jittered backoff on 503/429/timeout, and fallback."""
        primary = model or self.model
        fb = self.fallback_models if fallback_models is None else fallback_models
        models_to_try = [primary] + [m for m in fb if m != primary]
        est_tok = _estimate_prompt_tokens(contents)

        last_err: Optional[Exception] = None
        for active_model in models_to_try:
            # Handle local Ollama fallback cleanly
            if active_model.startswith("ollama"):
                self._log(f"  [LLM] {case_id} | {purpose} | {active_model} | attempting local Ollama")
                t0 = time.perf_counter()
                try:
                    used_id, reply_text, in_tok, out_tok = _call_ollama_chat(
                        active_model, contents, timeout_s=self.timeout_ms / 1000.0
                    )
                    latency = time.perf_counter() - t0
                    self.tracker.record(
                        case_id=case_id,
                        purpose=purpose,
                        model=used_id,
                        provider="ollama",
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        latency_s=latency,
                    )
                    self._log(f"  [LLM] {case_id} | {purpose} | {used_id} | OK {latency:.1f}s (in={in_tok}, out={out_tok})")
                    return _SimpleTextResponse(reply_text), used_id
                except Exception as exc:
                    last_err = exc
                    self._log(f"  [LLM] {case_id} | {purpose} | {active_model} | SKIP ({type(exc).__name__}: {str(exc)[:100]})")
                    continue

            client = self._get_client()
            cfg = get_model_config(active_model)
            limiter = self._get_limiter(active_model)
            for attempt in range(self.max_retries_per_model):
                limiter.acquire(est_tok)
                try:
                    self.daily_counter.check_and_increment(active_model, cfg.daily_budget)
                except RuntimeError as budget_err:
                    last_err = budget_err
                    self._log(f"  [LLM] {case_id} | {purpose} | {active_model} | SKIP ({budget_err})")
                    break

                self._log(
                    f"  [LLM] {case_id} | {purpose} | {active_model} | attempt {attempt + 1}/{self.max_retries_per_model} (est_in~{est_tok})"
                )
                t0 = time.perf_counter()
                try:
                    try:
                        resp = client.models.generate_content(
                            model=active_model,
                            contents=contents,
                            config=config,
                        )
                    except Exception as exc_inner:
                        if config is not None and getattr(config, "thinking_config", None) is not None and "thinking" in str(exc_inner).lower():
                            config = config.model_copy(update={"thinking_config": None})
                            resp = client.models.generate_content(
                                model=active_model,
                                contents=contents,
                                config=config,
                            )
                        else:
                            raise exc_inner
                    latency = time.perf_counter() - t0
                    um = resp.usage_metadata
                    in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
                    cand_tok = int(getattr(um, "candidates_token_count", 0) or 0)
                    thought_tok = int(getattr(um, "thoughts_token_count", 0) or 0)
                    cached_tok = int(getattr(um, "cached_content_token_count", 0) or 0)
                    tot_tok = getattr(um, "total_token_count", None)
                    self.tracker.record(
                        case_id=case_id,
                        purpose=purpose,
                        model=active_model,
                        input_tokens=in_tok,
                        output_tokens=cand_tok,
                        thoughts_tokens=thought_tok,
                        cached_tokens=cached_tok,
                        total_tokens=int(tot_tok) if tot_tok is not None else None,
                        latency_s=latency,
                    )
                    self._log(
                        f"  [LLM] {case_id} | {purpose} | {active_model} | OK {latency:.1f}s (in={in_tok}, out={cand_tok}, th={thought_tok})"
                    )
                    return resp, active_model
                except Exception as exc:
                    latency = time.perf_counter() - t0
                    last_err = exc
                    msg = str(exc).lower()
                    self._log(
                        f"  [LLM] {case_id} | {purpose} | {active_model} | FAIL {latency:.1f}s ({type(exc).__name__}: {str(exc)[:120]})"
                    )
                    is_transient = any(
                        tok in msg
                        for tok in ("503", "429", "resource_exhausted", "quota", "500", "502", "504", "timeout", "timed out", "unavailable")
                    )
                    if not is_transient:
                        raise
                    if attempt < self.max_retries_per_model - 1:
                        backoff = min((1.5 * (2 ** attempt)) + random.uniform(0.1, 1.0), 15.0)
                        time.sleep(backoff)
        assert last_err is not None
        raise last_err
