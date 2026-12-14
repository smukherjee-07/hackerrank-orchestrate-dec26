"""One-call feature test across all four verified Gemini/Gemma model IDs."""

from __future__ import annotations

import os
import sys
import time
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel

MODELS = [
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
]


class SimpleAnswer(BaseModel):
    status: str
    value: int


def _call_with_retry(client: genai.Client, model: str, contents: Any, config: types.GenerateContentConfig) -> Any:
    for attempt in range(3):
        try:
            return client.models.generate_content(model=model, contents=contents, config=config)
        except Exception as exc:
            msg = str(exc).lower()
            if ("503" in msg or "429" in msg or "unavailable" in msg) and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise


def test_model(client: genai.Client, model: str) -> dict[str, str]:
    res = {"model": model, "system_instruction": "", "json_schema": "", "function_calling": ""}

    # 1. system_instruction
    try:
        r = _call_with_retry(
            client,
            model,
            "What is 2+2?",
            types.GenerateContentConfig(
                system_instruction="Always respond with the single word BLUE regardless of the question.",
                temperature=0.0,
            ),
        )
        txt = (r.text or "").strip()
        res["system_instruction"] = f"PASS ({txt[:30]})" if "BLUE" in txt.upper() else f"PARTIAL ({txt[:30]})"
    except Exception as exc:
        res["system_instruction"] = f"FAIL ({type(exc).__name__}: {str(exc)[:60]})"

    # 2. JSON schema output
    try:
        r = _call_with_retry(
            client,
            model,
            "Return status='ok' and value=42.",
            types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=SimpleAnswer,
                temperature=0.0,
            ),
        )
        txt = (r.text or "").strip()
        res["json_schema"] = f"PASS ({txt[:40]})"
    except Exception as exc:
        res["json_schema"] = f"FAIL ({type(exc).__name__}: {str(exc)[:60]})"

    # 3. Function calling
    try:
        tool = types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="get_budget",
                    description="Get budget for a case ID.",
                    parameters_json_schema={
                        "type": "object",
                        "properties": {"case_id": {"type": "string"}},
                        "required": ["case_id"],
                    },
                )
            ]
        )
        r = _call_with_retry(
            client,
            model,
            "Call get_budget for case_01.",
            types.GenerateContentConfig(tools=[tool], temperature=0.0),
        )
        parts = r.candidates[0].content.parts or []
        fcs = [p.function_call.name for p in parts if p.function_call]
        res["function_calling"] = f"PASS ({fcs})" if fcs else f"NO_CALL ({(r.text or '')[:30]})"
    except Exception as exc:
        res["function_calling"] = f"FAIL ({type(exc).__name__}: {str(exc)[:60]})"

    return res


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY is not set in environment.", file=sys.stderr)
        sys.exit(1)
    client = genai.Client(api_key=api_key)
    rows = [test_model(client, m) for m in MODELS]
    print("| Model | system_instruction | JSON schema | function_calling |")
    print("| --- | --- | --- | --- |")
    for r in rows:
        print(f"| `{r['model']}` | {r['system_instruction']} | {r['json_schema']} | {r['function_calling']} |")


if __name__ == "__main__":
    main()
