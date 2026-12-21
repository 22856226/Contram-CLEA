from __future__ import annotations

import json
import os
import time
from typing import Any

from .azure_auth import build_azure_openai_api_key_arg


def request_timeout_seconds(default: float = 900.0) -> float:
    raw = os.environ.get("RTM_LLM_TIMEOUT_SECONDS")
    if not raw:
        return default
    try:
        return max(30.0, float(raw))
    except Exception:
        return default


def request_max_retries(default: int = 2) -> int:
    raw = os.environ.get("RTM_LLM_MAX_RETRIES")
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except Exception:
        return default


def max_completion_tokens(default: int | None = None) -> int | None:
    raw = os.environ.get("RTM_MAX_COMPLETION_TOKENS")
    if not raw:
        return default
    try:
        return max(256, int(raw))
    except Exception:
        return default


def retry_sleep_seconds(attempt: int) -> float:
    return min(30.0, 3.0 * (attempt + 1))


def call_azure_responses(
    prompt: str,
    model: str | None = None,
    reasoning_effort: str | None = None,
) -> str:
    return call_azure_responses_with_metadata(prompt, model=model, reasoning_effort=reasoning_effort)["text"]


def _model_dump(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump()
        except Exception:
            pass
    if hasattr(obj, "dict"):
        try:
            return obj.dict()
        except Exception:
            pass
    return {}


def _usage_dict(response: Any) -> dict[str, Any]:
    raw = getattr(response, "usage", None)
    data = _model_dump(raw)
    if not data:
        response_data = _model_dump(response)
        usage = response_data.get("usage")
        data = usage if isinstance(usage, dict) else {}
    return {str(k): v for k, v in data.items() if isinstance(v, (int, float, str, dict, list))}


def call_azure_responses_with_metadata(
    prompt: str,
    model: str | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    from openai import OpenAI
    client = OpenAI(
        api_key=build_azure_openai_api_key_arg(),
        base_url=os.environ["AZURE_OPENAI_BASE_URL"],
    )
    kwargs: dict[str, Any] = {
        "model": model
        or os.environ.get("AZURE_GPT55_DEPLOYMENT")
        or os.environ.get("AZURE_OPENAI_DEPLOYMENT")
        or "gpt-5.5",
        "input": prompt,
    }
    effort = reasoning_effort or os.environ.get("AZURE_REASONING_EFFORT")
    if effort:
        kwargs["reasoning"] = {"effort": effort}
    last_error: Exception | None = None
    for attempt in range(request_max_retries() + 1):
        try:
            response = client.with_options(timeout=request_timeout_seconds()).responses.create(**kwargs)
            text = response.output_text or ""
            if not text.strip():
                raise RuntimeError("Azure responses call returned empty output_text")
            return {"text": text, "usage": _usage_dict(response), "api": "responses"}
        except Exception as exc:
            last_error = exc
            if attempt >= request_max_retries():
                break
            time.sleep(retry_sleep_seconds(attempt))
    raise RuntimeError(f"Azure responses call failed after retries: {last_error}") from last_error


def call_azure_chat(
    prompt: str,
    model: str | None = None,
    reasoning_effort: str | None = None,
) -> str:
    return call_azure_chat_with_metadata(prompt, model=model, reasoning_effort=reasoning_effort)["text"]


def call_azure_chat_with_metadata(
    prompt: str,
    model: str | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    from openai import OpenAI

    client = OpenAI(
        api_key=build_azure_openai_api_key_arg(),
        base_url=os.environ["AZURE_OPENAI_BASE_URL"],
    )
    kwargs: dict[str, Any] = {
        "model": model
        or os.environ.get("AZURE_GPT55_DEPLOYMENT")
        or os.environ.get("AZURE_OPENAI_DEPLOYMENT")
        or "gpt-5.5",
        "messages": [{"role": "user", "content": prompt}],
    }
    effort = reasoning_effort or os.environ.get("AZURE_REASONING_EFFORT")
    if effort:
        kwargs["reasoning_effort"] = effort
    max_tokens = max_completion_tokens()
    if max_tokens:
        kwargs["max_completion_tokens"] = max_tokens
    last_error: Exception | None = None
    for attempt in range(request_max_retries() + 1):
        try:
            resp = client.with_options(timeout=request_timeout_seconds()).chat.completions.create(**kwargs)
            content = resp.choices[0].message.content or ""
            if not content.strip():
                raise RuntimeError("Azure chat call returned empty message content")
            return {"text": content, "usage": _usage_dict(resp), "api": "chat.completions"}
        except Exception as exc:
            last_error = exc
            if attempt >= request_max_retries():
                break
            time.sleep(retry_sleep_seconds(attempt))
    if os.environ.get("RTM_AZURE_CHAT_EMPTY_FALLBACK_RESPONSES", "1") != "0":
        try:
            meta = call_azure_responses_with_metadata(prompt, model=model, reasoning_effort=reasoning_effort)
            meta["api"] = "responses_fallback"
            return meta
        except Exception as fallback_exc:
            raise RuntimeError(
                f"Azure chat call failed after retries: {last_error}; responses fallback failed: {fallback_exc}"
            ) from fallback_exc
    raise RuntimeError(f"Azure chat call failed after retries: {last_error}") from last_error


def call_anthropic(prompt: str, model: str | None = None) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    msg = client.messages.create(
        model=model or os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-6"),
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )
    parts = []
    for block in msg.content:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "\n".join(parts)


def call_deepseek(prompt: str, model: str | None = None) -> str:
    from openai import OpenAI
    api_key = os.environ.get("DASHSCOPE_API_KEY") or os.environ["DEEPSEEK_API_KEY"]
    client = OpenAI(
        api_key=api_key,
        base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
    )
    resp = client.chat.completions.create(
        model=model or os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content or ""


def extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start:end+1])
    raise ValueError("No JSON object found in LLM output")
