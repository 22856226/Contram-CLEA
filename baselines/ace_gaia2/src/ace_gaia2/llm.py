from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv


class LLMClient(Protocol):
    def generate(self, prompt: str) -> dict[str, Any]: ...


class MemoryBuilderCallError(RuntimeError):
    def __init__(self, message: str, *, response_attempts: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.response_attempts = response_attempts


def extract_json_object(text: str) -> dict[str, Any]:
    value = text.strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if lines and lines[0].strip().lower() in {"```", "```json"}:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        value = "\n".join(lines).strip()
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        start = value.find("{")
        end = value.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("LLM response contains no JSON object")
        parsed = json.loads(value[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON must be an object")
    return parsed


def _usage(response: Any) -> dict[str, Any]:
    raw = getattr(response, "usage", None)
    if raw is None:
        return {}
    if hasattr(raw, "model_dump"):
        return raw.model_dump()
    if isinstance(raw, dict):
        return raw
    return {}


@dataclass
class AzureOpenAIClient:
    model: str = "gpt-5.5"
    reasoning_effort: str = "high"
    api_mode: str = "chat"
    max_completion_tokens: int = 4096
    timeout_seconds: float = 900.0
    max_retries: int = 2
    prompt_cache_key: str | None = None
    prompt_cache_retention: str | None = None
    dotenv_path: Path | None = None

    def __post_init__(self) -> None:
        if self.dotenv_path:
            load_dotenv(self.dotenv_path, override=False)
        if self.api_mode not in {"chat", "responses"}:
            raise ValueError("api_mode must be chat or responses")
        if self.prompt_cache_retention not in {None, "in_memory", "24h"}:
            raise ValueError("prompt_cache_retention must be in_memory, 24h, or omitted")

    def _client(self):
        from openai import OpenAI

        key = os.environ.get("AZURE_OPENAI_API_KEY") or os.environ.get("AZURE_OPENAI_RUNTIME_KEY")
        base_url = os.environ.get("AZURE_OPENAI_BASE_URL")
        if not key or not base_url:
            raise RuntimeError("AZURE_OPENAI_API_KEY and AZURE_OPENAI_BASE_URL are required")
        return OpenAI(api_key=key, base_url=base_url)

    def _deployment(self) -> str:
        if self.model == "gpt-5.5":
            return os.environ.get("AZURE_GPT55_DEPLOYMENT") or self.model
        return self.model

    def generate(self, prompt: str) -> dict[str, Any]:
        client = self._client()
        last_error: Exception | None = None
        response_attempts: list[dict[str, Any]] = []
        for attempt in range(self.max_retries + 1):
            try:
                if self.api_mode == "responses":
                    cache_args: dict[str, Any] = {}
                    if self.prompt_cache_key:
                        cache_args["prompt_cache_key"] = self.prompt_cache_key
                    if self.prompt_cache_retention:
                        cache_args["prompt_cache_retention"] = self.prompt_cache_retention
                    response = client.with_options(
                        timeout=self.timeout_seconds,
                        max_retries=0,
                    ).responses.create(
                        model=self._deployment(),
                        input=prompt,
                        reasoning={"effort": self.reasoning_effort},
                        max_output_tokens=self.max_completion_tokens,
                        **cache_args,
                    )
                    text = response.output_text or ""
                else:
                    cache_args = {}
                    if self.prompt_cache_key:
                        cache_args["prompt_cache_key"] = self.prompt_cache_key
                    if self.prompt_cache_retention:
                        cache_args["prompt_cache_retention"] = self.prompt_cache_retention
                    response = client.with_options(
                        timeout=self.timeout_seconds,
                        max_retries=0,
                    ).chat.completions.create(
                        model=self._deployment(),
                        messages=[{"role": "user", "content": prompt}],
                        reasoning_effort=self.reasoning_effort,
                        max_completion_tokens=self.max_completion_tokens,
                        **cache_args,
                    )
                    text = response.choices[0].message.content or ""
                record = {"text": text, "usage": _usage(response), "api_mode": self.api_mode}
                if not text.strip():
                    response_attempts.append(record)
                    raise RuntimeError("model returned an empty response")
                if response_attempts:
                    record["prior_response_attempts"] = response_attempts
                return record
            except Exception as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(min(30.0, 3.0 * (attempt + 1)))
        raise MemoryBuilderCallError(
            f"memory-builder call failed after retries: {last_error}",
            response_attempts=response_attempts,
        ) from last_error


def client_from_config(config: dict[str, Any], repo_root: Path) -> LLMClient:
    provider = str(config.get("provider") or "azure_openai")
    if provider != "azure_openai":
        raise ValueError("the frozen primary baseline currently supports provider=azure_openai only")
    return AzureOpenAIClient(
        model=str(config.get("model") or "gpt-5.5"),
        reasoning_effort=str(config.get("reasoning_effort") or "high"),
        api_mode=str(config.get("api_mode") or "chat"),
        max_completion_tokens=int(config.get("max_completion_tokens") or 4096),
        timeout_seconds=float(config.get("timeout_seconds") or 900),
        max_retries=int(config.get("max_retries") or 2),
        prompt_cache_key=(
            str(config["prompt_cache_key"]) if config.get("prompt_cache_key") else None
        ),
        prompt_cache_retention=(
            str(config["prompt_cache_retention"])
            if config.get("prompt_cache_retention")
            else None
        ),
        dotenv_path=repo_root / ".env",
    )
