from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv


def _usage(response: Any) -> dict[str, Any]:
    raw = getattr(response, "usage", None)
    if raw is None:
        return {}
    if hasattr(raw, "model_dump"):
        return raw.model_dump()
    return raw if isinstance(raw, dict) else {}


@dataclass
class AzureOpenAIClient:
    model: str = "gpt-5.5"
    reasoning_effort: str = "high"
    api_mode: str = "chat"
    max_completion_tokens: int = 16384
    timeout_seconds: float = 900.0
    max_retries: int = 2
    prompt_cache_key: Optional[str] = None
    prompt_cache_retention: Optional[str] = None
    dotenv_path: Optional[Path] = None

    def __post_init__(self) -> None:
        if self.dotenv_path:
            load_dotenv(self.dotenv_path, override=False)
        if self.api_mode not in {"chat", "responses"}:
            raise ValueError("api_mode must be chat or responses")

    def _client(self):
        from openai import OpenAI

        key = os.environ.get("AZURE_OPENAI_API_KEY") or os.environ.get(
            "AZURE_OPENAI_RUNTIME_KEY"
        )
        base_url = os.environ.get("AZURE_OPENAI_BASE_URL")
        if not key or not base_url:
            raise RuntimeError(
                "AZURE_OPENAI_API_KEY and AZURE_OPENAI_BASE_URL are required"
            )
        return OpenAI(api_key=key, base_url=base_url)

    def _deployment(self) -> str:
        if self.model == "gpt-5.5":
            return os.environ.get("AZURE_GPT55_DEPLOYMENT") or self.model
        return self.model

    def generate(self, prompt: str) -> dict[str, Any]:
        client = self._client()
        last_error: Optional[Exception] = None
        empty_attempts: list[dict[str, Any]] = []
        for attempt in range(self.max_retries + 1):
            try:
                cache_args: dict[str, Any] = {}
                if self.prompt_cache_key:
                    cache_args["prompt_cache_key"] = self.prompt_cache_key
                if self.prompt_cache_retention:
                    cache_args["prompt_cache_retention"] = self.prompt_cache_retention
                if self.api_mode == "responses":
                    response = client.with_options(
                        timeout=self.timeout_seconds, max_retries=0
                    ).responses.create(
                        model=self._deployment(),
                        input=prompt,
                        reasoning={"effort": self.reasoning_effort},
                        max_output_tokens=self.max_completion_tokens,
                        **cache_args,
                    )
                    text = response.output_text or ""
                else:
                    response = client.with_options(
                        timeout=self.timeout_seconds, max_retries=0
                    ).chat.completions.create(
                        model=self._deployment(),
                        messages=[{"role": "user", "content": prompt}],
                        reasoning_effort=self.reasoning_effort,
                        max_completion_tokens=self.max_completion_tokens,
                        **cache_args,
                    )
                    text = response.choices[0].message.content or ""
                record = {
                    "text": text,
                    "usage": _usage(response),
                    "api_mode": self.api_mode,
                    "model": self.model,
                }
                if not text.strip():
                    empty_attempts.append(record)
                    raise RuntimeError("model returned an empty response")
                if empty_attempts:
                    record["prior_empty_attempts"] = empty_attempts
                return record
            except Exception as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(min(30.0, 3.0 * (attempt + 1)))
        raise RuntimeError(f"AWM builder call failed after retries: {last_error}") from last_error


def client_from_config(config: dict[str, Any], repo_root: Path) -> AzureOpenAIClient:
    provider = str(config.get("provider") or "azure_openai")
    if provider != "azure_openai":
        raise ValueError("the frozen AWM builder supports provider=azure_openai")
    return AzureOpenAIClient(
        model=str(config.get("model") or "gpt-5.5"),
        reasoning_effort=str(config.get("reasoning_effort") or "high"),
        api_mode=str(config.get("api_mode") or "chat"),
        max_completion_tokens=int(config.get("max_completion_tokens") or 16384),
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
