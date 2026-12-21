#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from rtm_gaia2.llm_clients import (
    call_anthropic,
    call_azure_chat,
    call_azure_responses,
    call_deepseek,
)


ROOT = Path(__file__).resolve().parents[1]


def has_env(name: str) -> bool:
    return bool(os.environ.get(name, "").strip())


def has_azure_auth() -> bool:
    return (
        has_env("AZURE_OPENAI_API_KEY")
        or has_env("AZURE_OPENAI_RUNTIME_KEY")
        or os.environ.get("AZURE_OPENAI_AUTH_MODE", "").strip().lower()
        in {"aad", "entra", "token", "azure_ad"}
    )


def check(name: str, fn) -> bool:
    print(f"Checking {name}...")
    try:
        text = fn()
    except Exception as exc:
        print(f"  FAIL: {type(exc).__name__}: {exc}")
        return False
    print(f"  OK: {text[:160].strip()}")
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--provider",
        choices=["azure", "azure-chat", "azure-responses", "claude", "deepseek", "all"],
        default="all",
    )
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    prompt = "Reply with exactly: key test ok"
    ok = True

    if args.provider in ("azure", "azure-responses", "all"):
        if has_azure_auth():
            ok &= check(
                "Azure OpenAI Responses",
                lambda: call_azure_responses(prompt),
            )
        else:
            print("Skipping Azure Responses: no Azure API key/runtime key/auth mode.")

    if args.provider in ("azure", "azure-chat", "all"):
        if has_azure_auth():
            ok &= check(
                "Azure OpenAI Chat Completions",
                lambda: call_azure_chat(prompt),
            )
        else:
            print("Skipping Azure Chat: no Azure API key/runtime key/auth mode.")

    if args.provider in ("claude", "all"):
        if has_env("ANTHROPIC_API_KEY"):
            ok &= check("Anthropic Claude", lambda: call_anthropic(prompt))
        else:
            print("Skipping Claude: ANTHROPIC_API_KEY is empty.")

    if args.provider in ("deepseek", "all"):
        if has_env("DASHSCOPE_API_KEY") or has_env("DEEPSEEK_API_KEY"):
            ok &= check("DeepSeek", lambda: call_deepseek(prompt))
        else:
            print("Skipping DeepSeek: DASHSCOPE_API_KEY / DEEPSEEK_API_KEY is empty.")

    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
