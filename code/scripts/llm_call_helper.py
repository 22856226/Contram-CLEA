#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one GPT-5.5 memory-builder call from stdin.")
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--mode", choices=["chat", "responses"], default=os.environ.get("RTM_GPT55_CALL_MODE", "chat"))
    parser.add_argument("--output-json", action="store_true")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    prompt = sys.stdin.read()
    if not prompt.strip():
        raise SystemExit("empty prompt")
    if args.model != "gpt-5.5" or args.reasoning_effort not in {"high", "medium"}:
        raise SystemExit("memory builder is restricted to --model gpt-5.5 --reasoning-effort high|medium")

    from rtm_gaia2.llm_clients import call_azure_chat_with_metadata, call_azure_responses_with_metadata

    if args.mode == "responses":
        meta = call_azure_responses_with_metadata(prompt, model=args.model, reasoning_effort=args.reasoning_effort)
    else:
        meta = call_azure_chat_with_metadata(prompt, model=args.model, reasoning_effort=args.reasoning_effort)
    text = str(meta.get("text") or "")
    if not text.strip():
        raise SystemExit("empty model output")
    if args.output_json:
        import json

        sys.stdout.write(json.dumps(meta, ensure_ascii=False))
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
