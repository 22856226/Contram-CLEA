#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv


BASELINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BASELINE_ROOT.parents[1]
sys.path.insert(0, str(BASELINE_ROOT / "src"))

from ace_gaia2.io import render_template, stable_hash, write_json, write_text  # noqa: E402


def _toml_string(value: str) -> str:
    if any(char in value for char in ('"', "\n", "\r")):
        raise ValueError(f"value cannot be represented safely in this TOML template: {value!r}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a frozen GPT-5.5 ACE evaluation config.")
    parser.add_argument("--ability", required=True)
    parser.add_argument("--subset-manifest", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image", default="localhost/gaia2-oc:ace")
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument("--judge-model", default="gpt-5.5")
    parser.add_argument("--api-key-env", default="AZURE_OPENAI_API_KEY")
    parser.add_argument("--judge-api-key-env", default="AZURE_OPENAI_API_KEY")
    parser.add_argument("--base-url-env", default="AZURE_OPENAI_BASE_URL")
    parser.add_argument("--judge-base-url-env", default="AZURE_OPENAI_BASE_URL")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env", override=False)
    base_url = os.environ.get(args.base_url_env)
    judge_base_url = os.environ.get(args.judge_base_url_env)
    if not base_url or not judge_base_url:
        raise SystemExit(
            f"Missing endpoint environment variable(s): {args.base_url_env}, {args.judge_base_url_env}"
        )
    if args.timeout < 1 or args.concurrency < 1:
        parser.error("--timeout and --concurrency must be positive")

    subset = args.subset_manifest.resolve()
    runtime_root = args.runtime_root.resolve()
    runtime_ability_root = runtime_root / args.ability
    output_dir = args.output_dir.resolve()
    playbook = runtime_ability_root / "ace_playbook.txt"
    runtime_config = runtime_ability_root / "ace_runtime_config.json"
    if not subset.is_file():
        raise FileNotFoundError(subset)
    if not playbook.is_file() or not runtime_config.is_file():
        raise FileNotFoundError(
            f"runtime memory for ability={args.ability!r} is incomplete under {runtime_root}"
        )

    template = (BASELINE_ROOT / "configs" / "eval_gpt55.template.toml").read_text(encoding="utf-8")
    rendered = render_template(
        template,
        {
            "ABILITY": _toml_string(args.ability),
            "SUBSET_MANIFEST": _toml_string(str(subset)),
            "IMAGE": _toml_string(args.image),
            "MODEL": _toml_string(args.model),
            "API_KEY_ENV": _toml_string(args.api_key_env),
            "BASE_URL": _toml_string(base_url),
            "RUNTIME_ROOT": _toml_string(str(runtime_ability_root)),
            "JUDGE_MODEL": _toml_string(args.judge_model),
            "JUDGE_API_KEY_ENV": _toml_string(args.judge_api_key_env),
            "JUDGE_BASE_URL": _toml_string(judge_base_url),
            "TIMEOUT": str(args.timeout),
            "CONCURRENCY": str(args.concurrency),
            "OUTPUT_DIR": _toml_string(str(output_dir)),
        },
    )
    write_text(args.out, rendered)
    metadata = {
        "schema_version": "ace_gaia2_eval_config_v1",
        "ability": args.ability,
        "condition": "ace_full_playbook_task_start",
        "target_model": args.model,
        "target_reasoning": "off",
        "judge_model": args.judge_model,
        "timeout": args.timeout,
        "concurrency": args.concurrency,
        "pass_at": 1,
        "subset_manifest": str(subset),
        "subset_manifest_sha256": stable_hash(subset.read_text(encoding="utf-8")),
        "runtime_root": str(runtime_root),
        "mounted_runtime_root": str(runtime_ability_root),
        "container_runtime_root": "/opt/gaia2_memory",
        "playbook_sha256": stable_hash(playbook.read_text(encoding="utf-8")),
        "api_key_embedded": False,
        "api_key_env": args.api_key_env,
        "base_url_env": args.base_url_env,
    }
    write_json(args.out.with_suffix(args.out.suffix + ".metadata.json"), metadata)
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
