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

from awm_gaia2.io import stable_hash, write_json, write_text  # noqa: E402


def _safe(value: str) -> str:
    if any(char in value for char in ('"', "\n", "\r")):
        raise ValueError(f"unsafe TOML template value: {value!r}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a frozen GPT-5.5 AWM eval config.")
    parser.add_argument("--ability", required=True)
    parser.add_argument("--subset-manifest", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image", default="localhost/gaia2-oc:awm")
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument("--judge-model", default="gpt-5.5")
    parser.add_argument("--api-key-env", default="AZURE_OPENAI_API_KEY")
    parser.add_argument("--judge-api-key-env", default="AZURE_OPENAI_API_KEY")
    parser.add_argument("--base-url-env", default="AZURE_OPENAI_BASE_URL")
    parser.add_argument("--judge-base-url-env", default="AZURE_OPENAI_BASE_URL")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()
    if args.timeout < 1 or args.concurrency < 1:
        parser.error("--timeout and --concurrency must be positive")

    load_dotenv(REPO_ROOT / ".env", override=False)
    base_url = os.environ.get(args.base_url_env)
    judge_base_url = os.environ.get(args.judge_base_url_env)
    if not base_url or not judge_base_url:
        raise SystemExit("configured endpoint environment variables are missing")
    ability_root = args.runtime_root.resolve() / args.ability.lower()
    bank = ability_root / "awm_workflows.txt"
    runtime_config = ability_root / "awm_runtime_config.json"
    if not bank.is_file() or not runtime_config.is_file():
        raise FileNotFoundError(f"incomplete AWM runtime under {ability_root}")
    subset = args.subset_manifest.resolve()
    if not subset.is_file():
        raise FileNotFoundError(subset)

    replacements = {
        "ABILITY": _safe(args.ability.lower()),
        "SUBSET_MANIFEST": _safe(str(subset)),
        "IMAGE": _safe(args.image),
        "MODEL": _safe(args.model),
        "API_KEY_ENV": _safe(args.api_key_env),
        "BASE_URL": _safe(base_url),
        "RUNTIME_ROOT": _safe(str(ability_root)),
        "JUDGE_MODEL": _safe(args.judge_model),
        "JUDGE_API_KEY_ENV": _safe(args.judge_api_key_env),
        "JUDGE_BASE_URL": _safe(judge_base_url),
        "TIMEOUT": str(args.timeout),
        "CONCURRENCY": str(args.concurrency),
        "OUTPUT_DIR": _safe(str(args.output_dir.resolve())),
    }
    template = (BASELINE_ROOT / "configs" / "eval_gpt55.template.toml").read_text(
        encoding="utf-8"
    )
    rendered = template
    for key, value in replacements.items():
        marker = "{{" + key + "}}"
        if rendered.count(marker) != 1:
            raise ValueError(f"template marker count for {marker} is not one")
        rendered = rendered.replace(marker, value)
    write_text(args.out, rendered)
    metadata = {
        "schema_version": "awm_gaia2_eval_config_v1",
        "ability": args.ability.lower(),
        "condition": "awm_full_library_task_start",
        "target_model": args.model,
        "target_reasoning": "off",
        "judge_model": args.judge_model,
        "timeout": args.timeout,
        "concurrency": args.concurrency,
        "pass_at": 1,
        "subset_manifest": str(subset),
        "subset_manifest_sha256": stable_hash(subset.read_text(encoding="utf-8")),
        "runtime_ability_root": str(ability_root),
        "container_runtime_root": "/opt/gaia2_memory",
        "bank_sha256": stable_hash(bank.read_text(encoding="utf-8")),
        "retrieval": "none",
        "api_key_embedded": False,
    }
    write_json(args.out.with_suffix(args.out.suffix + ".metadata.json"), metadata)
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
