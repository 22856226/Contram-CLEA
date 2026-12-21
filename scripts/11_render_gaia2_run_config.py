#!/usr/bin/env python3
"""Render a GAIA2 runner config without embedding API keys.

The generated TOML references key environment-variable names. Provider base
URLs and deployment names are read from the local environment or `.env`; the
output should remain local and is ignored by this repository.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


REPO_ROOT = Path(__file__).resolve().parents[1]
ABILITIES = ("execution", "search", "ambiguity", "adaptability", "time")
PROFILES: dict[str, dict[str, str]] = {
    "gpt55": {
        "provider": "openai-compat",
        "model_env": "AZURE_GPT55_DEPLOYMENT",
        "model_default": "gpt-5.5",
        "api_key_env": "AZURE_OPENAI_API_KEY",
        "base_url_env": "AZURE_OPENAI_BASE_URL",
        "thinking": "off",
    },
    "claude": {
        "provider": "anthropic",
        "model_env": "CLAUDE_MODEL",
        "model_default": "claude-sonnet-4-6",
        "api_key_env": "ANTHROPIC_API_KEY",
        "base_url_env": "",
        "thinking": "high",
    },
    "deepseek": {
        "provider": "openai-compat",
        "model_env": "DEEPSEEK_MODEL",
        "model_default": "deepseek-v4-pro",
        "api_key_env": "DASHSCOPE_API_KEY",
        "base_url_env": "DEEPSEEK_BASE_URL",
        "thinking": "off",
    },
}


def toml_string(value: Any) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def require_env(name: str, *, hint: str) -> str:
    value = str(os.environ.get(name) or "").strip()
    if not value:
        raise SystemExit(f"Missing {name}. {hint}")
    return value


def profile_config(name: str) -> dict[str, str]:
    profile = dict(PROFILES[name])
    profile["model"] = str(
        os.environ.get(profile["model_env"]) or profile["model_default"]
    ).strip()
    base_url_env = profile.get("base_url_env") or ""
    profile["base_url"] = (
        require_env(base_url_env, hint="Set it in .env or the shell.")
        if base_url_env
        else ""
    )
    if not os.environ.get(profile["api_key_env"]):
        raise SystemExit(
            f"Missing {profile['api_key_env']}. Set it in .env or the shell."
        )
    return profile


def render_actor(
    profile: dict[str, str], image: str, volumes: list[str]
) -> list[str]:
    lines = [
        "[agent]",
        f"image = {toml_string(image)}",
        f"provider = {toml_string(profile['provider'])}",
        f"model = {toml_string(profile['model'])}",
        f"api_key_env = {toml_string(profile['api_key_env'])}",
    ]
    if profile.get("base_url"):
        lines.append(f"base_url = {toml_string(profile['base_url'])}")
    lines.extend(
        [
            f"thinking = {toml_string(profile['thinking'])}",
            "volumes = ["
            + ", ".join(toml_string(volume) for volume in volumes)
            + "]",
            "",
        ]
    )
    return lines


def render_judge() -> list[str]:
    model = str(
        os.environ.get("AZURE_GPT55_DEPLOYMENT") or "gpt-5.5"
    ).strip()
    base_url = require_env(
        "AZURE_OPENAI_BASE_URL",
        hint="The released evaluation protocol uses the GPT-5.5 judge.",
    )
    if not os.environ.get("AZURE_OPENAI_API_KEY"):
        raise SystemExit(
            "Missing AZURE_OPENAI_API_KEY for the released GPT-5.5 judge."
        )
    return [
        "[judge]",
        'provider = "openai"',
        f"model = {toml_string(model)}",
        'api_key_env = "AZURE_OPENAI_API_KEY"',
        f"base_url = {toml_string(base_url)}",
        "",
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True)
    parser.add_argument("--ability", choices=ABILITIES, required=True)
    parser.add_argument(
        "--condition",
        choices=("no-memory", "memory"),
        required=True,
    )
    parser.add_argument(
        "--subset-manifest",
        required=True,
        help="Balanced reference or held-out scenario manifest",
    )
    parser.add_argument("--memory-dir", help="Runtime memory directory")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config-out", required=True)
    parser.add_argument("--image", help="Override the default runtime image")
    parser.add_argument("--timeout", type=int, help="300 normally; 900 for Time")
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    manifest = Path(args.subset_manifest).expanduser().resolve()
    if not manifest.is_file():
        raise SystemExit(f"Subset manifest does not exist: {manifest}")

    volumes: list[str] = []
    if args.condition == "memory":
        if not args.memory_dir:
            raise SystemExit("--condition memory requires --memory-dir")
        memory_dir = Path(args.memory_dir).expanduser().resolve()
        if not memory_dir.is_dir():
            raise SystemExit(f"Memory directory does not exist: {memory_dir}")
        volumes.append(f"{memory_dir}:/opt/gaia2_memory:ro")
    elif args.memory_dir:
        raise SystemExit("Do not pass --memory-dir for the no-memory condition.")

    is_time = args.ability == "time"
    image = args.image or (
        "localhost/gaia2-oc:contramem-time"
        if is_time
        else "localhost/gaia2-oc:contramem-standard"
    )
    timeout = args.timeout or (900 if is_time else 300)
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be positive")

    actor = profile_config(args.profile)
    output_dir = Path(args.output_dir).expanduser().resolve()
    config_out = Path(args.config_out).expanduser().resolve()

    lines = [
        "[target]",
        'dataset = "meta-agents-research-environments/gaia2-cli"',
        f"splits = [{toml_string(args.ability)}]",
        f"subset_manifest = {toml_string(manifest)}",
        "",
        *render_actor(actor, image, volumes),
        *render_judge(),
        "[run]",
        f"timeout = {timeout}",
        "health_timeout = 180",
        f"concurrency = {args.concurrency}",
        "pass_at = 1",
        f"output_dir = {toml_string(output_dir)}",
        'log_level = "INFO"',
        "",
    ]
    config_out.parent.mkdir(parents=True, exist_ok=True)
    config_out.write_text("\n".join(lines), encoding="utf-8")
    print(config_out)


if __name__ == "__main__":
    main()
