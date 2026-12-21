#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path


BASELINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BASELINE_ROOT.parents[1]
GAIA2_ROOT = REPO_ROOT / "external" / "meta-agents-research-environments-main" / "gaia2-cli"
CLI_ROOT = GAIA2_ROOT / "cli"
SHARED = GAIA2_ROOT / "shared"


def _load_wrapper():
    wrapper_path = BASELINE_ROOT / "runtime" / "render_agent_prompt_awm_wrapper.py"
    spec = importlib.util.spec_from_file_location("awm_preview_wrapper", wrapper_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load AWM renderer wrapper")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description="Render one real GAIA2 scenario with AWM offline.")
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--template", type=Path, default=SHARED / "AGENTS_TEMPLATE.md")
    args = parser.parse_args()
    if str(CLI_ROOT) not in sys.path:
        sys.path.insert(0, str(CLI_ROOT))
    base = SHARED / "render_agent_prompt_ace_base.py"
    if not base.is_file():
        current = SHARED / "render_agent_prompt.py"
        if "AWM_GAIA2_RENDERER_WRAPPER_V1" in current.read_text(encoding="utf-8"):
            raise RuntimeError("active AWM wrapper has no independently loadable base")
        base = current
    os.environ["AWM_BASE_RENDERER_PATH"] = str(base)
    os.environ["AWM_WORKFLOW_DIR"] = str(args.runtime_root.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = args.output_dir / "AGENTS.md"
    wrapper = _load_wrapper()
    wrapper.render(
        str(args.scenario.resolve()),
        str(args.template.resolve()),
        output_prompt=str(prompt_path),
    )
    selection = json.loads(
        (args.output_dir / "AWM_MEMORY_SELECTION.json").read_text(encoding="utf-8")
    )
    prompt = prompt_path.read_text(encoding="utf-8")
    failures = []
    if selection.get("injected") is not True:
        failures.append("workflow bank was not injected")
    if selection.get("retrieval") != "none":
        failures.append("primary AWM preview unexpectedly used retrieval")
    if prompt.count("## Agent Workflow Memory") != 1:
        failures.append("rendered prompt does not contain exactly one AWM block")
    if "## ACE Evolving Playbook" in prompt:
        failures.append("ACE playbook contamination detected")
    result = {
        "valid": not failures,
        "failures": failures,
        "selection": selection,
        "rendered_prompt": str(prompt_path),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
