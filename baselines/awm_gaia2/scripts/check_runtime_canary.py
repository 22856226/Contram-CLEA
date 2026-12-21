#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Assert that a rendered run received AWM memory.")
    parser.add_argument("--scenario-dir", type=Path, required=True)
    args = parser.parse_args()
    selection_path = args.scenario_dir / "AWM_MEMORY_SELECTION.json"
    if not selection_path.is_file():
        raise SystemExit(f"missing {selection_path}")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    failures = []
    if selection.get("injected") is not True:
        failures.append("selection says injected=false")
    if selection.get("retrieval") != "none":
        failures.append("AWM primary condition must not retrieve top-k workflows")
    if selection.get("pre_tool") is not False or selection.get("jit") is not False:
        failures.append("AWM primary condition must not use pre-tool or JIT guidance")
    prompt_candidates = [
        args.scenario_dir / "AGENTS.md",
        args.scenario_dir / "agent_prompt.md",
        args.scenario_dir / "rendered_prompt.md",
    ]
    prompt_path = next((path for path in prompt_candidates if path.is_file()), None)
    if prompt_path:
        prompt = prompt_path.read_text(encoding="utf-8")
        if "## Agent Workflow Memory" not in prompt:
            failures.append(f"AWM marker missing from {prompt_path.name}")
    result = {"valid": not failures, "failures": failures, "selection": selection}
    print(json.dumps(result, indent=2, sort_keys=True))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
