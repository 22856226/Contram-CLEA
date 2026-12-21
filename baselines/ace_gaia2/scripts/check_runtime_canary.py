#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType


BASELINE_ROOT = Path(__file__).resolve().parents[1]


def _load_wrapper() -> ModuleType:
    path = BASELINE_ROOT / "runtime" / "render_agent_prompt_ace_wrapper.py"
    spec = importlib.util.spec_from_file_location("ace_runtime_canary_wrapper", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load runtime wrapper: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _parse_case(value: str) -> tuple[str, Path]:
    ability, separator, path = value.partition("=")
    if not separator or not ability.strip() or not path.strip():
        raise argparse.ArgumentTypeError("--case must use ABILITY=/path/to/scenario.json")
    return ability.strip().lower(), Path(path).expanduser().resolve()


class _NoAbilityBase:
    @staticmethod
    def extract_ability_from_scenario(_scenario_path: str):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify ACE ability routing and task-start playbook injection without an API call."
    )
    parser.add_argument("--case", action="append", type=_parse_case, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    wrapper = _load_wrapper()
    runtime_root = args.runtime_root.expanduser().resolve()
    rows: list[dict] = []
    previous_root = os.environ.get("ACE_PLAYBOOK_DIR")
    os.environ["ACE_PLAYBOOK_DIR"] = str(runtime_root)
    try:
        for expected_ability, scenario_path in args.case:
            if not scenario_path.is_file():
                raise FileNotFoundError(scenario_path)
            resolved = wrapper.resolve_ability(_NoAbilityBase, str(scenario_path))
            if resolved != expected_ability:
                raise RuntimeError(
                    f"ability canary failed for {scenario_path}: expected {expected_ability}, got {resolved}"
                )
            ability, playbook_path, template_path = wrapper.resolve_playbook_files(
                _NoAbilityBase, str(scenario_path)
            )
            if ability != expected_ability or playbook_path is None or template_path is None:
                raise RuntimeError(
                    f"playbook canary failed for ability={expected_ability} under {runtime_root}"
                )
            block = wrapper.render_playbook_block(
                playbook_path.read_text(encoding="utf-8"),
                template_path.read_text(encoding="utf-8"),
            )
            rendered = wrapper.inject_playbook(
                "# Agent\n\n## Notifications\nNo notifications.\n",
                block,
            )
            if rendered.count("PLAYBOOK BEGIN") != 1:
                raise RuntimeError("rendered prompt does not contain exactly one PLAYBOOK BEGIN marker")
            rows.append(
                {
                    "expected_ability": expected_ability,
                    "resolved_ability": resolved,
                    "scenario": str(scenario_path),
                    "playbook": str(playbook_path),
                    "playbook_sha256": wrapper._hash(playbook_path.read_text(encoding="utf-8")),
                    "injected": True,
                    "marker_count": rendered.count("PLAYBOOK BEGIN"),
                }
            )
    finally:
        if previous_root is None:
            os.environ.pop("ACE_PLAYBOOK_DIR", None)
        else:
            os.environ["ACE_PLAYBOOK_DIR"] = previous_root

    report = {
        "schema_version": "ace_gaia2_runtime_canary_v1",
        "valid": True,
        "runtime_root": str(runtime_root),
        "cases": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
