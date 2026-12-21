#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


BASELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE_ROOT / "src"))

from awm_gaia2.io import read_json, stable_hash, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the frozen AWM method boundary.")
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--ability")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    failures = []
    checks = {}

    snapshot = read_json(
        BASELINE_ROOT
        / "third_party"
        / "agent-workflow-memory"
        / "UPSTREAM_SNAPSHOT.json"
    )
    for name, expected in snapshot["files"].items():
        path = BASELINE_ROOT / "third_party" / "agent-workflow-memory" / name
        observed = stable_hash(path.read_text(encoding="utf-8")) if path.is_file() else None
        checks[f"upstream_hash:{name}"] = observed == expected
        if observed != expected:
            failures.append(f"upstream prompt snapshot hash mismatch: {name}")

    instruction = (BASELINE_ROOT / "prompts" / "gaia2_instruction.txt").read_text(
        encoding="utf-8"
    ).lower()
    for phrase in (
        "common workflows",
        "repetitive subsets",
        "commonly reused sub-routine",
        "do not generate similar or overlapping workflows",
        "at least two steps",
        "descriptive variable names",
        "keep invariant elements",
    ):
        checks[f"adapted_instruction:{phrase}"] = phrase in instruction
        if phrase not in instruction:
            failures.append(f"adapted instruction lost upstream constraint: {phrase}")

    runtime_template = (
        BASELINE_ROOT / "prompts" / "runtime_workflow_block.md"
    ).read_text(encoding="utf-8")
    checks["runtime_template_one_marker"] = runtime_template.count("{{workflows}}") == 1
    if not checks["runtime_template_one_marker"]:
        failures.append("runtime template must contain exactly one workflow marker")
    for prohibited in ("bm25", "top-k", "function card", "curator", "pre-tool", "jit"):
        checks[f"runtime_absent:{prohibited}"] = prohibited not in runtime_template.lower()
        if not checks[f"runtime_absent:{prohibited}"]:
            failures.append(f"runtime template contains non-AWM mechanism: {prohibited}")

    if args.build_dir:
        source = read_json(args.build_dir / "source_summary.json")
        for key, expected in (
            ("cross_model_contrast", False),
            ("success_only", True),
            ("failures_used", False),
            ("verifier_feedback_used", False),
            ("curator_used", False),
            ("function_cards_used", False),
        ):
            checks[f"build:{key}"] = source.get(key) is expected
            if source.get(key) is not expected:
                failures.append(f"build source boundary mismatch: {key}")

    if args.runtime_root and args.ability:
        config = read_json(
            args.runtime_root / args.ability / "awm_runtime_config.json"
        )
        expected_values = {
            "delivery": "full_ability_library_at_task_start",
            "retrieval": "none",
            "function_cards": False,
            "pre_tool": False,
            "jit": False,
            "dynamic_reinjection": False,
        }
        for key, expected in expected_values.items():
            checks[f"runtime:{key}"] = config.get(key) == expected
            if config.get(key) != expected:
                failures.append(f"runtime boundary mismatch: {key}")

    report = {
        "schema_version": "awm_gaia2_fidelity_report_v1",
        "valid": not failures,
        "failures": failures,
        "checks": checks,
        "upstream_commit": snapshot["commit"],
    }
    if args.report:
        write_json(args.report, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
