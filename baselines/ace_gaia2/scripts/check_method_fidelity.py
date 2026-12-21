#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


BASELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE_ROOT / "src"))

from ace_gaia2.io import read_json, read_jsonl, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a completed ACE build/runtime pair.")
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--ability", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    manifest = read_json(args.build_dir / "build_manifest.json")
    operations = read_jsonl(args.build_dir / "operations.jsonl")
    runtime = read_json(args.runtime_root / args.ability / "ace_runtime_config.json")
    errors: list[str] = []
    if manifest.get("num_epochs") != 1:
        errors.append(
            f"build manifest must freeze num_epochs=1, found {manifest.get('num_epochs')!r}"
        )
    config = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
    if config.get("num_epochs") != 1:
        errors.append(
            f"build config must freeze num_epochs=1, found {config.get('num_epochs')!r}"
        )
    if manifest.get("cross_trajectory_packet") is not False:
        errors.append("build manifest does not explicitly disable cross-trajectory packets")
    if manifest.get("runtime_retrieval") != "none":
        errors.append("build manifest enables runtime retrieval")
    if manifest.get("runtime_injection") != "complete_playbook_at_task_start":
        errors.append("build manifest does not declare complete task-start playbook injection")
    for row in operations:
        if row.get("operation") not in {"ADD", "NOOP"}:
            errors.append(f"unsupported operation in sequence {row.get('sequence')}: {row.get('operation')}")
        for operation in row.get("applied_operations") or []:
            if operation.get("type") != "ADD":
                errors.append(f"non-ADD applied operation in sequence {row.get('sequence')}")
    expected_runtime = {
        "injection": "complete_playbook_at_task_start",
        "retrieval": "none",
        "pre_tool": False,
        "jit": False,
        "dynamic_reinjection": False,
    }
    for key, expected in expected_runtime.items():
        if runtime.get(key) != expected:
            errors.append(f"runtime field {key!r}: expected {expected!r}, found {runtime.get(key)!r}")

    ability_root = args.runtime_root / args.ability
    forbidden_runtime_files = {
        "skill_memory_bank.jsonl",
        "runtime_skill_view_active.jsonl",
        "skill_index.jsonl",
        "function_memory_bank.jsonl",
        "raw_compact_trajectory_bank.jsonl",
    }
    present = sorted(name for name in forbidden_runtime_files if (ability_root / name).exists())
    if present:
        errors.append(f"CONTRAMEM/raw-retrieval runtime files present: {present}")
    report = {
        "valid": not errors,
        "errors": errors,
        "trajectory_updates": len(operations),
        "add_rows": sum(row.get("operation") == "ADD" for row in operations),
        "noop_rows": sum(row.get("operation") == "NOOP" for row in operations),
        "applied_additions": sum(len(row.get("applied_operations") or []) for row in operations),
        "profile": manifest.get("profile"),
        "feedback_mode": manifest.get("feedback_mode"),
        "ability": args.ability,
    }
    write_json(args.report, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
