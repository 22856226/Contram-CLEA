#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


BASELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE_ROOT / "src"))

from awm_gaia2.audit import materialize_selection  # noqa: E402
from awm_gaia2.io import write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify AWM injection from raw LLM traces and materialize host audits."
    )
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--ability", required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--expected", type=int)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    result_paths = sorted(args.run_root.resolve().rglob("result.json"))
    if args.expected is not None and len(result_paths) != args.expected:
        raise SystemExit(
            f"expected {args.expected} completed scenarios, found {len(result_paths)}"
        )
    if not result_paths:
        raise SystemExit("no completed scenario results found")
    ability_root = args.runtime_root.resolve() / args.ability.lower()
    selections = [
        materialize_selection(result_path.parent, ability_root)
        for result_path in result_paths
    ]
    hashes = {selection["bank_sha256"] for selection in selections}
    report = {
        "schema_version": "awm_gaia2_trace_audit_report_v1",
        "ability": args.ability.lower(),
        "scenario_count": len(selections),
        "valid": len(hashes) == 1,
        "bank_sha256": next(iter(hashes)) if len(hashes) == 1 else None,
        "audit_source": "first_llm_request_system_prompt",
        "retrieval": "none",
        "pre_tool": False,
        "jit": False,
    }
    if not report["valid"]:
        raise SystemExit(f"mixed workflow banks observed: {sorted(hashes)}")
    if args.report:
        write_json(args.report, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
