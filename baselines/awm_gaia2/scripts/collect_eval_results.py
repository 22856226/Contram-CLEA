#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


BASELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE_ROOT / "src"))

from awm_gaia2.io import write_json, write_jsonl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect one AWM GAIA2 evaluation cell.")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--ability", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", type=int, default=40)
    args = parser.parse_args()

    rows = []
    missing_selection = []
    for result_path in sorted(args.run_root.resolve().rglob("result.json")):
        value = json.loads(result_path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError(f"{result_path}: expected a JSON object")
        scenario_id = str(value.get("scenario_id") or result_path.parent.name)
        selection_path = result_path.parent / "AWM_MEMORY_SELECTION.json"
        selection = None
        if selection_path.is_file():
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
        else:
            missing_selection.append(scenario_id)
        rows.append(
            {
                "scenario_id": scenario_id,
                "ability": args.ability.lower(),
                "success": value.get("success") is True,
                "reward": value.get("reward"),
                "num_agent_events": value.get("num_agent_events"),
                "agent_response": value.get("agent_response"),
                "awm_injected": bool(selection and selection.get("injected") is True),
                "bank_sha256": selection.get("bank_sha256") if selection else None,
            }
        )
    ids = [row["scenario_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate scenario IDs found")
    if len(rows) != args.expected:
        raise ValueError(f"expected {args.expected} result files, found {len(rows)}")
    if missing_selection:
        raise ValueError(f"missing AWM selection audit for {len(missing_selection)} scenarios")
    if any(not row["awm_injected"] for row in rows):
        raise ValueError("one or more scenarios ran without AWM injection")
    hashes = {row["bank_sha256"] for row in rows}
    if len(hashes) != 1:
        raise ValueError(f"evaluation cell used multiple banks: {sorted(hashes)}")

    write_jsonl(args.output, rows)
    report = {
        "schema_version": "awm_gaia2_eval_summary_v1",
        "ability": args.ability.lower(),
        "scenario_count": len(rows),
        "passes": sum(row["success"] for row in rows),
        "accuracy": sum(row["success"] for row in rows) / len(rows),
        "avg_agent_events": sum(float(row["num_agent_events"] or 0) for row in rows)
        / len(rows),
        "bank_sha256": next(iter(hashes)),
        "pass_at": 1,
    }
    write_json(args.output.with_suffix(args.output.suffix + ".summary.json"), report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
