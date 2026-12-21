#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


BASELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE_ROOT / "src"))

from ace_gaia2.io import write_json, write_jsonl  # noqa: E402


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect one pass@1 GAIA2 ACE evaluation cell.")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--ability", required=True)
    parser.add_argument("--expected-count", type=int, default=40)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()

    rows: list[dict] = []
    seen: set[str] = set()
    for path in sorted(args.run_root.rglob("result.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            continue
        scenario_id = str(value.get("scenario_id") or path.parent.name)
        if scenario_id in seen:
            raise SystemExit(f"Duplicate result for scenario {scenario_id}: pass@1 cells must not be unioned")
        seen.add(scenario_id)
        success = value.get("success")
        if not isinstance(success, bool):
            success = float(value.get("reward") or 0.0) >= 1.0
        event_count = value.get("num_agent_events")
        if not isinstance(event_count, (int, float)):
            event_count = None
        rows.append(
            {
                "scenario_id": scenario_id,
                "ability": args.ability,
                "success": bool(success),
                "reward": value.get("reward"),
                "num_agent_events": event_count,
                "judged_in_container": value.get("judged_in_container"),
            }
        )
    rows.sort(key=lambda row: row["scenario_id"])
    if args.expected_count and len(rows) != args.expected_count:
        raise SystemExit(f"Expected {args.expected_count} unique results, found {len(rows)}")
    passes = sum(row["success"] for row in rows)
    event_values = [float(row["num_agent_events"]) for row in rows if row["num_agent_events"] is not None]
    pass_events = [
        float(row["num_agent_events"])
        for row in rows
        if row["success"] and row["num_agent_events"] is not None
    ]
    fail_events = [
        float(row["num_agent_events"])
        for row in rows
        if not row["success"] and row["num_agent_events"] is not None
    ]
    summary = {
        "schema_version": "ace_gaia2_eval_summary_v1",
        "condition": "ace_full_playbook_task_start",
        "ability": args.ability,
        "n": len(rows),
        "passes": passes,
        "failures": len(rows) - passes,
        "accuracy": passes / len(rows) if rows else math.nan,
        "avg_agent_events": _mean(event_values),
        "avg_agent_events_pass": _mean(pass_events),
        "avg_agent_events_fail": _mean(fail_events),
        "event_coverage": len(event_values),
    }
    write_jsonl(args.records, rows)
    write_json(args.summary, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
