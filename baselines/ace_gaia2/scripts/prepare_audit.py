#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


BASELINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BASELINE_ROOT.parents[1]
sys.path.insert(0, str(BASELINE_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "code" / "scripts"))

from ace_gaia2.io import stable_hash, utc_now, write_json, write_jsonl  # noqa: E402
from function_memory_utils import build_audit_record  # noqa: E402


def _read_index(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        rows.append(value)
    return rows


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build ACE input trajectories with the shared GAIA2 audit artifact parser."
    )
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--ability", required=True)
    parser.add_argument("--split", choices=("reference", "heldout"), default="reference")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expected-per-model",
        type=int,
        default=40,
        help="Set to 0 to disable the balanced-cell count check.",
    )
    args = parser.parse_args()

    index_path = args.index.resolve()
    selected = [
        row
        for row in _read_index(index_path)
        if row.get("available") is True
        and str(row.get("ability") or "").lower() == args.ability.lower()
        and str(row.get("split") or "") == args.split
        and str(row.get("model") or "") in set(args.models)
    ]
    selected.sort(key=lambda row: (str(row.get("scenario_id")), str(row.get("model"))))
    counts = Counter(str(row.get("model") or "") for row in selected)
    if not selected:
        raise SystemExit("No matching available trajectories were found.")
    if args.expected_per_model:
        mismatches = {
            model: counts.get(model, 0)
            for model in args.models
            if counts.get(model, 0) != args.expected_per_model
        }
        if mismatches:
            raise SystemExit(
                f"Balanced evidence check failed; expected {args.expected_per_model} per model: {mismatches}"
            )

    records: list[dict] = []
    seen: set[str] = set()
    for row in selected:
        model = str(row["model"])
        scenario_id = str(row["scenario_id"])
        scenario_dir = Path(str(row.get("target_path") or ""))
        if not scenario_dir.is_absolute():
            scenario_dir = REPO_ROOT / scenario_dir
        if not scenario_dir.is_dir():
            raise FileNotFoundError(f"trajectory directory does not exist: {scenario_dir}")
        trajectory_id = f"{scenario_id}::{model}::{args.split}"
        if trajectory_id in seen:
            raise ValueError(f"duplicate selected trajectory: {trajectory_id}")
        seen.add(trajectory_id)
        condition = f"ace_matched_evidence:{args.split}:{args.ability}:{model}"
        record = build_audit_record(scenario_dir, condition=condition, ability=args.ability)
        source_trajectory_id = record.get("trajectory_id")
        record["trajectory_id"] = trajectory_id
        record["model"] = model
        record["ability"] = args.ability
        record["capability"] = args.ability
        record["ace_provenance"] = {
            "split": args.split,
            "model": model,
            "scenario_id": scenario_id,
            "index_success": row.get("success"),
            "index_reward": row.get("reward"),
            "source_trajectory_id": source_trajectory_id,
            "source_directory": _relative(scenario_dir),
        }
        records.append(record)

    write_jsonl(args.output, records)
    report = {
        "schema_version": "ace_gaia2_audit_prepare_report_v1",
        "created_at": utc_now(),
        "ability": args.ability,
        "split": args.split,
        "models": list(args.models),
        "counts_by_model": dict(sorted(counts.items())),
        "trajectory_count": len(records),
        "scenario_count": len({str(row["scenario_id"]) for row in selected}),
        "index": _relative(index_path),
        "index_sha256": stable_hash(index_path.read_text(encoding="utf-8")),
        "output": _relative(args.output),
        "output_sha256": stable_hash(args.output.read_text(encoding="utf-8")),
        "normalizer": "code/scripts/function_memory_utils.py::build_audit_record",
        "cross_trajectory_contrast": False,
    }
    report_path = args.output.with_suffix(args.output.suffix + ".report.json")
    write_json(report_path, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
