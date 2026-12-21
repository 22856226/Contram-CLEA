#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


BASELINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BASELINE_ROOT.parents[1]
sys.path.insert(0, str(BASELINE_ROOT / "src"))

from awm_gaia2.io import stable_hash, utc_now, write_json, write_jsonl  # noqa: E402
from awm_gaia2.trajectory import prepare_success_examples  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare success-only GAIA2 trajectories for offline AWM induction."
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=REPO_ROOT / "data" / "awm_no_memory_raw_sanitized",
    )
    parser.add_argument("--ability", required=True)
    parser.add_argument("--split", default="reference", choices=("reference", "heldout"))
    parser.add_argument("--models", nargs="+", default=["GPT55", "Claude", "deepseek"])
    parser.add_argument("--expected-per-model", type=int, default=40)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.expected_per_model < 0:
        parser.error("--expected-per-model cannot be negative")
    examples, report = prepare_success_examples(
        repo_root=REPO_ROOT,
        raw_root=args.raw_root.resolve(),
        ability=args.ability.lower(),
        split=args.split,
        source_models=args.models,
        expected_per_model=args.expected_per_model,
        seed=args.seed,
    )
    write_jsonl(args.output, examples)
    report.update(
        {
            "created_at": utc_now(),
            "output": str(args.output.resolve()),
            "output_sha256": stable_hash(args.output.read_text(encoding="utf-8")),
            "normalizer": "code/scripts/function_memory_utils.py::build_audit_record",
        }
    )
    report_path = args.output.with_suffix(args.output.suffix + ".report.json")
    write_json(report_path, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
