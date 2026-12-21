#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


BASELINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BASELINE_ROOT.parents[1]
sys.path.insert(0, str(BASELINE_ROOT / "src"))

from ace_gaia2.builder import ACEBuilder, BuildConfig  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build one ability-specific ACE playbook.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--ability", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-trajectories", type=int)
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        help="Hard per-build cost ceiling; the next call is blocked conservatively before it can cross this value.",
    )
    args = parser.parse_args()
    if args.resume and args.dry_run:
        parser.error("--resume and --dry-run are mutually exclusive")
    if args.max_trajectories is not None and args.max_trajectories < 1:
        parser.error("--max-trajectories must be positive")
    if args.max_cost_usd is not None and args.max_cost_usd <= 0:
        parser.error("--max-cost-usd must be positive")

    config = BuildConfig.from_json(args.config).with_cost_limit(args.max_cost_usd)
    builder = ACEBuilder(
        repo_root=REPO_ROOT,
        baseline_root=BASELINE_ROOT,
        config=config,
    )
    result = builder.run(
        input_path=args.input.resolve(),
        ability=args.ability,
        output_dir=args.output_dir.resolve(),
        resume=args.resume,
        dry_run=args.dry_run,
        max_trajectories=args.max_trajectories,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
