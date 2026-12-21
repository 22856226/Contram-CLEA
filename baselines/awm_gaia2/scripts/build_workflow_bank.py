#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


BASELINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BASELINE_ROOT.parents[1]
sys.path.insert(0, str(BASELINE_ROOT / "src"))

from awm_gaia2.builder import BuildConfig, run_build  # noqa: E402
from awm_gaia2.io import read_jsonl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build one ability-specific offline AWM bank.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--ability", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-cost-usd", type=float)
    parser.add_argument(
        "--reuse-builder-response",
        type=Path,
        help="Revalidate a saved response without making another model call.",
    )
    args = parser.parse_args()
    if args.max_cost_usd is not None and args.max_cost_usd <= 0:
        parser.error("--max-cost-usd must be positive")
    if args.dry_run and args.reuse_builder_response is not None:
        parser.error("--dry-run and --reuse-builder-response are mutually exclusive")

    config = BuildConfig.from_json(args.config.resolve())
    examples = read_jsonl(args.input.resolve())
    if any(str(row.get("ability") or "").lower() != args.ability.lower() for row in examples):
        raise ValueError("input contains an ability mismatch")
    if any(str(row.get("split") or "") != config.source_split for row in examples):
        raise ValueError("input split does not match build config")
    observed_models = {str(row.get("source_model") or "") for row in examples}
    if observed_models != set(config.source_models):
        raise ValueError(
            f"input source-model set mismatch: observed={sorted(observed_models)}, "
            f"configured={sorted(config.source_models)}"
        )
    report = run_build(
        repo_root=REPO_ROOT,
        baseline_root=BASELINE_ROOT,
        config=config,
        ability=args.ability.lower(),
        examples=examples,
        output_dir=args.output_dir.resolve(),
        dry_run=args.dry_run,
        max_cost_usd=args.max_cost_usd,
        reuse_builder_response=(
            args.reuse_builder_response.resolve()
            if args.reuse_builder_response is not None
            else None
        ),
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
