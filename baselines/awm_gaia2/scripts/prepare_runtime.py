#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


BASELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE_ROOT / "src"))

from awm_gaia2.runtime import prepare_runtime  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare full-library AWM runtime memory.")
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--ability", required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument(
        "--template",
        type=Path,
        default=BASELINE_ROOT / "prompts" / "runtime_workflow_block.md",
    )
    args = parser.parse_args()
    result = prepare_runtime(
        bank_path=args.bank.resolve(),
        template_path=args.template.resolve(),
        ability=args.ability.lower(),
        runtime_root=args.runtime_root.resolve(),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
