#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


BASELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE_ROOT / "src"))

from ace_gaia2.runtime import prepare_runtime_memory  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a full-playbook ACE runtime mount.")
    parser.add_argument("--ability", required=True)
    parser.add_argument("--playbook", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--token-budget", type=int, default=80000)
    parser.add_argument("--allow-invalid", action="store_true")
    args = parser.parse_args()

    config = prepare_runtime_memory(
        ability=args.ability,
        playbook_path=args.playbook.resolve(),
        runtime_root=args.runtime_root.resolve(),
        runtime_template_path=BASELINE_ROOT / "prompts" / "runtime_playbook_block.md",
        token_budget=args.token_budget,
        allow_invalid=args.allow_invalid,
    )
    print(json.dumps(config, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
