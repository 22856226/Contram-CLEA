#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


BASELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE_ROOT / "src"))

from ace_gaia2.io import write_json  # noqa: E402
from ace_gaia2.validation import validate_playbook  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an ACE playbook before runtime use.")
    parser.add_argument("--playbook", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--token-budget", type=int, default=80000)
    args = parser.parse_args()

    report = validate_playbook(
        args.playbook.read_text(encoding="utf-8"),
        token_budget=args.token_budget,
    )
    write_json(args.report, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
