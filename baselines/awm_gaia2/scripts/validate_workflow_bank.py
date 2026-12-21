#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


BASELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE_ROOT / "src"))

from awm_gaia2.io import write_json  # noqa: E402
from awm_gaia2.workflows import validate_workflow_bank  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an AWM workflow bank.")
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--source-examples", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    canaries = []
    if args.source_examples:
        for line in args.source_examples.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            canaries.append(str(row.get("scenario_id") or ""))
    report = validate_workflow_bank(
        args.bank.read_text(encoding="utf-8"), canaries=canaries
    )
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
