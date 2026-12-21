#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract one frozen GAIA2 ability split.")
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--ability", required=True)
    parser.add_argument("--partition", choices=("reference", "heldout"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=40)
    args = parser.parse_args()
    data = json.loads(args.split_file.read_text(encoding="utf-8"))
    abilities = data.get("abilities") if isinstance(data, dict) else None
    if not isinstance(abilities, dict) or args.ability not in abilities:
        raise SystemExit(f"ability {args.ability!r} is absent from {args.split_file}")
    ids = abilities[args.ability].get(args.partition)
    if not isinstance(ids, list) or not all(isinstance(value, str) for value in ids):
        raise SystemExit("split IDs must be a list of strings")
    if len(ids) != len(set(ids)):
        raise SystemExit("split contains duplicate scenario IDs")
    if args.expected_count and len(ids) != args.expected_count:
        raise SystemExit(f"expected {args.expected_count} IDs, found {len(ids)}")
    output = {"splits": {args.ability: ids}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"ability": args.ability, "partition": args.partition, "count": len(ids)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
