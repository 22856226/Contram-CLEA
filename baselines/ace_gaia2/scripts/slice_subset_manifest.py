#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Slice one frozen GAIA2 subset manifest.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--ability", required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.offset < 0 or args.limit < 1:
        parser.error("--offset must be non-negative and --limit must be positive")
    value = json.loads(args.input.read_text(encoding="utf-8"))
    splits = value.get("splits") if isinstance(value, dict) else None
    ids = splits.get(args.ability) if isinstance(splits, dict) else None
    if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
        raise SystemExit(f"Ability {args.ability!r} is absent or malformed in {args.input}")
    if len(ids) != len(set(ids)):
        raise SystemExit("Input manifest contains duplicate scenario IDs")
    selected = ids[args.offset : args.offset + args.limit]
    if len(selected) != args.limit:
        raise SystemExit(
            f"Requested {args.limit} IDs at offset {args.offset}, but only {len(selected)} are available"
        )

    output = {
        "splits": {args.ability: selected},
        "slice": {
            "source": str(args.input.resolve()),
            "offset": args.offset,
            "limit": args.limit,
            "source_count": len(ids),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "ability": args.ability,
                "offset": args.offset,
                "count": len(selected),
                "source_count": len(ids),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
