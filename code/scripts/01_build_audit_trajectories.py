#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from function_memory_utils import build_audit_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", action="append", required=True, help="Trajectory root; can be supplied multiple times.")
    ap.add_argument("--output", required=True)
    ap.add_argument("--condition", default="audit_reference")
    args = ap.parse_args()

    roots = [Path(p) for p in args.input_root]
    records = build_audit_jsonl(roots, Path(args.output), condition=args.condition)
    print({"output": args.output, "trajectory_count": len(records)})


if __name__ == "__main__":
    main()

