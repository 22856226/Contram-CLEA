#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from function_memory_utils import extract_function_observations, read_jsonl, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    records = read_jsonl(Path(args.audit))
    observations = extract_function_observations(records)
    count = write_jsonl(Path(args.output), observations)
    print({"output": args.output, "observation_count": count})


if __name__ == "__main__":
    main()

