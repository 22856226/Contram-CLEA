#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from function_memory_utils import read_jsonl, write_jsonl, write_json
from skill_memory_utils import build_task_contrast_packets, estimated_tokens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-task-groups", type=int)
    ap.add_argument("--min-trajectories", type=int, default=2)
    ap.add_argument("--max-spans-per-trajectory", type=int, default=24)
    ap.add_argument("--manifest")
    args = ap.parse_args()

    records = read_jsonl(Path(args.audit))
    packets = build_task_contrast_packets(
        records,
        max_spans_per_trajectory=args.max_spans_per_trajectory,
        min_trajectories=args.min_trajectories,
        max_task_groups=args.max_task_groups,
    )
    count = write_jsonl(Path(args.output), packets)
    manifest = {
        "audit": args.audit,
        "output": args.output,
        "audit_trajectory_count": len(records),
        "packet_count": count,
        "min_trajectories": args.min_trajectories,
        "max_spans_per_trajectory": args.max_spans_per_trajectory,
        "max_task_groups": args.max_task_groups,
        "estimated_tokens_total": sum(estimated_tokens(p) for p in packets),
        "estimated_tokens_max_packet": max([estimated_tokens(p) for p in packets] or [0]),
    }
    if args.manifest:
        write_json(Path(args.manifest), manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
