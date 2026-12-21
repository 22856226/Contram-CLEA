#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from function_memory_utils import read_json, read_jsonl, write_json, write_jsonl
from skill_memory_utils import render_runtime_view


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill-bank", required=True)
    ap.add_argument("--output", required=True, help="Default active-only runtime view output.")
    ap.add_argument("--candidate-output", help="Optional candidate-only runtime view output.")
    ap.add_argument("--with-candidates-output", help="Optional active+candidate runtime view output.")
    ap.add_argument("--include-candidate", action="store_true")
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--max-prompt-chars", type=int, default=600)
    ap.add_argument("--report")
    args = ap.parse_args()

    cards = read_jsonl(Path(args.skill_bank))
    runtime = render_runtime_view(cards, include_candidate=args.include_candidate)
    runtime = [row for row in runtime if len(str(row.get("runtime_prompt_view") or "")) <= args.max_prompt_chars]
    if args.top_k:
        runtime = runtime[: args.top_k]
    write_jsonl(Path(args.output), runtime)
    candidate_rows = [card for card in cards if card.get("status") == "candidate"]
    if args.candidate_output:
        write_jsonl(Path(args.candidate_output), render_runtime_view(candidate_rows, include_candidate=True))
    with_candidates = []
    if args.with_candidates_output:
        with_candidates = render_runtime_view(cards, include_candidate=True)
        with_candidates = [row for row in with_candidates if len(str(row.get("runtime_prompt_view") or "")) <= args.max_prompt_chars]
        if args.top_k:
            with_candidates = with_candidates[: args.top_k]
        write_jsonl(Path(args.with_candidates_output), with_candidates)
    summary = {
        "runtime_cards": len(runtime),
        "include_candidate": args.include_candidate,
        "candidate_cards_in_default": bool(args.include_candidate),
        "candidate_output_cards": len(candidate_rows) if args.candidate_output else None,
        "with_candidates_cards": len(with_candidates) if args.with_candidates_output else None,
        "top_k": args.top_k,
        "max_prompt_chars": args.max_prompt_chars,
    }
    if args.report:
        write_json(Path(args.report), summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
