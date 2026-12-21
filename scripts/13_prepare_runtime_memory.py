#!/usr/bin/env python3
"""Assemble a mountable CONTRAMEM runtime-memory directory."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any


ABILITIES = ("execution", "search", "ambiguity", "adaptability", "time")


def read_card_ids(path: Path) -> set[str]:
    card_ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            card_id = str(value.get("card_id") or "")
            if card_id:
                card_ids.add(card_id)
    return card_ids


def runtime_policy(
    ability: str,
    *,
    pinned_card_ids: list[str],
    late_tick_card_id: str,
) -> dict[str, Any]:
    is_time = ability == "time"
    return {
        "task_start_memory_enabled": True,
        "pre_tool_memory_enabled": not is_time,
        "state_tool_memory_enabled": False,
        "dynamic_skill_memory_enabled": False,
        "pre_write_dynamic_skill_enabled": False,
        "state_triggered_dynamic_skill_enabled": False,
        "pre_tool_require_specific_signal": False,
        "pre_tool_hard_block_risky": False,
        "pinned_card_ids": pinned_card_ids if is_time else [],
        "late_tick_reinject_card_id": late_tick_card_id if is_time else "",
        "function_verb_intent_filter": is_time,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ability", choices=ABILITIES, required=True)
    parser.add_argument("--function-bank", required=True)
    parser.add_argument("--skill-bank", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--pin-card",
        action="append",
        default=[],
        help="Time-only universal Skill card ID; repeat at most twice",
    )
    parser.add_argument(
        "--late-tick-card",
        default="",
        help="Time-only Skill card ID to repeat near the final timer boundary",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    function_bank = Path(args.function_bank).expanduser().resolve()
    skill_bank = Path(args.skill_bank).expanduser().resolve()
    for path in (function_bank, skill_bank):
        if not path.is_file():
            raise SystemExit(f"Missing bank: {path}")

    if args.ability != "time" and (args.pin_card or args.late_tick_card):
        raise SystemExit("--pin-card and --late-tick-card are Time-only options")
    if len(args.pin_card) > 2:
        raise SystemExit("At most two universal Time cards may be pinned")

    skill_ids = read_card_ids(skill_bank)
    requested_ids = list(args.pin_card)
    if args.late_tick_card:
        requested_ids.append(args.late_tick_card)
    missing_ids = sorted(set(requested_ids) - skill_ids)
    if missing_ids:
        raise SystemExit(
            "Requested Time card IDs are absent from the Skill bank: "
            + ", ".join(missing_ids)
        )

    output_dir = Path(args.out).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise SystemExit(
            f"Output directory is not empty: {output_dir}. Use --overwrite."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(function_bank, output_dir / "function_memory_bank.jsonl")
    shutil.copy2(skill_bank, output_dir / "skill_memory_bank.jsonl")
    policy = runtime_policy(
        args.ability,
        pinned_card_ids=list(args.pin_card),
        late_tick_card_id=args.late_tick_card,
    )
    (output_dir / "runtime_policy.json").write_text(
        json.dumps(policy, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(output_dir)


if __name__ == "__main__":
    main()
