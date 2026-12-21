#!/usr/bin/env python3
"""Run the optional one-time consolidation sweep for a Time Skill bank.

The normal Curator edits one Reflector delta against a small retrieved
neighborhood. This sweep gives it a bounded, merge-only view of clusters that
may express the same temporal discipline with different app vocabulary.

The default mode is read-only: it prints candidate clusters without model
calls or file writes. Use --apply with an explicit --out path to build a
consolidated bank.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import re
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_ROOT = REPO_ROOT / "code" / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from skill_memory_utils import (  # noqa: E402
    runtime_card_validation_errors,
    skill_retrieval_text,
)


APP_NOUNS = {
    "email",
    "emails",
    "inbox",
    "sender",
    "recipient",
    "recipients",
    "subject",
    "message",
    "messages",
    "messaging",
    "conversation",
    "conversations",
    "chat",
    "chats",
    "group",
    "purchase",
    "purchases",
    "checkout",
    "cart",
    "shopping",
    "product",
    "products",
    "order",
    "item",
    "items",
    "price",
    "calendar",
    "event",
    "events",
    "meeting",
    "meetings",
    "attendee",
    "attendees",
    "schedule",
    "cab",
    "ride",
    "rides",
    "apartment",
    "apartments",
    "property",
    "properties",
    "listing",
    "saved",
    "contact",
    "contacts",
}
STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "for",
    "is",
    "are",
    "with",
    "that",
    "this",
    "be",
    "if",
    "when",
    "task",
    "agent",
    "one",
    "each",
    "before",
    "after",
    "until",
}


def load_skill_builder() -> Any:
    path = SCRIPTS_ROOT / "07_build_skill_memory_bank.py"
    spec = importlib.util.spec_from_file_location("contramem_skill_builder", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load Skill builder from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(value)
    return rows


def stripped_tokens(card: dict[str, Any]) -> set[str]:
    words = re.findall(r"[a-z_]+", skill_retrieval_text(card).lower())
    return {
        word
        for word in words
        if len(word) > 2 and word not in STOPWORDS and word not in APP_NOUNS
    }


def cluster_cards(cards: list[dict[str, Any]], threshold: float) -> list[list[int]]:
    tokens = [stripped_tokens(card) for card in cards]
    parent = list(range(len(cards)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left, right in itertools.combinations(range(len(cards)), 2):
        intersection = len(tokens[left] & tokens[right])
        union = len(tokens[left] | tokens[right]) or 1
        if intersection / union >= threshold:
            parent[find(left)] = find(right)

    groups: dict[int, list[int]] = {}
    for index in range(len(cards)):
        groups.setdefault(find(index), []).append(index)
    return [group for group in groups.values() if len(group) >= 2]


def chunk_cluster(cluster: list[int], size: int) -> list[list[int]]:
    if len(cluster) <= size:
        return [cluster]
    chunks: list[list[int]] = []
    for start in range(0, len(cluster), size):
        chunk = cluster[start : start + size]
        if len(chunk) >= 2:
            chunks.append(chunk)
    return chunks


def clamp_merged_card(card: dict[str, Any]) -> dict[str, Any]:
    merged = dict(card)
    for section in ("skill", "evidence"):
        block = merged.get(section)
        if not isinstance(block, dict):
            continue
        for key, value in list(block.items()):
            if isinstance(value, list) and len(value) > 3:
                block[key] = value[:3]
    if isinstance(merged.get("tags"), list):
        merged["tags"] = merged["tags"][:8]
    return merged


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", required=True, help="Time skill_memory_bank.jsonl")
    parser.add_argument("--out", help="Output bank path; required with --apply")
    parser.add_argument("--audit-log", help="Optional JSONL audit of sweep decisions")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.30,
        help="App-noun-stripped token Jaccard threshold",
    )
    parser.add_argument(
        "--max-cluster",
        type=int,
        default=6,
        help="Maximum cards supplied in one Curator call",
    )
    parser.add_argument(
        "--prompt",
        default="code/prompts/skill_merge_sweep_prompt_time.md",
    )
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Call the builder and write a consolidated bank",
    )
    args = parser.parse_args()

    bank_path = Path(args.bank)
    cards = read_jsonl(bank_path)
    clusters = cluster_cards(cards, args.threshold)
    work_items = [
        chunk
        for group in clusters
        for chunk in chunk_cluster(group, max(2, args.max_cluster))
    ]

    print(
        f"bank={len(cards)} cards; clusters={len(clusters)}; "
        f"merge-review batches={len(work_items)}"
    )
    for group in work_items:
        print("  -- " + " | ".join(str(cards[index].get("title"))[:44] for index in group))

    if not args.apply:
        print("\nDry run only. Re-run with --apply --out <path> to call the Curator.")
        return 0
    if not args.out:
        parser.error("--apply requires --out")

    builder = load_skill_builder()
    template = (REPO_ROOT / args.prompt).read_text(encoding="utf-8")
    dropped: set[int] = set()
    merged_cards: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []

    for group in work_items:
        payload = [cards[index] for index in group if index not in dropped]
        if len(payload) < 2:
            continue
        prompt = template.replace(
            "{{cluster_cards_json}}",
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        )
        response = builder.call_gpt55(prompt, args.model, args.reasoning_effort)
        result = builder.extract_json(str(response.get("text") or ""))
        decision = str(result.get("decision") or "KEEP_DISTINCT").upper()
        entry: dict[str, Any] = {
            "cluster": [card.get("card_id") for card in payload],
            "decision": decision,
            "reason": result.get("reason"),
        }

        if decision in {"MERGE", "PARTIAL"} and isinstance(result.get("merged_card"), dict):
            merged_ids = {
                str(card_id)
                for card_id in result.get("merged_card_ids") or []
                if str(card_id)
            }
            available_ids = {str(card.get("card_id")) for card in payload}
            merged_ids &= available_ids
            if len(merged_ids) < 2:
                entry["rejected"] = ["A merge must absorb at least two cards from the batch."]
            else:
                merged = clamp_merged_card(result["merged_card"])
                merged["card_id"] = "skill::sweep_" + hashlib.sha1(
                    json.dumps(sorted(merged_ids)).encode("utf-8")
                ).hexdigest()[:12]
                errors = runtime_card_validation_errors(merged)
                if errors:
                    entry["rejected"] = errors
                else:
                    for index in group:
                        if str(cards[index].get("card_id")) in merged_ids:
                            dropped.add(index)
                    merged_cards.append(merged)
                    entry["merged_card_id"] = merged["card_id"]
                    entry["absorbed"] = sorted(merged_ids)

        audit.append(entry)
        print(f"  batch -> {decision} ({entry.get('merged_card_id', '-')})")

    final_cards = [
        card for index, card in enumerate(cards) if index not in dropped
    ] + merged_cards
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for card in final_cards:
            handle.write(json.dumps(card, ensure_ascii=False, sort_keys=True) + "\n")

    if args.audit_log:
        audit_path = Path(args.audit_log)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        with audit_path.open("w", encoding="utf-8") as handle:
            for entry in audit:
                handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")

    print(
        f"\nconsolidated: {len(cards)} -> {len(final_cards)} cards "
        f"(absorbed {len(dropped)}, added {len(merged_cards)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
