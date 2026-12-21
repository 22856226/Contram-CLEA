#!/usr/bin/env python3
"""RTM-GAIA2 memory v2 utilities.

This module is API-free. It reads an existing memory bank, extracts a coarse
task signature, retrieves a small balanced set of memories, and renders a short
runtime prompt block. It accepts both the current v1 memory schema and richer
contrastive/C2M-style memory records.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]+|[0-9]+|[\u4e00-\u9fff]+")

APP_ALIASES: dict[str, set[str]] = {
    "Contacts": {
        "contact",
        "contacts",
        "people",
        "person",
        "friend",
        "friends",
        "attendee",
        "attendees",
        "aged",
        "age",
        "city",
        "lives in",
        "live in",
    },
    "EmailClientV2": {
        "email",
        "emails",
        "emailed",
        "mail",
        "inbox",
        "sender",
        "recipient",
        "subject",
    },
    "Chats": {
        "chat",
        "chats",
        "conversation",
        "conversations",
        "one-on-one",
        "1-on-1",
    },
    "MessagingAppV2": {
        "message",
        "messages",
        "messaging",
        "group messages",
        "sms",
        "sent me",
        "sender",
    },
    "Calendar": {
        "calendar",
        "event",
        "events",
        "meeting",
        "meetings",
        "class",
        "classes",
        "attendee",
        "attendees",
        "duration",
        "hours",
        "title",
    },
    "RentAFlat": {
        "property",
        "properties",
        "rental",
        "rent",
        "bedroom",
        "bedrooms",
        "listing",
        "apartment",
    },
    "CityApp": {
        "crime",
        "crime index",
        "zip",
        "violent",
    },
    "Shopping": {
        "shopping",
        "order",
        "orders",
        "cart",
        "product",
        "products",
        "buy",
        "purchase",
    },
    "Cabs": {"cab", "cabs", "ride", "rides", "taxi"},
    "Files": {"file", "files", "folder", "document", "cloud drive"},
}

APP_CANON: dict[str, str] = {
    "contacts": "Contacts",
    "contact": "Contacts",
    "emails": "EmailClientV2",
    "email": "EmailClientV2",
    "mail": "EmailClientV2",
    "emailclientv2": "EmailClientV2",
    "chats": "Chats",
    "chat": "Chats",
    "messages": "MessagingAppV2",
    "message": "MessagingAppV2",
    "messagingappv2": "MessagingAppV2",
    "calendar": "Calendar",
    "rentaflat": "RentAFlat",
    "rent-a-flat": "RentAFlat",
    "city": "CityApp",
    "cityapp": "CityApp",
    "shopping": "Shopping",
    "cabs": "Cabs",
    "files": "Files",
}

OP_ALIASES: dict[str, set[str]] = {
    "aggregation_count": {
        "how many",
        "number",
        "count",
        "total number",
        "exact number",
        "tally",
    },
    "aggregation_average": {"average", "mean", "round", "nearest whole"},
    "ranking_extreme": {
        "most",
        "highest",
        "oldest",
        "youngest",
        "cheapest",
        "expensive",
        "largest",
        "smallest",
        "maximum",
        "minimum",
        "appears most",
    },
    "tie_break": {
        "tie",
        "alphabetically",
        "first alphabetically",
        "last alphabetically",
    },
    "date_filter": {
        "today",
        "yesterday",
        "this month",
        "next month",
        "last month",
        "last 60 days",
        "september",
        "october",
        "november",
        "2024",
        "2025",
        "2026",
    },
    "candidate_set": {
        "considering only",
        "participants",
        "attendees",
        "with whom",
        "contacts who",
        "people in",
        "previously identified",
        "saved properties",
    },
    "join": {
        "same city",
        "live in",
        "lives in",
        "sent me",
        "emailed me",
        "participants",
        "attendees",
        "with each",
        "same number",
        "contact who",
    },
    "exclusion": {"ignoring myself", "exclude myself", "excluding myself", "not me"},
    "duration_sum": {"hours", "duration", "1 hour", "spent", "worked"},
    "final_answer_format": {
        "answer only",
        "number only",
        "name only",
        "the name is enough",
        "just with",
        "tell me",
        "send me",
    },
}

ENTITY_ALIASES: dict[str, set[str]] = {
    "contact_name": {"contact", "contacts", "person", "people", "friend", "friends", "attendee", "attendees"},
    "contact_city": {"city", "cities", "live in", "lives in"},
    "email_sender": {"email", "emailed", "sender", "sent me"},
    "message_sender": {"message", "messages", "chat", "chats", "sent me"},
    "calendar_event": {"calendar", "event", "events", "meeting", "meetings", "class", "classes"},
    "calendar_attendee": {"attendee", "attendees", "participants"},
    "date_range": {"today", "this month", "next month", "last 60 days", "september", "october", "november"},
    "property_listing": {"property", "properties", "rental", "bedroom", "bedrooms", "listing"},
    "city_attribute": {"crime", "crime index", "violent"},
}

POSITIVE_TYPES = ("strategy", "tool_recipe", "optimization", "validator_note", "recovery", "rescue")
GUARDRAIL_TYPES = ("anti_pattern",)


@dataclass(frozen=True)
class TaskSignature:
    apps: set[str] = field(default_factory=set)
    operations: set[str] = field(default_factory=set)
    entity_keys: set[str] = field(default_factory=set)
    answer_format: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "apps": sorted(self.apps),
            "operations": sorted(self.operations),
            "entity_keys": sorted(self.entity_keys),
            "answer_format": self.answer_format,
        }


@dataclass
class MemoryEntryV2:
    memory_id: str
    memory_type: str = "strategy"
    status: str = "active"
    title: str = ""
    content: str = ""
    trigger: str = ""
    steps: list[str] = field(default_factory=list)
    negative_example: str | None = None
    capability: str | None = None
    app_context: list[str] = field(default_factory=list)
    priority: str = "medium"
    source_models: list[str] = field(default_factory=list)
    source_scenario_ids: list[str] = field(default_factory=list)
    source_trajectory_ids: list[str] = field(default_factory=list)
    source_step_ids: list[int] = field(default_factory=list)
    success_count: int = 0
    failure_count: int = 0
    use_count: int = 0
    harmful_count: int = 0
    keywords: list[str] = field(default_factory=list)
    confidence: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_obj(cls, obj: dict[str, Any]) -> "MemoryEntryV2":
        evidence = obj.get("evidence") if isinstance(obj.get("evidence"), dict) else {}
        retrieval_keys = obj.get("retrieval_keys") if isinstance(obj.get("retrieval_keys"), dict) else {}
        task_signature = obj.get("task_signature") if isinstance(obj.get("task_signature"), dict) else {}
        negative = obj.get("negative_example") or obj.get("avoid")
        app_context = _as_list(obj.get("app_context"))
        app_context.extend(_as_list(retrieval_keys.get("apps")))
        app_context.extend(_as_list(task_signature.get("apps")))
        keywords = _as_list(obj.get("keywords"))
        keywords.extend(_as_list(retrieval_keys.get("phrases")))
        keywords.extend(_as_list(retrieval_keys.get("operations")))
        keywords.extend(_as_list(task_signature.get("operations")))
        return cls(
            memory_id=str(obj.get("memory_id") or obj.get("id") or ""),
            memory_type=str(obj.get("memory_type") or obj.get("type") or "strategy"),
            status=str(obj.get("status") or "active"),
            title=str(obj.get("title") or ""),
            content=str(obj.get("content") or obj.get("lesson") or ""),
            trigger=str(obj.get("trigger") or obj.get("apply_when") or ""),
            steps=[str(x) for x in _as_list(obj.get("steps") or obj.get("positive_recipe"))],
            negative_example=str(negative) if negative else None,
            capability=obj.get("capability"),
            app_context=_unique_canonical_apps(app_context),
            priority=str(obj.get("priority") or "medium"),
            source_models=[str(x) for x in _as_list(obj.get("source_models") or evidence.get("supporting_models"))],
            source_scenario_ids=[
                str(x) for x in _as_list(obj.get("source_scenario_ids") or evidence.get("source_scenario_ids"))
            ],
            source_trajectory_ids=[str(x) for x in _as_list(obj.get("source_trajectory_ids"))],
            source_step_ids=[int(x) for x in _as_list(obj.get("source_step_ids") or evidence.get("source_step_ids")) if str(x).isdigit()],
            success_count=int(obj.get("success_count") or 0),
            failure_count=int(obj.get("failure_count") or 0),
            use_count=int(obj.get("use_count") or 0),
            harmful_count=int(obj.get("harmful_count") or 0),
            keywords=_unique_strs(keywords),
            confidence=_safe_float(obj.get("confidence")),
            raw=obj,
        )

    def retrieval_text(self) -> str:
        raw_chunks: list[str] = []
        for key in ("positive_recipe", "avoid", "negative_contrast", "retrieval_keys", "task_signature"):
            if key in self.raw:
                raw_chunks.append(json.dumps(self.raw[key], ensure_ascii=False))
        return "\n".join(
            [
                self.title,
                self.memory_type,
                self.trigger,
                self.content,
                " ".join(self.steps[:5]),
                self.negative_example or "",
                " ".join(self.keywords),
                " ".join(self.app_context),
                self.capability or "",
                "\n".join(raw_chunks),
            ]
        )


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple) or isinstance(value, set):
        return list(value)
    return [value]


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except Exception:
        return None


def _unique_strs(items: Iterable[Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item).strip()
        if not text or text.lower() in seen:
            continue
        seen.add(text.lower())
        out.append(text)
    return out


def _unique_canonical_apps(items: Iterable[Any]) -> list[str]:
    return _unique_strs(_canonical_app(str(x)) for x in items if str(x).strip())


def _canonical_app(raw: str) -> str:
    key = raw.strip().lower().replace(" ", "")
    return APP_CANON.get(key, raw.strip())


def _has_alias(low_text: str, alias: str) -> bool:
    alias = alias.lower().strip()
    if not alias:
        return False
    if re.fullmatch(r"[a-z0-9_@.+-]+", alias):
        return re.search(rf"(?<![a-z0-9_@.+-]){re.escape(alias)}(?![a-z0-9_@.+-])", low_text) is not None
    return alias in low_text


def _has_any_alias(low_text: str, aliases: Iterable[str]) -> bool:
    return any(_has_alias(low_text, alias) for alias in aliases)


def tokenize(text: str | None) -> list[str]:
    low = (text or "").lower().replace("1-on-1", "one-on-one")
    tokens = [m.group(0).lower() for m in TOKEN_RE.finditer(low) if len(m.group(0)) > 1]
    for op, aliases in OP_ALIASES.items():
        if _has_any_alias(low, aliases):
            tokens.append(f"op_{op}")
    for app, aliases in APP_ALIASES.items():
        if _has_any_alias(low, aliases):
            tokens.append(f"app_{app.lower()}")
    for entity, aliases in ENTITY_ALIASES.items():
        if _has_any_alias(low, aliases):
            tokens.append(f"entity_{entity}")
    return tokens


def infer_task_signature(text: str | None, app_context: Iterable[str] = ()) -> TaskSignature:
    low = (text or "").lower().replace("1-on-1", "one-on-one")
    apps = {app for app, aliases in APP_ALIASES.items() if _has_any_alias(low, aliases)}
    apps.update(_canonical_app(x) for x in app_context if str(x).strip())
    operations = {op for op, aliases in OP_ALIASES.items() if _has_any_alias(low, aliases)}
    entity_keys = {entity for entity, aliases in ENTITY_ALIASES.items() if _has_any_alias(low, aliases)}
    if "?" in (text or "") or any(w in low for w in ("find", "tell", "what", "which", "how many", "please")):
        operations.add("search_answer")
    answer_format = None
    if any(x in low for x in ("number only", "answer only with the number", "exact number")):
        answer_format = "number_only"
    elif any(x in low for x in ("the name is enough", "name only")):
        answer_format = "name_only"
    elif any(x in low for x in ("tell me", "send me", "please tell")):
        answer_format = "direct_response"
    return TaskSignature(apps=apps, operations=operations, entity_keys=entity_keys, answer_format=answer_format)


def load_memory(path: str | Path) -> list[MemoryEntryV2]:
    p = Path(path)
    if p.is_dir():
        p = p / "memory_bank.jsonl"
    if not p.exists():
        return []
    entries: list[MemoryEntryV2] = []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(MemoryEntryV2.from_obj(json.loads(line)))
        except Exception:
            continue
    return entries


def cosine_bow(a: str, b: str) -> float:
    ca, cb = Counter(tokenize(a)), Counter(tokenize(b))
    if not ca or not cb:
        return 0.0
    dot = sum(ca[t] * cb[t] for t in ca.keys() & cb.keys())
    return dot / (math.sqrt(sum(v * v for v in ca.values())) * math.sqrt(sum(v * v for v in cb.values())) + 1e-9)


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / (len(a | b) + 1e-9)


def memory_score(
    task: str,
    task_sig: TaskSignature,
    entry: MemoryEntryV2,
    current_scenario_id: str | None = None,
    exclude_same_scenario: bool = True,
) -> tuple[float, dict[str, float]]:
    if entry.status != "active":
        return -999.0, {"inactive": 1.0}
    if exclude_same_scenario and current_scenario_id and current_scenario_id in set(entry.source_scenario_ids):
        return -999.0, {"same_scenario_excluded": 1.0}

    text = entry.retrieval_text()
    mem_sig = infer_task_signature(text)
    if entry.app_context:
        mem_sig = TaskSignature(
            apps=set(_unique_canonical_apps(entry.app_context)),
            operations=mem_sig.operations,
            entity_keys=mem_sig.entity_keys,
            answer_format=mem_sig.answer_format,
        )
    lex = cosine_bow(task, text)
    app = jaccard(task_sig.apps, mem_sig.apps)
    op = jaccard(task_sig.operations, mem_sig.operations)
    entity = jaccard(task_sig.entity_keys, mem_sig.entity_keys)

    priority = {"critical": 0.07, "high": 0.045, "medium": 0.018, "low": 0.0}.get(entry.priority, 0.018)
    confidence = max(0.0, min(1.0, entry.confidence if entry.confidence is not None else 0.55))
    evidence = 0.04 * min(3, max(0, entry.success_count))
    evidence -= 0.06 * min(3, max(0, entry.harmful_count))
    if entry.failure_count > entry.success_count and entry.memory_type not in GUARDRAIL_TYPES:
        evidence -= 0.06
    if entry.memory_type in POSITIVE_TYPES:
        type_bonus = 0.035
    elif entry.memory_type in GUARDRAIL_TYPES:
        type_bonus = -0.015
    else:
        type_bonus = 0.0
    if entry.memory_type == "validator_note":
        type_bonus += 0.02
    if entry.memory_type == "anti_pattern" and (app < 0.20 or op < 0.20):
        type_bonus -= 0.10

    score = 0.34 * lex + 0.24 * app + 0.22 * op + 0.10 * entity + 0.04 * confidence
    score += evidence + priority + type_bonus
    return score, {
        "lexical": lex,
        "app_overlap": app,
        "operation_overlap": op,
        "entity_overlap": entity,
        "confidence": confidence,
        "evidence": evidence,
        "priority": priority,
        "type_bonus": type_bonus,
    }


def retrieve_balanced(
    task: str,
    entries: list[MemoryEntryV2],
    current_scenario_id: str | None = None,
    top_k: int = 3,
    min_score: float = 0.28,
    max_anti: int = 1,
    exclude_same_scenario: bool = True,
) -> list[tuple[MemoryEntryV2, float, dict[str, float]]]:
    task_sig = infer_task_signature(task)
    scored: list[tuple[MemoryEntryV2, float, dict[str, float]]] = []
    for entry in entries:
        score, parts = memory_score(
            task,
            task_sig,
            entry,
            current_scenario_id=current_scenario_id,
            exclude_same_scenario=exclude_same_scenario,
        )
        if score >= min_score:
            scored.append((entry, score, parts))
    scored.sort(key=lambda x: x[1], reverse=True)

    selected: list[tuple[MemoryEntryV2, float, dict[str, float]]] = []
    seen: set[str] = set()
    anti_count = 0

    for wanted in (*POSITIVE_TYPES, *GUARDRAIL_TYPES):
        for item in scored:
            entry = item[0]
            if entry.memory_type != wanted:
                continue
            key = _dedupe_key(entry)
            if key in seen:
                continue
            if entry.memory_type == "anti_pattern" and anti_count >= max_anti:
                continue
            selected.append(item)
            seen.add(key)
            if entry.memory_type == "anti_pattern":
                anti_count += 1
            break
        if len(selected) >= top_k:
            break

    for item in scored:
        if len(selected) >= top_k:
            break
        entry = item[0]
        key = _dedupe_key(entry)
        if key in seen:
            continue
        if entry.memory_type == "anti_pattern" and anti_count >= max_anti:
            continue
        selected.append(item)
        seen.add(key)
        if entry.memory_type == "anti_pattern":
            anti_count += 1

    selected.sort(key=lambda x: x[1], reverse=True)
    return selected[:top_k]


def _dedupe_key(entry: MemoryEntryV2) -> str:
    base = (entry.title or entry.content or entry.memory_id)[:140].lower()
    return re.sub(r"[^a-z0-9]+", " ", base).strip()


def format_prompt_block(
    task: str,
    selected: list[tuple[MemoryEntryV2, float, dict[str, float]]],
    scenario_id: str | None = None,
) -> str:
    if not selected:
        return ""
    sig = infer_task_signature(task)
    lines = [
        "## Task-Specific Reference Memory (RTM v2)",
        "",
        "These memories are selected from previous model trajectories. They are soft guidance, not facts about the current environment.",
        "Use current app state as ground truth. Ignore any memory whose trigger does not match live observations.",
        "",
        "Current task signature:",
        f"- apps: {', '.join(sorted(sig.apps)) or 'unknown'}",
        f"- operations: {', '.join(sorted(sig.operations)) or 'unknown'}",
        f"- entity keys: {', '.join(sorted(sig.entity_keys)) or 'unknown'}",
        f"- same-scenario exclusion: {'on' if scenario_id else 'unknown'}",
        "",
    ]
    for i, (entry, score, _parts) in enumerate(selected, 1):
        lines.append(
            f"{i}. [{entry.memory_type.upper()}][{entry.priority}][id={entry.memory_id}][score={score:.3f}] {entry.title}"
        )
        if entry.trigger:
            lines.append(f"   Apply when: {shorten(entry.trigger, 220)}")
        if entry.content:
            lines.append(f"   Lesson: {shorten(entry.content, 260)}")
        if entry.steps:
            lines.append("   Do:")
            for step in entry.steps[:4]:
                lines.append(f"   - {shorten(step, 160)}")
        if entry.negative_example:
            lines.append(f"   Avoid: {shorten(entry.negative_example, 180)}")
        lines.append("")
    lines.extend(
        [
            "Memory-use checklist before acting:",
            "- Build the exact candidate set before aggregating, ranking, averaging, or tie-breaking.",
            "- Preserve explicit join keys: contact names/IDs, attendees, senders, cities, dates, and event titles.",
            "- Stop exploration once all filters and tie-breaks are verified; answer concisely.",
            "- For GAIA2 Search, answer directly unless the task explicitly asks you to contact another person.",
        ]
    )
    return "\n".join(lines).strip() + "\n"


def shorten(text: str | None, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def selection_json(
    task: str,
    selected: list[tuple[MemoryEntryV2, float, dict[str, float]]],
    scenario_id: str | None = None,
    exclude_same_scenario: bool = True,
) -> dict[str, Any]:
    sig = infer_task_signature(task)
    return {
        "scenario_id": scenario_id,
        "task": task,
        "task_signature": sig.to_json(),
        "exclude_same_scenario": exclude_same_scenario,
        "selected": [
            {
                "memory_id": entry.memory_id,
                "type": entry.memory_type,
                "title": entry.title,
                "score": round(score, 4),
                "score_parts": {k: round(v, 4) for k, v in parts.items()},
                "priority": entry.priority,
                "source_scenario_ids": entry.source_scenario_ids,
                "source_models": entry.source_models,
            }
            for entry, score, parts in selected
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview RTM v2 memory retrieval for one task.")
    parser.add_argument("--memory", required=True, help="memory_bank.jsonl or a directory containing it")
    parser.add_argument("--task", required=True)
    parser.add_argument("--scenario-id", default=None)
    parser.add_argument("--top-k", type=int, default=int(os.getenv("RTM_TOP_K", "3")))
    parser.add_argument("--min-score", type=float, default=float(os.getenv("RTM_MIN_SCORE", "0.28")))
    parser.add_argument("--max-anti", type=int, default=int(os.getenv("RTM_MAX_ANTI", "1")))
    parser.add_argument("--allow-same-scenario", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    entries = load_memory(args.memory)
    selected = retrieve_balanced(
        args.task,
        entries,
        current_scenario_id=args.scenario_id,
        top_k=args.top_k,
        min_score=args.min_score,
        max_anti=args.max_anti,
        exclude_same_scenario=not args.allow_same_scenario,
    )
    print(format_prompt_block(args.task, selected, scenario_id=args.scenario_id))
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                selection_json(
                    args.task,
                    selected,
                    args.scenario_id,
                    exclude_same_scenario=not args.allow_same_scenario,
                ),
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
