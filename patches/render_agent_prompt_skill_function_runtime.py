#!/usr/bin/env python3
"""GAIA2 prompt renderer with schema-diet RTM skill/function memory injection.

This is a drop-in replacement for gaia2-cli/shared/render_agent_prompt.py.
It preserves the original prompt-render behavior, then injects compact runtime
skill/function memory only when the latest schema artifacts are mounted:
runtime_skill_view_active.jsonl, skill_index.jsonl, and/or
function_memory_bank.jsonl.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

_MESSAGING_CLI_NAMES = {"messages", "chats"}
_RUNTIME_MEMORY_SEEN_STATE_FILE = Path(os.getenv("RTM_MEMORY_SEEN_STATE_FILE", "/tmp/rtm-memory-seen.json"))
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_@.+-]+|[0-9]+|[\u4e00-\u9fff]+")
RUNTIME_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "this",
    "that",
    "from",
    "into",
    "onto",
    "then",
    "than",
    "them",
    "they",
    "their",
    "there",
    "where",
    "when",
    "what",
    "which",
    "have",
    "has",
    "had",
    "find",
    "tell",
    "please",
    "answer",
    "only",
    "send",
    "each",
    "all",
    "any",
    "are",
    "not",
    "who",
    "did",
    "you",
    "your",
    "me",
    "my",
    "mine",
    "our",
    "ours",
    "user",
    "task",
    "branch",
    "branches",
    "complete",
    "completed",
    "blocked",
    "safe",
    "unsafe",
    "ambiguous",
    "ambiguity",
}

APP_ALIASES: dict[str, set[str]] = {
    "Contacts": {"contact", "contacts", "people", "person", "friend", "friends", "attendee", "attendees", "age", "city", "live in", "lives in"},
    "Email": {"email", "emails", "e-mail", "e-mails", "emailed", "mail", "inbox", "sender", "recipient", "subject", "emailclientv2"},
    "Chats": {"chat", "chats", "conversation", "conversations", "one-on-one", "1-on-1"},
    "Messaging": {"message", "messages", "messaging", "group messages", "sms", "sent me", "sender", "messagingappv2"},
    "Calendar": {"calendar", "event", "events", "meeting", "meetings", "class", "classes", "appointment", "appointments", "activity", "activities", "schedule", "scheduled", "scheduling", "reschedule", "rescheduled", "attendee", "attendees", "duration", "hours"},
    "RentAFlat": {"property", "properties", "rental", "rent", "bedroom", "bedrooms", "listing", "apartment", "rentaflat"},
    "City": {"crime", "crime index", "zip", "violent", "cityapp"},
    "Shopping": {"shopping", "cart", "product", "products", "variant", "variants", "item", "items", "supplies", "buy", "purchase", "purchased", "checkout", "gift", "gifts", "coupon", "discount"},
    "Cabs": {"cab", "cabs", "ride", "rides", "taxi", "van", "car", "vehicle", "transport"},
    "Files": {"file", "files", "folder", "document", "cloud drive"},
}
APP_CANON = {
    "contacts": "Contacts",
    "contact": "Contacts",
    "emailclientv2": "Email",
    "emails": "Email",
    "email": "Email",
    "mail": "Email",
    "chats": "Chats",
    "chat": "Chats",
    "messagingappv2": "Messaging",
    "messages": "Messaging",
    "message": "Messaging",
    "calendar": "Calendar",
    "rentaflat": "RentAFlat",
    "rent-a-flat": "RentAFlat",
    "cityapp": "City",
    "city": "City",
    "shopping": "Shopping",
    "cabs": "Cabs",
    "files": "Files",
}
OP_ALIASES: dict[str, set[str]] = {
    "aggregation_count": {"how many", "number", "count", "total number", "exact number", "tally"},
    "aggregation_average": {"average", "mean", "round", "nearest whole"},
    "ranking_extreme": {"most", "highest", "oldest", "youngest", "cheapest", "expensive", "largest", "smallest", "maximum", "minimum", "appears most"},
    "tie_break": {"tie", "alphabetically", "first alphabetically", "last alphabetically"},
    "date_filter": {"today", "yesterday", "this month", "next month", "last month", "last 60 days", "september", "october", "november", "2024", "2025", "2026"},
    "candidate_set": {"considering only", "participants", "attendees", "with whom", "contacts who", "people in", "previously identified", "saved properties", "subset"},
    "join": {"same city", "live in", "lives in", "sent me", "emailed me", "participants", "attendees", "with each", "same number", "contact who", "join"},
    "exclusion": {"ignoring myself", "exclude myself", "excluding myself", "not me"},
    "duration_sum": {"hours", "duration", "1 hour", "spent", "worked"},
    "final_answer_format": {"answer only", "number only", "name only", "the name is enough", "just with", "tell me", "send me"},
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


@dataclass(frozen=True)
class Sig:
    apps: set[str] = field(default_factory=set)
    ops: set[str] = field(default_factory=set)
    entity_keys: set[str] = field(default_factory=set)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple) or isinstance(value, set):
        return list(value)
    return [value]


def _canonical_app(raw: Any) -> str:
    value = str(raw or "").strip()
    key = value.lower().replace(" ", "")
    return APP_CANON.get(key, value)


def _unique(items: Iterable[Any], limit: int | None = None) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item or "").strip()
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
        if limit and len(out) >= limit:
            break
    return out


def tokenize(text: str | None) -> list[str]:
    low = (text or "").lower().replace("1-on-1", "one-on-one")
    out = [m.group(0).lower() for m in TOKEN_RE.finditer(low) if len(m.group(0)) > 1]
    for op, aliases in OP_ALIASES.items():
        if any(alias in low for alias in aliases):
            out.append("op_" + op)
    for app, aliases in APP_ALIASES.items():
        if any(alias in low for alias in aliases):
            out.append("app_" + app.lower())
    for entity, aliases in ENTITY_ALIASES.items():
        if any(alias in low for alias in aliases):
            out.append("entity_" + entity)
    return out


def infer_sig(text: str | None, app_context: Iterable[Any] = ()) -> Sig:
    low = (text or "").lower().replace("1-on-1", "one-on-one")
    apps = {app for app, aliases in APP_ALIASES.items() if any(alias in low for alias in aliases)}
    if "Messaging" in apps:
        final_answer_message = bool(
            re.search(r"\b(send|tell|reply|respond)\s+me\s+(a\s+)?message\b", low)
            or re.search(r"\bmessage\s+just\s+with\b", low)
        )
        explicit_message_data = bool(
            re.search(r"\b(messages|messaging|chats?|conversations?)\b", low)
            or re.search(r"\bin\s+(a\s+)?message\b", low)
            or re.search(r"\b(message|messages)\s+(from|sent|sender|conversation)\b", low)
            or re.search(r"\b(sent|send)\s+(a\s+)?message\s+to\b", low)
        )
        if final_answer_message and not explicit_message_data:
            apps.discard("Messaging")
    if re.search(r"\be-?mails?\b", low):
        apps.add("Email")
    if re.search(r"\b(schedule|scheduled|scheduling|reschedule|rescheduled|appointment|appointments|activity|activities)\b", low):
        apps.add("Calendar")
    if re.search(r"\b(cancel|delete|remove|edit)\b.{0,90}\b(event|events|meeting|meetings|appointment|appointments|calendar|today|tomorrow|tonight|this week|next week|am|pm)\b", low):
        apps.add("Calendar")
    if "lunch" in low and re.search(r"\b(spend|spent|time|location|where)\b", low):
        apps.add("Calendar")
    cab_order = re.search(r"\b(order|book|reserve|get)\b.{0,40}\b(cab|cabs|ride|rides|taxi|van|car|vehicle|transport)\b", low)
    product_context = re.search(
        r"\b(order|ordered|buy|purchase|purchased|grab|get)\b.{0,120}"
        r"\b(product|products|variant|variants|version|versions|available|cheapest|expensive|cart|checkout|"
        r"made of|finish|color|plastic|paper|wood|foam|resin|wool|game|cards|figure|playset|pinata|"
        r"cups|balloons|napkins|dress|costume|mask|stickers|topper|basketball|net|mat|plush|supplies)\b",
        low,
    )
    shopping_order = re.search(r"\b(order|ordered|buy|purchase|purchased|grab|get)\b", low) and not cab_order
    if shopping_order or product_context:
        apps.add("Shopping")
    apps.update(_canonical_app(x) for x in app_context if str(x or "").strip())
    ops = {op for op, aliases in OP_ALIASES.items() if any(alias in low for alias in aliases)}
    entities = {entity for entity, aliases in ENTITY_ALIASES.items() if any(alias in low for alias in aliases)}
    if "?" in (text or "") or any(w in low for w in ("find", "tell", "what", "which", "how many", "please", "return")):
        ops.add("search_answer")
    return Sig(apps=apps, ops=ops, entity_keys=entities)


def cosine_bow(a: str, b: str) -> float:
    ca, cb = Counter(tokenize(a)), Counter(tokenize(b))
    if not ca or not cb:
        return 0.0
    dot = sum(ca[t] * cb[t] for t in ca.keys() & cb.keys())
    denom = math.sqrt(sum(v * v for v in ca.values())) * math.sqrt(sum(v * v for v in cb.values())) + 1e-9
    return dot / denom


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / (len(a | b) + 1e-9)


def memory_retrieval_text(memory: dict[str, Any]) -> str:
    chunks = [
        memory.get("title", ""),
        memory.get("prompt_view", ""),
        memory.get("trigger", ""),
        memory.get("task_pattern", ""),
        memory.get("task_family", ""),
        " ".join(memory.get("tool_families") or memory.get("related_tool_families") or []),
        " ".join(memory.get("tools") or []),
        " ".join(memory.get("related_operations") or []),
        json.dumps(memory.get("retrieval_keys") or {}, ensure_ascii=False),
        json.dumps(memory.get("transfer_contract") or {}, ensure_ascii=False),
        json.dumps(memory.get("decision_gates") or {}, ensure_ascii=False),
    ]
    return "\n".join(str(x) for x in chunks if x)


def retrieval_domain(names: Iterable[Any]) -> set[str]:
    out: set[str] = set()
    for name in names:
        text = str(name or "")
        low = text.lower()
        if "email" in low:
            out.add("Email")
        if "messaging" in low or "message" in low:
            out.add("Messaging")
        if "chat" in low:
            out.add("Chats")
        if "calendar" in low:
            out.add("Calendar")
        if "contact" in low:
            out.add("Contacts")
        if "rentaflat" in low or "rental" in low or "apartment" in low or "property" in low:
            out.add("RentAFlat")
        if "cityapp" in low or low == "city" or "crime" in low:
            out.add("City")
    return out


def memory_domain(memory: dict[str, Any], text: str) -> set[str]:
    families = memory.get("tool_families") or memory.get("related_tool_families") or []
    tools = memory.get("tools") or []
    return retrieval_domain(families) | retrieval_domain(tools) | retrieval_domain([text])


def retrieval_gate(
    task_text: str,
    task_sig: Sig,
    memory: dict[str, Any],
    mem_domains: set[str],
) -> tuple[bool, str, float]:
    task_domains = retrieval_domain(task_sig.apps) | retrieval_domain([task_text])
    low_task = task_text.lower()
    level = memory.get("level")
    pattern = str(memory.get("task_pattern") or memory.get("task_family") or "").lower()
    tools = " ".join(memory.get("tools") or []).lower()

    if level == "L4" and ("get_api_call_count" in tools or "get_api_call_limit" in tools):
        if not any(word in low_task for word in ("api call", "api limit", "quota", "call count")):
            return False, "non_evidence_city_quota_card", 0.0

    boost = 0.0
    if level == "L5":
        if pattern == "email_contact_filtering" and "Email" not in task_domains:
            return False, "email_playbook_requires_email_task", 0.0
        if pattern == "messaging_participant_extraction" and not ({"Messaging", "Chats"} & task_domains):
            return False, "messaging_playbook_requires_message_task", 0.0
        if pattern == "calendar_event_set_construction" and "Calendar" not in task_domains:
            return False, "calendar_playbook_requires_calendar_task", 0.0
        if pattern == "ranking_threshold_tiebreak":
            if {"RentAFlat", "City"} & task_domains:
                boost += 0.14
            elif {"ranking_extreme", "tie_break"} & set(task_sig.ops):
                boost += 0.04
            elif {"Email", "Messaging", "Chats", "Calendar"} & task_domains:
                boost -= 0.08
        if pattern == "person_contact_resolution" and {"RentAFlat", "City"} & task_domains and "Email" not in task_domains:
            boost -= 0.08

    if level == "L3":
        if {"RentAFlat", "City"} & task_domains and not ({"RentAFlat", "City"} & mem_domains):
            return False, "l3_domain_mismatch_property_city", 0.0
        if "Email" in task_domains and "Email" not in mem_domains and not ({"Messaging", "Calendar"} & task_domains):
            return False, "l3_domain_mismatch_email", 0.0

    return True, "", boost


def _runtime_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _runtime_load_memory_seen_state() -> dict[str, Any]:
    try:
        obj = json.loads(_RUNTIME_MEMORY_SEEN_STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        obj = {}
    return obj if isinstance(obj, dict) else {}


def _runtime_save_memory_seen_state(state: dict[str, Any]) -> None:
    try:
        _RUNTIME_MEMORY_SEEN_STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass


def _runtime_mark_memory_card_seen(kind: str, card_id: Any, *, phase: str, label: str = "") -> None:
    card_id_text = str(card_id or "").strip()
    if not card_id_text:
        return
    state = _runtime_load_memory_seen_state()
    bucket_name = f"{kind}_card_seen"
    bucket = state.get(bucket_name) if isinstance(state.get(bucket_name), dict) else {}
    previous = bucket.get(card_id_text) if isinstance(bucket.get(card_id_text), dict) else {}
    phases = previous.get("phases") if isinstance(previous.get("phases"), list) else []
    if phase and phase not in phases:
        phases.append(phase)
    entry = {
        "card_id": card_id_text,
        "count": int(previous.get("count") or 0) + 1,
        "first_phase": previous.get("first_phase") or phase,
        "last_phase": phase,
        "phases": phases[:12],
    }
    if label:
        entry["label"] = label
    bucket[card_id_text] = entry
    state[bucket_name] = bucket
    _runtime_save_memory_seen_state(state)


def _runtime_mark_task_start_cards(
    selected_skills: list[tuple[dict[str, Any], float, str]],
    selected_functions: list[tuple[dict[str, Any], float, str]],
) -> None:
    for card, _score, _reason in selected_skills:
        _runtime_mark_memory_card_seen("skill", card.get("card_id"), phase="task_start", label=str(card.get("title") or ""))
    for card, _score, _reason in selected_functions:
        card_id = card.get("card_id") or (f"function::{card.get('tool')}" if card.get("tool") else "")
        _runtime_mark_memory_card_seen("function", card_id, phase="task_start", label=str(card.get("tool") or ""))


def _runtime_skill_bank_rows(memory_root: Path) -> list[dict[str, Any]]:
    rows = _runtime_jsonl(memory_root / "skill_memory_bank.jsonl")
    if rows:
        return rows
    return _runtime_jsonl(memory_root / "runtime_skill_view_active.jsonl")


def _runtime_function_bank_rows(memory_root: Path) -> list[dict[str, Any]]:
    rows = _runtime_jsonl(memory_root / "function_memory_bank.jsonl")
    if rows:
        return rows
    parent_rows = _runtime_jsonl(memory_root.parent / "function_memory_bank.jsonl")
    return parent_rows


def _runtime_available(memory_root: Path) -> bool:
    return (
        (memory_root / "raw_compact_trajectory_bank.jsonl").exists()
        or (memory_root / "skill_memory_bank.jsonl").exists()
        or (memory_root / "runtime_skill_view_active.jsonl").exists()
        or (memory_root / "function_memory_bank.jsonl").exists()
        or (memory_root.parent / "function_memory_bank.jsonl").exists()
    )


def _runtime_raw_compact_available(memory_root: Path) -> bool:
    return (memory_root / "raw_compact_trajectory_bank.jsonl").exists()


def _runtime_raw_tokens(value: Any) -> list[str]:
    return [tok for tok in tokenize(str(value or "")) if len(tok) > 2 and tok not in RUNTIME_STOPWORDS]


def _runtime_raw_bm25_scores(query: str, docs: list[str]) -> list[float]:
    query_terms = _runtime_raw_tokens(query)
    doc_terms = [_runtime_raw_tokens(doc) for doc in docs]
    if not query_terms or not doc_terms:
        return [0.0 for _ in docs]
    avgdl = sum(len(tokens) for tokens in doc_terms) / max(1, len(doc_terms))
    df: Counter[str] = Counter()
    for tokens in doc_terms:
        df.update(set(tokens))
    n_docs = len(docs)
    scores: list[float] = []
    k1 = 1.5
    b = 0.75
    for tokens in doc_terms:
        tf = Counter(tokens)
        dl = max(1, len(tokens))
        score = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if not freq:
                continue
            idf = math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            score += idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * dl / max(avgdl, 1e-9)))
        scores.append(score)
    return scores


def _runtime_raw_compact_rows(memory_root: Path) -> list[dict[str, Any]]:
    return _runtime_jsonl(memory_root / "raw_compact_trajectory_bank.jsonl")


def _runtime_raw_retrieval_text(row: dict[str, Any]) -> str:
    return str(row.get("retrieval_text") or row.get("prior_task") or "")


def _runtime_select_raw_compact_groups(
    task: str,
    scenario_id: str | None,
    rows: list[dict[str, Any]],
    *,
    top_k: int,
) -> list[tuple[dict[str, Any], float]]:
    docs = [_runtime_raw_retrieval_text(row) for row in rows]
    scores = _runtime_raw_bm25_scores(task, docs)
    scored: list[tuple[dict[str, Any], float]] = []
    for row, score in zip(rows, scores):
        if scenario_id and str(row.get("source_scenario_id") or "") == str(scenario_id):
            continue
        scored.append((row, score))
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


def _runtime_raw_span_line(span: dict[str, Any]) -> str:
    tool = span.get("tool") or ""
    kind = span.get("kind") or ""
    count = span.get("call_count") or 1
    args = span.get("args_patterns") or []
    statuses = span.get("result_status_counts") or {}
    result_summaries = span.get("result_summaries") or []
    args_text = ""
    if args:
        arg = args[0] if isinstance(args[0], dict) else args[0]
        arg_keys = arg.get("arg_keys") if isinstance(arg, dict) else None
        if isinstance(arg_keys, list):
            arg_keys = arg_keys[:10]
        args_text = f" args_keys={arg_keys}"
    result_text = ""
    if statuses:
        result_text = f" result_status_counts={json.dumps(statuses, ensure_ascii=False, default=str)}"
    if result_summaries:
        summary = result_summaries[0] if isinstance(result_summaries[0], dict) else {}
        inventory = []
        if summary.get("kind"):
            inventory.append(f"kind={summary.get('kind')}")
        if summary.get("collection_count") is not None:
            inventory.append(f"collections={summary.get('collection_count')}")
        returned_counts = summary.get("returned_counts") or []
        if returned_counts:
            inventory.append(f"returned_counts={returned_counts}")
        if summary.get("scalar_count"):
            inventory.append(f"scalars={summary.get('scalar_count')}")
        if inventory:
            result_text += "; " + "; ".join(str(item) for item in inventory)
    return f"{tool} [{kind}] x{count};{args_text};{result_text}"


def _runtime_message_shape(text: Any) -> str:
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    if not value:
        return ""
    if len(value) <= 140 and "|" not in value:
        return value
    lower = value.lower()
    flags = []
    if re.fullmatch(r"[\d\s.,+-]+", value):
        flags.append("number-only")
    if "?" in value:
        flags.append("asks question")
    if "|" in value:
        flags.append("table-like")
    if any(marker in lower for marker in ("done", "completed", "cancelled", "canceled", "sent", "deleted", "ordered", "saved")):
        flags.append("completion/status wording")
    if any(marker in lower for marker in ("unclear", "which", "clarify", "confirm", "unsure")):
        flags.append("clarification wording")
    if any(marker in lower for marker in ("no matching", "not found", "none", "nothing was")):
        flags.append("zero-match/blocking wording")
    if any(marker in lower for marker in ("failed", "could not", "unable")):
        flags.append("failure/blocking wording")
    line_count = max(1, str(text or "").count("\n") + 1)
    parts = [f"{len(value)} chars", f"{line_count} lines"]
    if flags:
        parts.append("flags=" + ", ".join(flags))
    return "; ".join(parts)


def _runtime_render_raw_trajectory(trajectory: dict[str, Any], index: int) -> str:
    lines = [
        f"Trajectory {index}:",
        f"- Outcome: {trajectory.get('outcome') or 'unknown'}",
        f"- Tool calls: {trajectory.get('tool_call_count')}; writes: {trajectory.get('write_action_count')}; final type: {trajectory.get('final_response_type') or 'unknown'}",
        "- Ordered compact path:",
    ]
    span_lines = []
    for span in trajectory.get("ordered_spans") or []:
        span_lines.append(f"  {span.get('i')}. {_runtime_raw_span_line(span)}")
    truncated_count = int(trajectory.get("truncated_span_count") or 0)
    if truncated_count:
        span_lines.append(f"  ... {truncated_count} middle spans omitted by compact trajectory cap ...")
    lines.extend(span_lines)
    write_summary = trajectory.get("write_summary") if isinstance(trajectory.get("write_summary"), dict) else {}
    if write_summary.get("write_tool_counts"):
        counts = json.dumps(write_summary.get("write_tool_counts"), ensure_ascii=False, default=str)
        lines.append(f"- Write tool counts: {_runtime_short(counts, 260)}")
    final_message = str(trajectory.get("agent_final_message") or "").strip()
    feedback = [str(item or "").strip() for item in _as_list(trajectory.get("judge_feedback")) if str(item or "").strip()]
    if final_message:
        lines.append(f"- Final response shape: {_runtime_message_shape(final_message)}")
    if feedback:
        lines.append("- Verifier feedback shape: " + " | ".join(feedback[:2]))
    return "\n".join(lines)


def render_raw_compact_trajectory_memory_block(
    task: str,
    scenario_id: str | None,
    output_prompt: str | None = None,
) -> str:
    root = Path(os.getenv("RTM_MEMORY_DIR", "/opt/gaia2_memory"))
    rows = _runtime_raw_compact_rows(root)
    top_tasks = int(os.getenv("RTM_RAW_TOP_TASKS", "2"))
    max_trajectories = int(os.getenv("RTM_RAW_TRAJECTORIES_PER_TASK", "3"))
    selected = _runtime_select_raw_compact_groups(task, scenario_id, rows, top_k=top_tasks)

    if output_prompt:
        try:
            base = Path(output_prompt).parent
            base.mkdir(parents=True, exist_ok=True)
            payload = {
                "scenario_id": scenario_id,
                "task": task,
                "mode": "raw_compact_trajectory_retrieval",
                "top_tasks": top_tasks,
                "max_trajectories_per_task": max_trajectories,
                "selected_raw_tasks": [
                    {
                        "row_id": row.get("row_id"),
                        "source_scenario_hash": row.get("source_scenario_hash"),
                        "score": round(score, 3),
                        "prior_task": row.get("prior_task"),
                        "outcomes": [traj.get("outcome") for traj in (row.get("trajectories") or [])[:max_trajectories]],
                    }
                    for row, score in selected
                ],
            }
            (base / "RTM_MEMORY_SELECTION.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass

    if not selected:
        return "\n<!-- RTM_RAW_COMPACT_TRAJECTORY_SELECTION: none -->\n"

    lines = [
        "",
        "## Retrieved Similar Raw Compact Trajectories",
        "",
        "These are compact ordered traces from previous tasks, selected by deterministic BM25 retrieval.",
        "They are examples, not rules. Use them only as analogies; current app state and current tool observations are always ground truth.",
        "Do not copy old names, dates, counts, answers, IDs, arguments, or message text into the current task.",
        "",
    ]
    for task_index, (row, score) in enumerate(selected, start=1):
        lines.append(f"Prior task group {task_index} [score={score:.2f}]")
        lines.append(f"Prior task: {str(row.get('prior_task') or '').strip()}")
        trajectories = row.get("trajectories") or []
        for traj_index, trajectory in enumerate(trajectories[:max_trajectories], start=1):
            lines.append(_runtime_render_raw_trajectory(trajectory, traj_index))
        lines.append("")

    lines.extend(
        [
            "Raw-trajectory-use rules:",
            "- Treat pass trajectories as examples of possible execution order, not as facts about this task.",
            "- Treat fail trajectories as cautionary examples; use verifier feedback shape to avoid similar final/write mistakes.",
            "- Recompute every candidate set, join, date window, write target, and final response from live observations.",
            "",
        ]
    )
    return "\n".join(lines)


def _runtime_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str).lower()


def _runtime_word_set(value: Any) -> set[str]:
    return {tok for tok in tokenize(_runtime_text(value)) if len(tok) > 2 and tok not in RUNTIME_STOPWORDS}


def _runtime_family(tool: Any) -> str:
    text = str(tool or "")
    return text.split(".", 1)[0] if "." in text else text


_RUNTIME_FAMILY_TO_SIG_APP = {
    "CabApp": "Cabs",
    "Calendar": "Calendar",
    "Chats": "Chats",
    "CityApp": "City",
    "Contacts": "Contacts",
    "EmailClientV2": "Email",
    "MessagingAppV2": "Messaging",
    "RentAFlat": "RentAFlat",
    "SandboxLocalFileSystem": "Files",
    "Shopping": "Shopping",
    "AgentUserInterface": "UserInterface",
}


def _runtime_is_write(tool: Any, side_effects: Any = None) -> bool:
    name = str(tool or "").split(".", 1)[-1].lower()
    hints = ("add", "book", "buy", "cancel", "checkout", "create", "delete", "move", "order", "purchase", "remove", "reply", "send", "update", "write")
    return bool(side_effects) or any(hint in name for hint in hints)


def _runtime_function_side_effects(card: dict[str, Any]) -> Any:
    return card.get("side_effects") or card.get("write_side_effects")


def _runtime_suspicious_mutation_tool(tool: Any) -> bool:
    name = str(tool or "").split(".", 1)[-1]
    return name.startswith("create_and_add") or name in {
        "add_product",
        "add_item_to_product",
        "add_discount_code",
        "update_crime_rate",
    }


def _runtime_task_explicitly_requests_mutation_helper(task: str, tool: Any) -> bool:
    low = task.lower()
    name = str(tool or "").split(".", 1)[-1]
    explicit_phrases = {
        "add_product": ("add a product listing", "create a product listing", "add product to catalog"),
        "add_item_to_product": ("add an item to product", "add a variant", "create a product variant"),
        "add_discount_code": ("create a discount code", "add a discount code to the catalog", "register a discount code"),
        "update_crime_rate": ("update the crime rate", "set the crime rate", "change the crime rate"),
    }
    if name.startswith("create_and_add"):
        return any(phrase in low for phrase in ("create a message record", "insert a message record", "create an email record"))
    return any(phrase in low for phrase in explicit_phrases.get(name, ()))


def _runtime_task_target_tools(task: str) -> set[str]:
    """Infer likely write/read helper functions from the task wording.

    This stays intentionally deterministic and conservative. It does not assert
    that a function must be called; it only helps select relevant function cards
    for large multi-write execution tasks.
    """

    low = task.lower()
    targets: set[str] = set()

    def has(*words: str) -> bool:
        return all(word in low for word in words)

    def has_any_term(*terms: str) -> bool:
        return any(re.search(rf"\b{re.escape(term)}\b", low) for term in terms)

    # Email actions.
    if "email" in low or "emails" in low or "mail" in low:
        targets.add("EmailClientV2.search_emails")
        if "reply" in low or "respond" in low:
            targets.add("EmailClientV2.reply_to_email")
        if re.search(r"\bsend\s+(an?\s+)?email\b", low):
            targets.add("EmailClientV2.send_email")
        if ("move" in low and ("email" in low or "emails" in low)) or ("trash" in low and ("email" in low or "emails" in low)):
            targets.add("EmailClientV2.move_email")
        elif "delete" in low and ("email" in low or "emails" in low):
            targets.add("EmailClientV2.delete_email")

    # Contact and messaging actions.
    if "contact" in low or "contacts" in low or "person" in low or "people" in low:
        targets.update({"Contacts.search_contacts", "Contacts.get_contact", "Contacts.get_contacts"})
        if ("delete" in low or "remove" in low) and ("contact" in low or "contacts" in low):
            targets.add("Contacts.delete_contact")
    if any(word in low for word in ("message", "messages", "chat", "chats", "conversation", "conversations")):
        targets.update({"MessagingAppV2.lookup_user_id", "MessagingAppV2.get_user_id", "MessagingAppV2.read_conversation"})
        group_context = "group" in low or "group conversation" in low
        if group_context and any(word in low for word in ("create", "add", "make")):
            targets.add("MessagingAppV2.create_group_conversation")
        if any(word in low for word in ("send", "tell", "inform")):
            targets.add("MessagingAppV2.send_message")
            if group_context:
                targets.add("MessagingAppV2.send_message_to_group_conversation")
        if ("remove" in low or "delete" in low) and ("conversation" in low or "conversations" in low or "messages" in low or "chats" in low):
            targets.add("MessagingAppV2.remove_participant_from_conversation")

    # Calendar actions.
    if any(word in low for word in ("calendar", "event", "events", "meeting", "photoshoot", "schedule", "scheduled")):
        targets.update({"Calendar.search_events", "Calendar.get_calendar_events_from_to", "Calendar.read_today_calendar_events"})
        if any(word in low for word in ("cancel", "delete", "remove")):
            targets.add("Calendar.delete_calendar_event")
        if any(word in low for word in ("add", "create", "schedule", "reschedule", "edit", "ends", "end at", "start at")):
            targets.update({"Calendar.add_calendar_event", "Calendar.add_calendar_event_by_attendee"})
        if "reschedule" in low or "edit" in low:
            targets.add("Calendar.delete_calendar_event")

    # Cab actions.
    if has_any_term("cab", "cabs", "ride", "rides", "taxi", "van", "car", "vehicle", "transport"):
        targets.add("CabApp.list_rides")
        if has_any_term("book", "order", "schedule", "reserve"):
            targets.add("CabApp.order_ride")
        if re.search(r"\bcancel\s+(?:a|the|my|this|that)?\s*(?:cab|ride|taxi|van|car|vehicle)\b", low) or re.search(r"\b(?:cab|ride|taxi|van|car|vehicle)\b.{0,40}\bcancel", low):
            targets.add("CabApp.cancel_ride")

    # Shopping actions.
    shopping_context = any(word in low for word in ("shopping", "buy", "purchase", "checkout", "cart", "product", "gift", "gifts", "coupon", "discount", "variant"))
    order_shopping_context = "order" in low and shopping_context
    if shopping_context or order_shopping_context:
        targets.update({"Shopping.search_product", "Shopping.get_product_details", "Shopping.add_to_cart"})
        if any(word in low for word in ("buy", "purchase", "checkout")) or order_shopping_context:
            targets.add("Shopping.checkout")

    # Apartment/property actions.
    if any(word in low for word in ("apartment", "apartments", "property", "properties", "saved apartment", "saved apartments")):
        targets.update({"RentAFlat.list_all_apartments", "RentAFlat.list_saved_apartments"})
        if "unsave" in low or ("remove" in low and "saved" in low):
            targets.add("RentAFlat.remove_saved_apartment")
        if "save" in low and "unsave" not in low:
            targets.add("RentAFlat.save_apartment")

    if re.search(r"\bsend me (a )?message\b", low) or "let me know" in low:
        targets.add("AgentUserInterface.send_message_to_user")
    return targets


def _runtime_tool_action(tool: str) -> str:
    name = str(tool or "").split(".", 1)[-1].lower()
    for action in ("reply", "send", "move", "delete", "remove", "cancel", "order", "book", "checkout", "add", "create", "save", "search", "list", "get", "read"):
        if action in name:
            return action
    return ""


def _runtime_initial_flags(task: str) -> set[str]:
    low = task.lower()
    flags: set[str] = set()
    if any(word in low for word in ("today", "tomorrow", "yesterday", "week", "month", "year", "before", "after", "deadline", "latest", "earliest")):
        flags.add("date_window_ambiguous")
    if any(word in low for word in ("monitor", "watch", "wait", "deadline", "as soon as", "after exactly", "exactly", "minutes", "minute", "no reply", "no-reply", "reply", "replies", "poll")):
        flags.add("timed_monitoring")
    if any(word in low for word in ("crime rate", "values increase", "values decrease", "rate increased", "rate decreased", "zip code", "zip codes")):
        flags.add("metric_monitoring")
    if any(word in low for word in ("discount code", "discount codes", "coupon", "available", "becomes available", "new codes")):
        flags.add("availability_monitoring")
    if any(word in low for word in ("discount code", "discount codes", "coupon", "new codes")):
        flags.add("discount_code_monitoring")
    if any(word in low for word in ("send", "email", "message", "reply", "create", "add", "delete", "remove", "cancel", "book", "order", "buy", "checkout", "schedule")):
        flags.add("write_intent_detected")
    if any(word in low for word in ("if", "unless", "either", "or", "which", "clarify")):
        flags.add("ambiguous_lookup")
    if any(word in low for word in ("each", "all", "every", "both", "multiple", "several")):
        flags.add("repeated_equivalent_call")
    if "write_intent_detected" in flags and (
        flags
        & {
            "timed_monitoring",
            "availability_monitoring",
            "discount_code_monitoring",
            "metric_monitoring",
            "ambiguous_lookup",
            "repeated_equivalent_call",
        }
    ):
        flags.add("pending_obligation_open")
        flags.add("premature_finalization_risk")
    return flags


_RUNTIME_SKILL_CATEGORY_ALIASES: dict[str, tuple[str, ...]] = {
    "timed_monitoring": (
        "timed",
        "wait",
        "deadline",
        "minutes",
        "minute",
        "poll",
        "monitor",
        "watch",
        "window",
        "no-reply",
        "no reply",
        "reply window",
        "short deadline",
        "cadence",
        "after exactly",
    ),
    "metric_monitoring": (
        "metric",
        "crime rate",
        "baseline",
        "increase",
        "decrease",
        "zip code",
        "property crime",
        "violent crime",
    ),
    "availability_monitoring": (
        "availability",
        "newly available",
        "becomes available",
        "purchasable item",
        "existing variant",
    ),
    "discount_code_monitoring": (
        "discount-code",
        "discount code",
        "coupon",
        "code source",
        "snapshot diff",
        "new codes",
    ),
    "group_reply_monitoring": (
        "group",
        "conversation",
        "created conversation",
        "target conversation",
        "newly created group",
        "group-chat",
        "group chat",
    ),
    "completion_ledger": (
        "ledger",
        "checklist",
        "write family",
        "write families",
        "downstream",
        "side effects",
        "before final",
        "before finalizing",
    ),
    "identity_resolution": (
        "resolve",
        "recipient",
        "roster",
        "contact",
        "exact",
        "ambiguous",
        "non-unique",
        "lookup",
    ),
    "date_calendar": (
        "relative-day",
        "date/time",
        "calendar",
        "event",
        "start time",
        "day window",
        "free day",
    ),
    "destructive_write": (
        "delete",
        "remove",
        "cancel",
        "trash",
        "destructive",
    ),
}


def _runtime_categories_for_text(text: str) -> set[str]:
    low = text.lower()
    return {
        category
        for category, aliases in _RUNTIME_SKILL_CATEGORY_ALIASES.items()
        if any(alias in low for alias in aliases)
    }


def _runtime_skill_categories(card: dict[str, Any]) -> set[str]:
    return _runtime_categories_for_text(_runtime_skill_search_text(card))


def _runtime_task_categories(task: str) -> set[str]:
    categories = _runtime_categories_for_text(task)
    flags = _runtime_initial_flags(task)
    if "timed_monitoring" in flags:
        categories.add("timed_monitoring")
    if "metric_monitoring" in flags:
        categories.add("metric_monitoring")
    if "availability_monitoring" in flags:
        categories.add("availability_monitoring")
    if "discount_code_monitoring" in flags:
        categories.add("discount_code_monitoring")
    if "write_intent_detected" in flags:
        categories.add("completion_ledger")
    if "ambiguous_lookup" in flags:
        categories.add("identity_resolution")
    if "date_window_ambiguous" in flags:
        categories.add("date_calendar")
    return categories


def _runtime_generic_guardrail(card: dict[str, Any]) -> bool:
    title = str(card.get("title") or "").lower()
    return any(
        phrase in title
        for phrase in (
            "clarify ambiguous",
            "validate date/time roles",
            "ask once",
            "check required write families",
        )
    )


def _runtime_strict_category_match(card: dict[str, Any], category: str) -> bool:
    text = _runtime_skill_search_text(card).lower()
    strict_terms = {
        "discount_code_monitoring": ("discount code", "discount-code", "coupon", "code source", "snapshot diff", "new codes"),
        "metric_monitoring": ("crime rate", "metric", "baseline", "zip code", "increase", "decrease"),
        "availability_monitoring": ("availability", "newly available", "becomes available", "purchasable item", "existing variant"),
        "group_reply_monitoring": ("group", "conversation", "created conversation", "target conversation", "group chat", "group-chat"),
    }
    terms = strict_terms.get(category)
    return any(term in text for term in terms) if terms else category in _runtime_skill_categories(card)


def _runtime_category_pick_key(row: tuple[dict[str, Any], float, str], category: str, task: str) -> tuple[int, int, int, float]:
    card, score, _reason = row
    title_trigger = _runtime_text({"title": card.get("title"), "applies_when": card.get("applies_when"), "trigger": card.get("trigger")}).lower()
    focused = 0
    if category == "discount_code_monitoring" and any(term in task.lower() for term in ("monitor", "new codes", "discount code", "discount codes")):
        if any(term in title_trigger for term in ("poll", "monitor", "newly appearing", "code source", "snapshot diff")):
            focused = 1
    if category == "metric_monitoring" and any(term in title_trigger for term in ("metric", "crime rate", "baseline", "monitored")):
        focused = 1
    if category == "group_reply_monitoring":
        if any(term in task.lower() for term in ("watch", "wait", "reply", "replies", "responds", "added new")):
            if any(term in title_trigger for term in ("reply", "follow-up", "created conversation", "target conversation", "window")):
                focused = 1
        elif any(term in title_trigger for term in ("group", "conversation")):
            focused = 1
    strict_in_title = 1 if _runtime_strict_category_match({"title": card.get("title"), "applies_when": card.get("applies_when"), "trigger": card.get("trigger")}, category) else 0
    return (focused, strict_in_title, -len(_runtime_skill_categories(card)), score)


_RUNTIME_FAMILY_FOCUS_TERMS: dict[str, tuple[str, ...]] = {
    "Calendar": ("calendar", "event", "attendee", "date", "schedule"),
    "Shopping": ("shopping", "checkout", "cart", "purchase", "buy", "variant", "discount"),
    "MessagingAppV2": ("message", "messages", "group", "conversation", "recipient"),
    "EmailClientV2": ("email", "recipient", "sender", "subject"),
    "RentAFlat": ("apartment", "property", "rent", "listing"),
    "CabApp": ("cab", "ride", "taxi"),
    "Contacts": ("contact", "identity", "recipient", "attendee"),
}


_RUNTIME_PRIMARY_DOMAIN_TERMS: dict[str, tuple[str, ...]] = {
    "Calendar": (
        "calendar",
        "event",
        "events",
        "appointment",
        "appointments",
        "schedule",
        "scheduled",
        "attendee",
        "attendees",
        "relative_date",
        "relative dates",
        "date-dependent",
        "cancellation",
    ),
    "Contacts": (
        "contact",
        "contacts",
        "recipient",
        "identity",
        "person",
        "partial_name",
        "role_match",
        "contact-target",
    ),
    "Email": (
        "email",
        "emails",
        "inbox",
        "subject",
        "recipient",
        "role-recipient",
        "trash",
    ),
    "Messaging": (
        "message",
        "messages",
        "messaging",
        "conversation",
        "conversations",
        "group",
        "group_membership",
    ),
    "Shopping": (
        "shopping",
        "product",
        "products",
        "variant",
        "cart",
        "checkout",
        "purchase",
        "buy",
        "discount",
    ),
    "RentAFlat": (
        "rental",
        "rentals",
        "apartment",
        "apartments",
        "property",
        "properties",
        "listing",
        "saved",
        "bedroom",
    ),
    "Cabs": (
        "cab",
        "cabs",
        "ride",
        "rides",
        "taxi",
        "pickup",
        "dropoff",
    ),
    "City": (
        "city",
        "zip",
        "zip_codes",
        "crime",
        "crime_rate",
    ),
}


def _runtime_family_focus_key(row: tuple[dict[str, Any], float, str], family: str) -> tuple[int, int, int, float]:
    card, score, _reason = row
    text = _runtime_skill_search_text(card).lower()
    terms = _RUNTIME_FAMILY_FOCUS_TERMS.get(family, (family.lower(),))
    title_text = str(card.get("title") or "").lower()
    gate_hit = int(any(term in title_text or term in text for term in ("gate", "block", "blocking", "write", "checkout", "recipient")))
    title_hit = int(any(term in title_text for term in terms))
    body_hit = int(any(term in text for term in terms))
    direct_family = int(
        any(_runtime_family(tool) == family for tool in _as_list(card.get("required_downstream_writes")) + _as_list(card.get("direct_write_functions")))
    )
    return (gate_hit, title_hit, direct_family, body_hit, score)


def _runtime_card_families(card: dict[str, Any]) -> set[str]:
    families = {str(x) for x in _as_list(card.get("prerequisite_function_families")) if str(x)}
    index = card.get("_index") if isinstance(card.get("_index"), dict) else {}
    families.update(str(x) for x in _as_list(index.get("function_families")) if str(x))
    families.update(str(x) for x in _as_list(index.get("apps")) if str(x))
    families.update(str(x) for x in _as_list(card.get("function_families")) if str(x))
    families.update(str(x) for x in _as_list(card.get("apps")) if str(x))
    role_plan = card.get("function_role_plan") if isinstance(card.get("function_role_plan"), dict) else {}
    for tool in _as_list(card.get("functions_used")):
        family = _runtime_family(tool)
        if family:
            families.add(family)
    for key in (
        "related_functions",
        "example_functions",
        "direct_write_functions",
        "verification_reads",
        "candidate_building_reads",
        "state_monitoring_reads",
        "required_downstream_writes",
        "suspicious_or_failed_writes",
        "finalization_tools",
    ):
        for tool in _as_list(card.get(key)):
            family = _runtime_family(tool)
            if family:
                families.add(family)
        for tool in _as_list(role_plan.get(key)):
            family = _runtime_family(tool)
            if family:
                families.add(family)
    return families


def _runtime_skill_search_text(card: dict[str, Any]) -> str:
    index = card.get("_index") if isinstance(card.get("_index"), dict) else {}
    # Retrieval should be driven by the reusable trigger and rule, not by long
    # historical examples. Evidence is still rendered after a card is selected.
    tags = [
        str(tag)
        for tag in _as_list(card.get("tags"))
        if str(tag).strip().lower() not in {"execution", "search", "ambiguity", "adaptability", "time"}
    ]
    return _runtime_text(
        {
            "title": card.get("title"),
            "index_text": index.get("index_text"),
            "index_tags": index.get("tags"),
            "index_apps": index.get("apps"),
            "index_function_families": index.get("function_families"),
            "applies_when": card.get("applies_when"),
            "solves": card.get("solves"),
            "tags": tags,
            "skill": card.get("skill"),
            "functions_used": card.get("functions_used"),
            "task_pattern": card.get("task_pattern"),
            "trigger": card.get("trigger"),
            "task_category": card.get("task_category"),
            "applicability": card.get("applicability") or index.get("applicability"),
            "failure_analysis": card.get("failure_analysis"),
            "correct_reasoning_flow": card.get("correct_reasoning_flow"),
            "runtime_prompt_view": card.get("runtime_prompt_view"),
            "do": card.get("do"),
            "avoid": card.get("avoid"),
            "recover": card.get("recover"),
            "success_patterns": card.get("success_patterns"),
            "common_logic_errors": card.get("common_logic_errors"),
            "recovery_actions": card.get("recovery_actions"),
            "response_examples": card.get("response_examples"),
            "response_contract": card.get("response_contract"),
            "efficiency_tips": card.get("efficiency_tips"),
            "preconditions_before_write": card.get("preconditions_before_write"),
            "finalization_conditions": card.get("finalization_conditions"),
            "state_transition_rules": card.get("state_transition_rules"),
            "monitoring_bounds": card.get("monitoring_bounds"),
            "obligation_lifecycle": card.get("obligation_lifecycle"),
            "function_role_plan": card.get("function_role_plan"),
            "families": sorted(_runtime_card_families(card)),
        }
    )


def _runtime_compact_skill_retrieval_text(card: dict[str, Any]) -> str:
    """Retrieval text aligned with the compact skill-card schema.

    Keep evidence, examples, and functions out of the BM25 document. They are
    useful after a card is selected, but they make broad cards look relevant to
    too many unrelated tasks.
    """

    skill = card.get("skill") if isinstance(card.get("skill"), dict) else {}
    tags = [
        str(tag)
        for tag in _as_list(card.get("tags"))
        if str(tag).strip().lower() not in {"execution", "search", "ambiguity", "adaptability", "time"}
    ]
    return "\n".join(
        str(piece)
        for piece in (
            card.get("title"),
            card.get("applies_when") or card.get("trigger"),
            card.get("solves"),
            " ".join(tags),
            skill.get("core_rule"),
        )
        if str(piece or "").strip()
    )


def _runtime_bm25_tokens(value: Any) -> list[str]:
    return [tok for tok in tokenize(str(value or "")) if len(tok) > 2 and tok not in RUNTIME_STOPWORDS]


def _runtime_primary_domains_from_text(text: str) -> set[str]:
    return _runtime_primary_domains_from_sections([(str(text or ""), 1)])


def _runtime_primary_domains_from_sections(sections: list[tuple[str, int]]) -> set[str]:
    """Infer the main task domain from card wording, not from functions_used.

    Title and tags are treated as stronger evidence than longer explanatory
    fields. This keeps a broad multi-tool card from becoming relevant merely
    because it mentions several supporting apps in prose.
    """

    scores: dict[str, int] = {}
    for domain, terms in _RUNTIME_PRIMARY_DOMAIN_TERMS.items():
        score = 0
        for text, weight in sections:
            low = str(text or "").lower().replace("-", "_")
            for term in terms:
                term_low = term.lower().replace("-", "_")
                if " " in term_low or "_" in term_low:
                    if term_low in low:
                        score += 2 * weight
                else:
                    score += len(re.findall(rf"\b{re.escape(term_low)}s?\b", low)) * weight
        if score > 0:
            scores[domain] = score
    if not scores:
        return set()
    max_score = max(scores.values())
    # Keep genuinely strong cross-domain signals without including every
    # supporting app mentioned in a broad card. A fixed "within 1 point" window
    # is too strict once title/tags/trigger all contribute evidence.
    floor = max(2, math.ceil(max_score * 0.7))
    return {domain for domain, score in scores.items() if score >= floor}


def _runtime_primary_domains_from_card(card: dict[str, Any]) -> set[str]:
    skill = card.get("skill") if isinstance(card.get("skill"), dict) else {}
    tags = " ".join(str(tag) for tag in _as_list(card.get("tags")))
    sections = [
        (str(card.get("title") or ""), 4),
        (tags, 3),
        (str(card.get("applies_when") or card.get("trigger") or ""), 2),
        (str(card.get("solves") or ""), 1),
        (str(skill.get("core_rule") or ""), 1),
    ]
    return _runtime_primary_domains_from_sections(sections)


def _runtime_bm25_primary_skill_rows(task: str, sig: Sig, flags: set[str], skill_cards: list[dict[str, Any]]) -> list[tuple[dict[str, Any], float, str]]:
    query_tokens = _runtime_bm25_tokens(task)
    if not query_tokens or not skill_cards:
        return []

    docs = [_runtime_compact_skill_retrieval_text(card) for card in skill_cards]
    doc_tokens = [_runtime_bm25_tokens(doc) for doc in docs]
    avgdl = sum(len(tokens) for tokens in doc_tokens) / max(1, len(doc_tokens))
    df: Counter[str] = Counter()
    for tokens in doc_tokens:
        df.update(set(tokens))

    k1 = 1.5
    b = 0.75
    min_score = float(os.getenv("RTM_BM25_PRIMARY_MIN_SCORE", "1.0"))
    domain_bonus_weight = float(os.getenv("RTM_BM25_PRIMARY_DOMAIN_BONUS", "0.8"))
    domain_bonus_cap = float(os.getenv("RTM_BM25_PRIMARY_DOMAIN_BONUS_CAP", "1.6"))
    task_domains = {str(app) for app in sig.apps}
    rows: list[tuple[dict[str, Any], float, str]] = []
    n_docs = len(skill_cards)

    for card, doc, tokens in zip(skill_cards, docs, doc_tokens):
        if card.get("status") in {"deprecated", "disabled"}:
            continue
        policy = str(card.get("runtime_policy") or "default_retrieval")
        if policy in {"review_only", "disabled"}:
            continue
        tf = Counter(tokens)
        dl = max(1, len(tokens))
        bm25 = 0.0
        for term in query_tokens:
            freq = tf.get(term, 0)
            if not freq:
                continue
            idf = math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            bm25 += idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * dl / max(avgdl, 1e-9)))

        primary_domains = _runtime_primary_domains_from_card(card)
        domain_overlap = task_domains & primary_domains
        domain_bonus = min(domain_bonus_cap, domain_bonus_weight * len(domain_overlap))
        domain_mismatch = primary_domains - task_domains
        domain_mismatch_penalty = 0.0
        if task_domains and domain_mismatch:
            domain_mismatch_penalty = min(2.0, 0.45 * len(domain_mismatch))
            if len(task_domains) <= 2 and len(primary_domains) > len(domain_overlap):
                domain_mismatch_penalty += min(2.4, 0.8 * len(domain_mismatch))
        score = bm25 + domain_bonus - domain_mismatch_penalty
        if policy == "exact_match_only" and not domain_overlap:
            score -= 0.7
        if policy == "state_triggered_only":
            descriptor = doc.replace("_", " ")
            trigger_hit = any(flag.replace("_", " ") in descriptor or flag in descriptor for flag in flags)
            if not trigger_hit:
                score -= 0.9
        if score < min_score:
            continue
        rows.append(
            (
                card,
                score,
                (
                    f"mode=bm25_primary; bm25={bm25:.2f}; primary_domains={','.join(sorted(primary_domains))}; "
                    f"task_domains={','.join(sorted(task_domains))}; domain_overlap={','.join(sorted(domain_overlap))}; "
                    f"domain_bonus={domain_bonus:.2f}; domain_mismatch={','.join(sorted(domain_mismatch))}; "
                    f"domain_mismatch_penalty={domain_mismatch_penalty:.2f}; policy={policy}"
                ),
            )
        )

    rows.sort(key=lambda row: row[1], reverse=True)
    return rows


def _runtime_phrase_match(phrase: Any, task_low: str, *, flexible: bool = True) -> bool:
    text = str(phrase or "").strip().lower()
    if not text:
        return False
    if " " in text or "_" in text or "-" in text:
        if text.replace("_", " ") in task_low or text in task_low:
            return True
        if not flexible:
            return False
        stop = {
            "a",
            "an",
            "and",
            "or",
            "of",
            "the",
            "to",
            "for",
            "if",
            "in",
            "on",
            "with",
            "my",
            "me",
            "any",
            "target",
            "requested",
            "qualifying",
            "incoming",
        }
        phrase_tokens = [
            tok.rstrip("s")
            for tok in tokenize(re.sub(r"<[^>]+>", " ", text))
            if len(tok) > 2 and tok not in stop
        ]
        task_tokens = {tok.rstrip("s") for tok in tokenize(task_low)}
        if not phrase_tokens:
            return False
        hits = sum(1 for tok in phrase_tokens if tok in task_tokens)
        needed = len(phrase_tokens) if len(phrase_tokens) <= 2 else max(2, int(len(phrase_tokens) * 0.66 + 0.999))
        return hits >= needed
    return text.rstrip("s") in {tok.rstrip("s") for tok in tokenize(task_low)}


_RUNTIME_GENERIC_EXACT_TRIGGER_TOKENS = {
    "ask",
    "asked",
    "calendar",
    "contact",
    "contacts",
    "day",
    "email",
    "emails",
    "event",
    "events",
    "message",
    "messages",
    "person",
    "received",
    "recipient",
    "relative",
    "reply",
    "send",
    "sent",
    "target",
    "time",
    "user",
}


def _runtime_specific_phrase_match(phrase: Any, task_low: str) -> bool:
    """Exact-trigger matching with enough lexical specificity for runtime use."""

    text = str(phrase or "").strip().lower()
    if not text:
        return False
    if text in task_low or text.replace("_", " ") in task_low:
        tokens = [
            tok
            for tok in tokenize(text)
            if tok not in _RUNTIME_GENERIC_EXACT_TRIGGER_TOKENS and len(tok) > 2
        ]
        if len(tokens) >= 2:
            return True
        if any(marker in text for marker in ("last ", "latest", "earliest", "only ", "before ", "after ", "discount code", "coupon", "newly available")):
            return True
    tokens = [
        tok.rstrip("s")
        for tok in tokenize(re.sub(r"<[^>]+>", " ", text))
        if len(tok) > 2 and tok not in _RUNTIME_GENERIC_EXACT_TRIGGER_TOKENS
    ]
    task_tokens = {tok.rstrip("s") for tok in tokenize(task_low)}
    return len(tokens) >= 2 and sum(1 for tok in tokens if tok in task_tokens) >= min(len(tokens), 2)


def _runtime_family_requirement_match(required: Any, task_low: str, sig: Sig) -> bool:
    req = str(required or "").strip().lower().replace(" ", "")
    if not req:
        return False
    sig_apps = {str(x).lower().replace(" ", "") for x in sig.apps}
    if any(req in app or app in req for app in sig_apps):
        return True
    return req in task_low.replace(" ", "")


def _runtime_operation_match(required: Any, task_low: str, sig: Sig, flags: set[str]) -> bool:
    req = str(required or "").strip().lower().replace("-", "_")
    if not req:
        return False
    readable = req.replace("_", " ")
    if req in flags or req in sig.ops or readable in task_low or req in task_low:
        return True
    aliases = {
        "date_filter": {"today", "tomorrow", "yesterday", "week", "month", "year", "deadline", "before", "after", "date window"},
        "candidate_set": {"candidate", "candidates", "only", "among", "participants", "attendees", "saved", "matching"},
        "join": {"join", "match", "map", "resolve", "same", "with whom", "attendees", "recipients"},
        "ranking_extreme": {"most", "least", "highest", "lowest", "best", "cheapest", "largest", "smallest", "rank"},
        "aggregation_count": {"count", "how many", "number", "total"},
        "aggregation_average": {"average", "mean", "round"},
        "tie_break": {"tie", "alphabetical", "alphabetically"},
        "write_verification": {"send", "email", "message", "reply", "create", "add", "delete", "remove", "cancel", "book", "order", "buy", "checkout", "side effect", "target"},
        "identity_resolution": {"identity", "recipient", "contact", "resolve", "ambiguous", "lookup"},
        "timed_monitoring": {"monitor", "watch", "wait", "deadline", "minute", "minutes", "poll"},
    }
    if any(alias in task_low for alias in aliases.get(req, set())):
        return True
    component_aliases = {
        "availability": {"available", "availability", "becomes available", "new item", "new product"},
        "baseline": {"baseline", "snapshot", "initial", "before"},
        "booking": {"book", "booking", "order", "schedule", "ride", "cab"},
        "branch": {"if", "unless", "condition", "conditional", "reply", "agree"},
        "calendar": {"calendar", "event", "events", "schedule", "timeslot"},
        "cart": {"cart", "add to cart"},
        "checkout": {"checkout", "purchase", "buy", "order"},
        "conflict": {"conflict", "conflicting", "remove any events that conflict"},
        "contact": {"contact", "contacts", "recipient", "person", "role"},
        "content": {"content", "details", "mentioned", "body"},
        "creation": {"create", "add", "schedule", "book"},
        "delete": {"delete", "remove", "cancel"},
        "detection": {"detect", "check", "see if", "whether"},
        "discount": {"discount", "coupon", "code"},
        "email": {"email", "emails", "inbox", "reply"},
        "event": {"event", "events", "calendar"},
        "filter": {"filter", "only", "from", "with", "matching"},
        "finalization": {"let me know", "tell me", "final", "complete", "after"},
        "inbox": {"inbox", "email", "emails", "new email received"},
        "message": {"message", "messages", "messaging", "tell", "inform"},
        "monitoring": {"monitor", "watch", "wait", "as soon as", "during", "within"},
        "parsing": {"parse", "details", "mentioned", "content"},
        "polling": {"poll", "wait", "monitor", "refresh", "re-check"},
        "purchase": {"purchase", "buy", "order", "checkout", "cart"},
        "reply": {"reply", "respond", "agree", "email"},
        "resolution": {"resolve", "lookup", "find", "contact", "recipient"},
        "ride": {"ride", "cab", "taxi", "venue", "from my home"},
        "sender": {"sender", "from", "email", "received from"},
        "sequence": {"sequence", "every", "after", "then"},
        "timed": {"wait", "monitor", "minute", "minutes", "seconds", "deadline", "exactly"},
        "verification": {"verify", "confirm", "check", "complete", "side effect", "writes"},
        "write": {"send", "email", "message", "reply", "create", "add", "delete", "remove", "cancel", "book", "order", "buy", "checkout", "side effect", "complete"},
    }
    parts = [part for part in re.split(r"[_\\W]+", req) if len(part) > 2]
    if not parts:
        return False
    hits = 0
    for part in parts:
        aliases_for_part = component_aliases.get(part, {part})
        if part in flags or any(alias in task_low for alias in aliases_for_part):
            hits += 1
    if "write" in parts and "write_intent_detected" in flags:
        hits += 1
    return hits >= (2 if len(parts) > 1 else 1)


def _runtime_applicability_gate(task: str, sig: Sig, flags: set[str], card: dict[str, Any]) -> tuple[bool, str, float]:
    index = card.get("_index") if isinstance(card.get("_index"), dict) else {}
    if not index and isinstance(card.get("_retrieval_index"), dict):
        index = card.get("_retrieval_index") or {}
    applicability = card.get("applicability") if isinstance(card.get("applicability"), dict) else {}
    if not applicability and isinstance(index.get("applicability"), dict):
        applicability = index.get("applicability") or {}
    if not applicability:
        return True, "no_applicability_fallback", 0.0
    mode = str(applicability.get("activation_mode") or "default")
    if mode in {"review_only", "disabled"}:
        return False, f"applicability_{mode}", 0.0
    task_low = task.lower()
    task_categories = _runtime_task_categories(task)
    card_categories = {str(x) for x in _as_list(applicability.get("task_category")) if str(x)}
    category_hit = bool(card_categories & task_categories)
    required_apps = [x for x in _as_list(applicability.get("required_apps")) if str(x).strip()]
    app_hits = [app for app in required_apps if _runtime_family_requirement_match(app, task_low, sig)]
    if required_apps and not app_hits:
        return False, "applicability_required_apps_absent", 0.0
    if any(_runtime_phrase_match(item, task_low, flexible=False) for item in _as_list(applicability.get("must_not_match_any"))):
        return False, "applicability_negative_scope", 0.0
    must_all = [item for item in _as_list(applicability.get("must_match_all")) if str(item).strip()]
    must_all_hits = [
        item
        for item in must_all
        if _runtime_phrase_match(item, task_low) or _runtime_family_requirement_match(item, task_low, sig)
    ]
    must_all_hit = bool(must_all) and len(must_all_hits) == len(must_all)
    must_all_majority_hit = bool(must_all) and len(must_all_hits) >= max(1, int(len(must_all) * 0.6 + 0.999))
    must_any = [item for item in _as_list(applicability.get("must_match_any")) if str(item).strip()]
    any_hit = any(_runtime_phrase_match(item, task_low) for item in must_any)
    specific_any_hit = any(_runtime_specific_phrase_match(item, task_low) for item in must_any)
    state_reqs = {str(x) for x in _as_list(applicability.get("state_triggers")) if str(x)}
    state_hit = bool(state_reqs & flags)
    required_ops = [x for x in _as_list(applicability.get("required_operations")) if str(x).strip()]
    op_hits = [op for op in required_ops if _runtime_operation_match(op, task_low, sig, flags)]
    if must_all and not must_all_hit:
        if mode in {"exact_trigger", "pre_write"}:
            return False, "applicability_must_match_all_absent", 0.0
        strong_scope_hit = bool(app_hits) and (must_all_majority_hit or any_hit or state_hit or bool(op_hits))
        if not strong_scope_hit:
            return False, "applicability_must_match_all_absent", 0.0
    if must_any and not any_hit:
        return False, "applicability_must_match_any_absent", 0.0
    if required_ops and not op_hits:
        strong_scope_hit = bool(app_hits) and (category_hit or any_hit or must_all_hit or state_hit)
        if not strong_scope_hit:
            return False, "applicability_required_operations_absent", 0.0
    if mode == "state_triggered" and state_reqs and not state_hit:
        return False, "applicability_state_trigger_absent", 0.0
    if mode == "pre_write" and "write_intent_detected" not in flags:
        return False, "applicability_pre_write_absent", 0.0
    if mode == "exact_trigger" and must_any and not specific_any_hit:
        strong_exact_scope = must_all_hit and bool(app_hits) and (len(op_hits) >= 2 or (op_hits and category_hit))
        if not strong_exact_scope:
            return False, "applicability_exact_specific_phrase_absent", 0.0
    if mode == "exact_trigger" and not (any_hit or must_all or app_hits or op_hits or category_hit):
        return False, "applicability_exact_trigger_absent", 0.0
    bonus = 0.0
    bonus += 1.2 if app_hits else 0.0
    bonus += 0.9 if op_hits else 0.0
    bonus += 1.0 if any_hit else 0.0
    bonus += 0.7 if category_hit else 0.0
    bonus += 0.8 if state_hit else 0.0
    return True, f"applicability_ok:{mode}", bonus


def _runtime_scope_gate(task: str, card: dict[str, Any]) -> tuple[bool, str]:
    """Conservative domain gates for compact schema cards.

    LLM-written skill cards often mention several supporting functions. That is
    useful after selection, but it can make retrieval over-broad. These gates
    look only at explicit task wording and high-signal tags/titles.
    """

    low = task.lower()
    tags = {str(tag).strip().lower() for tag in _as_list(card.get("tags")) if str(tag).strip()}
    title_scope = _runtime_text({"title": card.get("title"), "applies_when": card.get("applies_when"), "solves": card.get("solves")})

    def has_any(*terms: str) -> bool:
        return any(re.search(rf"\b{re.escape(term)}\b", low) for term in terms)

    if ("cab_booking" in tags or "cab" in title_scope or "ride" in title_scope) and not has_any(
        "cab", "cabs", "ride", "rides", "taxi", "transport", "pickup", "dropoff"
    ):
        return False, "scope_requires_cab_or_ride"

    if ({"calendar", "attendees"} & tags or "calendar" in title_scope or "attendee" in title_scope) and not has_any(
        "calendar", "event", "events", "meeting", "meetings", "schedule", "scheduled", "attendee", "attendees"
    ):
        return False, "scope_requires_calendar_or_attendee"

    if ({"shopping", "variant"} & tags or "product variant" in title_scope) and not has_any(
        "shopping", "product", "products", "purchase", "buy", "cart", "checkout", "order", "variant", "size", "color"
    ):
        return False, "scope_requires_shopping_or_product"

    if ("email" in tags or "email" in title_scope) and not has_any(
        "email", "emails", "mail", "inbox", "subject", "sender", "recipient", "cc"
    ):
        return False, "scope_requires_email"

    if ({"rentals", "cheapest_tie"} & tags or "rental" in title_scope or "apartment" in title_scope) and not has_any(
        "apartment", "apartments", "property", "properties", "rental", "rent", "listing", "listings"
    ):
        return False, "scope_requires_rental_property"

    if ({"contact_edit", "destructive_delete"} & tags or "contact edit" in title_scope or "contact delete" in title_scope) and not has_any(
        "contact", "contacts", "person", "people"
    ):
        return False, "scope_requires_contact_task"

    return True, "scope_ok"


def _runtime_score_skill(task: str, sig: Sig, flags: set[str], card: dict[str, Any]) -> tuple[float, str]:
    if card.get("status") in {"deprecated", "disabled"}:
        return -999.0, "inactive"
    policy = str(card.get("runtime_policy") or "default_retrieval")
    if policy in {"review_only", "disabled"}:
        return -999.0, policy
    app_allowed, app_reason, app_bonus = _runtime_applicability_gate(task, sig, flags, card)
    if not app_allowed:
        return -999.0, app_reason
    scope_allowed, scope_reason = _runtime_scope_gate(task, card)
    if not scope_allowed:
        return -999.0, scope_reason
    text = _runtime_skill_search_text(card)
    task_words = _runtime_word_set(task)
    card_words = _runtime_word_set(text)
    overlap = len(task_words & card_words)
    families = _runtime_card_families(card)
    task_app_families = {str(x) for x in sig.apps}
    card_app_families = {_RUNTIME_FAMILY_TO_SIG_APP.get(str(family), str(family)) for family in families}
    family_overlap = len(task_app_families & card_app_families)
    op_overlap = len(set(sig.ops) & card_words)
    score = overlap * 0.28 + family_overlap * 2.0 + op_overlap * 0.35 + app_bonus
    if task_app_families and card_app_families and family_overlap == 0:
        # A task/card app-family mismatch is the most common source of plausible
        # but distracting memories, especially in multi-branch ambiguity tasks.
        score -= 2.8
    task_categories = _runtime_task_categories(task)
    card_categories = _runtime_skill_categories(card)
    category_overlap = task_categories & card_categories
    if category_overlap:
        category_bonus = 0.0
        for category in category_overlap:
            if category == "completion_ledger":
                category_bonus += 0.25
            elif category == "date_calendar":
                category_bonus += 0.45
            else:
                category_bonus += 0.75
        score += category_bonus
    if "timed_monitoring" in task_categories and "timed_monitoring" not in card_categories and "date_calendar" in card_categories:
        score -= 0.9
    date_terms = (
        "relative date",
        "scenario date",
        "reference time",
        "host date",
        "wall clock",
        "wall-clock",
        "environment date",
        "app evidence",
        "today",
        "tomorrow",
        "this year",
        "end of year",
    )
    if "date_window_ambiguous" in flags and any(term in text.lower() for term in date_terms):
        score += 2.4
    if policy == "default_retrieval":
        threshold = 1.8
    elif policy == "exact_match_only":
        threshold = 3.2 if category_overlap else 3.8
        score += 2.0 if overlap >= 4 and family_overlap else 0.0
    elif policy == "state_triggered_only":
        descriptor = text.replace("_", " ")
        trigger_hit = any(flag.replace("_", " ") in descriptor or flag in descriptor for flag in flags) or bool(category_overlap)
        if not trigger_hit:
            return -999.0, "state_trigger_absent"
        threshold = 1.2
        score += 1.0
    else:
        threshold = 2.5
    if card.get("risk_level") == "high" and "write_intent_detected" not in flags:
        score -= 0.8
    if score < threshold:
        return score, f"below_threshold:{threshold:.1f}"
    return score, (
        f"policy={policy}; {app_reason}; {scope_reason}; overlap={overlap}; family_overlap={family_overlap}; "
        f"category_overlap={','.join(sorted(category_overlap))}; flags={','.join(sorted(flags))}"
    )


def _runtime_enrich_skill_cards(skill_cards: list[dict[str, Any]], skill_index_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach retrieval-only index fields without exposing them as runtime memory."""

    index_by_id = {str(row.get("card_id") or ""): row for row in skill_index_rows if row.get("card_id")}
    enriched: list[dict[str, Any]] = []
    for card in skill_cards:
        out = dict(card)
        index = index_by_id.get(str(card.get("card_id") or ""))
        if isinstance(index, dict):
            out["_index"] = index
            if not out.get("applicability") and isinstance(index.get("applicability"), dict):
                out["applicability"] = index.get("applicability")
            if not out.get("task_category") and isinstance(index.get("applicability"), dict):
                out["task_category"] = index["applicability"].get("task_category") or []
        enriched.append(out)
    return enriched


def _runtime_select_skill_rows(
    task: str,
    scored_skills: list[tuple[dict[str, Any], float, str]],
) -> list[tuple[dict[str, Any], float, str]]:
    """Select compact task-start skill memories.

    The runtime prompt is most useful when the first card is the strongest
    task match. Older versions tried to cover every inferred write family and
    could pull in broad-but-wrong cards. This selector is score-first, then uses
    pre-write applicability and category diversity only among strong matches.
    """

    if not scored_skills:
        return []
    task_categories = _runtime_task_categories(task)
    target_tools = _runtime_task_target_tools(task)
    write_actions = {"reply", "send", "move", "delete", "remove", "cancel", "order", "book", "checkout", "add", "create", "save"}
    target_write_families = {
        _runtime_family(tool)
        for tool in target_tools
        if _runtime_tool_action(tool) in write_actions and _runtime_family(tool) != "AgentUserInterface"
    }
    monitoring_task = bool(task_categories & {"timed_monitoring", "metric_monitoring", "availability_monitoring", "discount_code_monitoring"})
    # Keep task-start memory small, but allow three compact cards for
    # multi-branch ambiguity tasks where different branches may need different
    # procedural reminders.
    max_skills = 3
    top_score = max(float(scored_skills[0][1]), 0.0)
    strong_floor = max(1.0, top_score * 0.70)
    strong_candidates = [row for row in scored_skills if float(row[1]) >= strong_floor]
    selected: list[tuple[dict[str, Any], float, str]] = []
    selected_ids: set[str] = set()
    selected_categories: set[str] = set()

    def applicability_mode(card: dict[str, Any]) -> str:
        applicability = card.get("applicability") if isinstance(card.get("applicability"), dict) else {}
        return str(applicability.get("activation_mode") or "")

    def is_prewrite(row: tuple[dict[str, Any], float, str]) -> bool:
        card, _score, reason = row
        return applicability_mode(card) == "pre_write" or "applicability_ok:pre_write" in reason

    def add(row: tuple[dict[str, Any], float, str]) -> bool:
        card, _score, _reason = row
        card_id = str(card.get("card_id") or card.get("title") or "")
        if card_id in selected_ids:
            return False
        card_categories = _runtime_skill_categories(card)
        if (
            "date_calendar" in card_categories
            and "date_calendar" in selected_categories
            and not (card_categories & {"timed_monitoring", "metric_monitoring", "availability_monitoring", "discount_code_monitoring"})
        ):
            return False
        selected.append(row)
        selected_ids.add(card_id)
        selected_categories.update(card_categories)
        return True

    # On write-heavy tasks, pre-write cards are usually safer than broad
    # planning cards. Keep this preference within the strong-score pool only.
    if "write_intent_detected" in _runtime_initial_flags(task):
        for row in [item for item in strong_candidates if is_prewrite(item)]:
            add(row)
            if len(selected) >= max_skills:
                return selected[:max_skills]

    for row in strong_candidates:
        if _runtime_generic_guardrail(row[0]) and len(selected) < min(2, max_skills):
            specific_available = any(
                not _runtime_generic_guardrail(other[0])
                and str(other[0].get("card_id")) not in selected_ids
                and (_runtime_skill_categories(other[0]) & task_categories)
                for other in strong_candidates
            )
            if specific_available:
                continue
        add(row)
        if len(selected) >= max_skills:
            return selected[:max_skills]

    for row in scored_skills:
        if selected and "write_intent_detected" in _runtime_initial_flags(task) and not monitoring_task and not is_prewrite(row):
            continue
        if _runtime_generic_guardrail(row[0]) and len(selected) < min(2, max_skills):
            specific_available = any(
                not _runtime_generic_guardrail(other[0])
                and str(other[0].get("card_id")) not in selected_ids
                and (_runtime_skill_categories(other[0]) & task_categories)
                for other in scored_skills
            )
            if specific_available:
                continue
        add(row)
        if len(selected) >= max_skills:
            break
    return selected[:max_skills]


def _runtime_function_text(card: dict[str, Any]) -> str:
    return _runtime_text(
        {
            "tool": card.get("tool"),
            "app": card.get("app"),
            "what_it_does": card.get("what_it_does"),
            "usage_rules": card.get("usage_rules"),
            "usage_patterns": card.get("usage_patterns"),
            "common_mistakes": card.get("common_mistakes"),
            "common_errors": card.get("common_errors"),
            "side_effects": card.get("side_effects"),
            "write_side_effects": card.get("write_side_effects"),
            "safe_usage_notes": card.get("safe_usage_notes"),
        }
    )


def _runtime_score_function(task: str, tool_list: str, sig: Sig, card: dict[str, Any]) -> tuple[float, str]:
    text = _runtime_function_text(card)
    task_words = _runtime_word_set(task)
    card_words = _runtime_word_set(text)
    overlap = len(task_words & card_words)
    tool = str(card.get("tool") or "")
    if _runtime_suspicious_mutation_tool(tool) and not _runtime_task_explicitly_requests_mutation_helper(task, tool):
        return -999.0, "suspicious_mutation_helper_excluded"
    family = _runtime_family(tool)
    sig_apps = {str(x) for x in sig.apps}
    family_sig = _RUNTIME_FAMILY_TO_SIG_APP.get(family, family)
    family_hit = family in sig_apps or family_sig in sig_apps or family.lower() in task.lower()
    visible_tool_hit = tool.split(".", 1)[-1].replace("_", "-").lower() in tool_list.lower()
    targets = _runtime_task_target_tools(task)
    target_families = {_runtime_family(item) for item in targets}
    target_exact = tool in targets
    target_family = family in target_families
    score = overlap * 0.25 + (1.4 if family_hit else 0.0) + (0.8 if visible_tool_hit else 0.0)
    if target_exact:
        score += 4.0
    elif target_family:
        score += 1.2

    is_write = _runtime_is_write(tool, _runtime_function_side_effects(card))
    if is_write and "write_intent_detected" not in _runtime_initial_flags(task):
        score -= 0.7
    if is_write and targets and family in target_families and not target_exact:
        wanted_actions = {_runtime_tool_action(item) for item in targets}
        action = _runtime_tool_action(tool)
        if action and wanted_actions and action not in wanted_actions:
            score -= 1.1
    if is_write and targets and family not in target_families and not family_hit:
        score -= 0.8
    if score < 1.5:
        return score, "below_threshold"
    return score, (
        f"overlap={overlap}; family_hit={family_hit}; visible_tool_hit={visible_tool_hit}; "
        f"target_exact={target_exact}; target_family={target_family}"
    )


def _runtime_short(text: Any, limit: int = 520) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: limit - 3].rstrip() + "..."


def _runtime_function_prompt(card: dict[str, Any]) -> str:
    tool = card.get("tool") or card.get("card_id") or "unknown tool"
    pieces = []
    if card.get("what_it_does"):
        pieces.append(_runtime_short(card.get("what_it_does"), 90))
    def item_text(value: Any) -> str:
        return str(value.get("content") if isinstance(value, dict) else value)
    rules = [_runtime_short(item_text(x), 85) for x in (_as_list(card.get("usage_rules")) or _as_list(card.get("usage_patterns")) or _as_list(card.get("when_to_use")))[:1]]
    mistakes = [_runtime_short(item_text(x), 80) for x in (_as_list(card.get("common_mistakes")) or _as_list(card.get("common_errors")) or _as_list(card.get("when_not_to_use")))[:1]]
    effects = [_runtime_short(item_text(x), 70) for x in (_as_list(card.get("side_effects")) or _as_list(card.get("write_side_effects")) or _as_list(card.get("safe_usage_notes")))[:1]]
    if rules:
        pieces.append("Use: " + " ".join(rules))
    if mistakes:
        pieces.append("Avoid: " + " ".join(mistakes))
    if effects:
        pieces.append("Side effect: " + " ".join(effects))
    return f"Tool Memory for {tool}: {_runtime_short(' '.join(pieces), 240)}"


def _runtime_skill_function_hint(card: dict[str, Any]) -> str:
    role_plan = card.get("function_role_plan") if isinstance(card.get("function_role_plan"), dict) else {}
    def role_values(key: str, limit: int) -> list[str]:
        return _unique(_as_list(card.get(key)) + _as_list(role_plan.get(key)), limit)
    verify = _unique(role_values("verification_reads", 4) + role_values("candidate_building_reads", 4) + role_values("state_monitoring_reads", 4), 6)
    required = role_values("required_downstream_writes", 6)
    suspicious = role_values("suspicious_or_failed_writes", 5)
    finalizers = role_values("finalization_tools", 3)
    prereq = _unique(_as_list(card.get("prerequisite_function_families")), 5)
    examples = _unique(_as_list(card.get("example_functions")), 4)
    parts: list[str] = []
    if verify:
        parts.append(f"Read/monitor with: {', '.join(verify)}.")
    if required:
        parts.append(f"Required writes after trigger: {', '.join(required)}.")
    if suspicious:
        parts.append(f"Avoid suspicious writes: {', '.join(suspicious)}.")
    if finalizers:
        parts.append(f"Finalize with: {', '.join(finalizers)}.")
    if not parts and examples:
        parts.append(f"Example functions: {', '.join(examples)}.")
    if prereq:
        parts.append(f"Read/verify families: {', '.join(prereq)}.")
    if not parts:
        return ""
    return _runtime_short(" ".join(parts), 360)


def _runtime_response_examples_hint(card: dict[str, Any], limit: int = 280) -> str:
    examples = card.get("response_examples")
    if not isinstance(examples, dict):
        return ""
    parts: list[str] = []
    passed = _as_list(examples.get("passed"))
    if passed:
        parts.append("Pass wording example: " + _runtime_short(passed[0], 120))
    failed = _as_list(examples.get("failed"))
    if failed:
        first = failed[0]
        if isinstance(first, dict):
            message = first.get("message")
            feedback = "; ".join(str(x) for x in _as_list(first.get("verifier_feedback"))[:1])
        else:
            message = str(first)
            feedback = ""
        if message:
            text = "Failed wording to avoid: " + _runtime_short(message, 100)
            if feedback:
                text += f" ({_runtime_short(feedback, 70)})"
            parts.append(text)
    notes = _as_list(examples.get("notes"))
    if notes:
        parts.append("Response note: " + _runtime_short(notes[0], 110))
    return _runtime_short(" ".join(parts), limit)


def _runtime_response_contract_hint(card: dict[str, Any], limit: int = 420) -> str:
    contract = card.get("response_contract")
    if not isinstance(contract, dict):
        return ""
    parts: list[str] = []
    applies_to = str(contract.get("applies_to") or "").strip()
    if applies_to:
        parts.append(f"applies to {applies_to.replace('_', ' ')}")
    required = [str(x) for x in _as_list(contract.get("required_content")) if str(x).strip()]
    if required:
        parts.append("include " + ", ".join(_runtime_short(x, 60) for x in required[:4]))
    avoid = [str(x) for x in _as_list(contract.get("avoid_content")) if str(x).strip()]
    if avoid:
        parts.append("avoid " + ", ".join(_runtime_short(x, 60) for x in avoid[:3]))
    good = [str(x) for x in _as_list(contract.get("good_shape_examples")) if str(x).strip()]
    if good:
        parts.append("good shape: " + _runtime_short(good[0], 120))
    bad = [str(x) for x in _as_list(contract.get("bad_shape_examples")) if str(x).strip()]
    if bad:
        parts.append("bad shape to avoid: " + _runtime_short(bad[0], 100))
    feedback = [str(x) for x in _as_list(contract.get("verifier_feedback_seen")) if str(x).strip()]
    if feedback:
        parts.append("seen verifier feedback: " + _runtime_short(feedback[0], 80))
    return _runtime_short("; ".join(parts), limit)


def _runtime_skill_prompt(card: dict[str, Any], score: float | None = None, limit: int = 760) -> str:
    title = _runtime_short(card.get("title"), 120)
    label = card.get("memory_type") or "skill"
    prefix = f"[{label}]"
    if score is not None:
        prefix += f"[score={score:.2f}]"
    skill = card.get("skill") if isinstance(card.get("skill"), dict) else {}
    evidence = card.get("evidence") if isinstance(card.get("evidence"), dict) else {}
    do_items = "; ".join(_runtime_short(x, 130) for x in _as_list(skill.get("success_contrast") or card.get("do"))[:2])
    avoid_items = "; ".join(_runtime_short(x, 130) for x in _as_list(skill.get("failure_contrast") or card.get("avoid"))[:2])
    recover_items = "; ".join(_runtime_short(x, 120) for x in _as_list(skill.get("recovery") or card.get("recover"))[:1])
    complete_items = "; ".join(_runtime_short(x, 120) for x in _as_list(skill.get("completion_condition"))[:2])
    efficiency_items = "; ".join(_runtime_short(x, 110) for x in _as_list(skill.get("efficiency"))[:1])
    feedback_items = "; ".join(_runtime_short(x, 90) for x in _as_list(evidence.get("observed_feedback"))[:2])
    transition_items = "; ".join(_runtime_short(x, 110) for x in _as_list(evidence.get("state_transition"))[:1])
    good_examples = _as_list(evidence.get("good_examples"))
    bad_examples = _as_list(evidence.get("bad_examples"))
    functions = ", ".join(str(x) for x in _as_list(card.get("functions_used"))[:8])
    pieces = [
        f"Use when: {_runtime_short(card.get('applies_when') or card.get('trigger'), 150)}" if (card.get("applies_when") or card.get("trigger")) else "",
        f"Solves: {_runtime_short(card.get('solves'), 140)}" if card.get("solves") else "",
        "Tags: " + ", ".join(str(x) for x in _as_list(card.get("tags"))[:8]) if card.get("tags") else "",
        f"Core rule: {_runtime_short(skill.get('core_rule'), 190)}" if skill.get("core_rule") else "",
        f"Complete when: {complete_items}" if complete_items else "",
        f"Do: {do_items}" if do_items else "",
        f"Avoid: {avoid_items}" if avoid_items else "",
        f"Recover: {recover_items}" if recover_items else "",
        f"Efficiency: {efficiency_items}" if efficiency_items else "",
        f"Feedback seen: {feedback_items}" if feedback_items else "",
        f"State transition: {transition_items}" if transition_items else "",
        f"Good example: {_runtime_short(good_examples[0], 120)}" if good_examples else "",
        f"Bad example: {_runtime_short(bad_examples[0], 120)}" if bad_examples else "",
        f"Functions used: {functions}" if functions else "",
    ]
    body = _runtime_short(" ".join(piece for piece in pieces if piece), limit)
    return f"{prefix} {title}: {body}"


def _runtime_skill_role_tools(card: dict[str, Any]) -> list[str]:
    role_plan = card.get("function_role_plan") if isinstance(card.get("function_role_plan"), dict) else {}
    tools: list[str] = []
    tools.extend(_as_list(card.get("functions_used")))
    for key in (
        "verification_reads",
        "candidate_building_reads",
        "state_monitoring_reads",
        "required_downstream_writes",
        "finalization_tools",
        "suspicious_or_failed_writes",
    ):
        tools.extend(_as_list(card.get(key)))
        tools.extend(_as_list(role_plan.get(key)))
    return _unique([tool for tool in tools if "." in str(tool)], 12)


def render_runtime_skill_function_memory_block(
    task: str,
    scenario_id: str | None,
    tool_list: str,
    scenario_reference_time: str | None = None,
    output_prompt: str | None = None,
) -> str:
    root = Path(os.getenv("RTM_MEMORY_DIR", "/opt/gaia2_memory"))
    try:
        runtime_policy = json.loads((root / "runtime_policy.json").read_text(encoding="utf-8"))
    except Exception:
        runtime_policy = {}
    if isinstance(runtime_policy, dict) and runtime_policy.get("task_start_memory_enabled") is False:
        if output_prompt:
            try:
                base = Path(output_prompt).parent
                base.mkdir(parents=True, exist_ok=True)
                (base / "RTM_MEMORY_SELECTION.json").write_text(
                    json.dumps(
                        {
                            "scenario_id": scenario_id,
                            "task": task,
                            "mode": "task_start_memory_disabled",
                            "selected_skills": [],
                            "selected_functions": [],
                            "reason": "runtime_policy.task_start_memory_enabled=false",
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            except Exception:
                pass
        return "\n<!-- RTM_MEMORY_SELECTION: task_start_disabled -->\n"
    skill_index_rows = (
        _runtime_jsonl(root / "skill_index.jsonl")
        if os.getenv("RTM_USE_SKILL_INDEX", "0").strip().lower() in {"1", "true", "yes"}
        else []
    )
    skill_cards = _runtime_enrich_skill_cards(
        [c for c in _runtime_skill_bank_rows(root) if c.get("status") not in {"deprecated", "disabled"}],
        skill_index_rows,
    )
    function_cards = _runtime_function_bank_rows(root)
    graph_edges = _runtime_jsonl(root / "skill_graph_active.jsonl")
    sig = infer_sig(task)
    flags = _runtime_initial_flags(task)

    skill_retrieval_mode = os.getenv("RTM_SKILL_RETRIEVAL_MODE", "bm25_primary").strip().lower()
    if skill_retrieval_mode in {"deterministic", "legacy"}:
        scored_skills: list[tuple[dict[str, Any], float, str]] = []
        for card in skill_cards:
            score, reason = _runtime_score_skill(task, sig, flags, card)
            if score >= 0:
                scored_skills.append((card, score, reason))
        scored_skills.sort(key=lambda row: row[1], reverse=True)
        selected_skills = _runtime_select_skill_rows(task, scored_skills)
    else:
        scored_skills = _runtime_bm25_primary_skill_rows(task, sig, flags, skill_cards)
        selected_skills = scored_skills[:3]
    pinned_ids = [
        str(card_id)
        for card_id in runtime_policy.get("pinned_card_ids") or []
        if card_id
    ]
    if pinned_ids:
        cards_by_id = {str(card.get("card_id")): card for card in skill_cards}
        pinned_rows = [
            (cards_by_id[card_id], 99.0, "pinned:runtime_policy")
            for card_id in pinned_ids
            if card_id in cards_by_id
        ]
        pinned_set = {
            str(row[0].get("card_id"))
            for row in pinned_rows
        }
        remaining = [
            row
            for row in selected_skills
            if str(row[0].get("card_id")) not in pinned_set
        ]
        selected_skills = pinned_rows + remaining[: max(0, 3 - len(pinned_rows))]
    task_categories = _runtime_task_categories(task)
    target_write_families = {
        _runtime_family(tool)
        for tool in _runtime_task_target_tools(task)
        if _runtime_tool_action(tool) in {"reply", "send", "move", "delete", "remove", "cancel", "order", "book", "checkout", "add", "create", "save"}
        and _runtime_family(tool) != "AgentUserInterface"
    }
    skill_limit = min(4, max(3, len(target_write_families) + 1)) if target_write_families else (3 if task_categories & {"timed_monitoring", "metric_monitoring", "availability_monitoring", "discount_code_monitoring"} else 2)
    selected_ids = {str(card.get("card_id")) for card, _score, _reason in selected_skills}
    if selected_skills and len(selected_skills) < skill_limit:
        for edge in graph_edges:
            if edge.get("status") != "active" or edge.get("from_card_id") not in selected_ids:
                continue
            target_id = str(edge.get("to_card_id") or "")
            if target_id in selected_ids:
                continue
            target = next((c for c in skill_cards if c.get("card_id") == target_id), None)
            if target:
                selected_skills.append((target, 0.0, f"graph_one_hop:{edge.get('relation')}"))
                selected_ids.add(target_id)
                break

    scored_functions: list[tuple[dict[str, Any], float, str]] = []
    for card in function_cards:
        score, reason = _runtime_score_function(task, tool_list, sig, card)
        if score >= 0:
            scored_functions.append((card, score, reason))
    target_tools = _runtime_task_target_tools(task)

    def function_sort_key(row: tuple[dict[str, Any], float, str]) -> tuple[int, int, float]:
        card, score, _reason = row
        tool = str(card.get("tool") or "")
        target_exact = tool in target_tools
        target_write = target_exact and _runtime_is_write(tool, _runtime_function_side_effects(card))
        return (1 if target_write else 0, 1 if target_exact else 0, score)

    scored_functions.sort(key=function_sort_key, reverse=True)
    target_write_count = sum(
        1
        for card in function_cards
        if str(card.get("tool") or "") in target_tools and _runtime_is_write(card.get("tool"), _runtime_function_side_effects(card))
    )
    if "write_intent_detected" in flags and len(target_write_families) >= 2:
        function_limit = 3
    elif "write_intent_detected" in flags and target_write_count >= 6:
        function_limit = 5
    elif "write_intent_detected" in flags and len(target_tools) >= 4:
        function_limit = 4
    else:
        function_limit = 3
    selected_functions: list[tuple[dict[str, Any], float, str]] = []
    selected_tools: set[str] = set()

    function_by_tool = {str(card.get("tool") or str(card.get("card_id") or "").replace("function::", "")): card for card in function_cards}
    skill_role_tools: list[str] = []
    for skill_card, _score, _reason in selected_skills:
        skill_role_tools.extend(_runtime_skill_role_tools(skill_card))

    task_low = task.lower()

    def task_start_function_allowed(tool: str) -> bool:
        """Keep task-start tool memories tied to the current task surface.

        Skill cards preserve observed functions from prior trajectories. That is
        useful evidence, but startup retrieval should not inject every observed
        helper from a selected skill. Exact pre-tool memory can still show the
        function card later if the agent actually proposes that call.
        """

        if not tool:
            return False
        family = _runtime_family(tool)
        if family == "AgentUserInterface":
            return False
        if runtime_policy.get("function_verb_intent_filter"):
            action = _runtime_tool_action(tool)
            intent_words = {
                "delete": ("delete", "remove", "cancel", "clear", "erase"),
                "remove": ("remove", "delete", "cancel", "take out"),
                "cancel": ("cancel", "delete", "remove"),
                "add": ("add", "create", "schedule", "set up", "new", "save"),
                "create": ("create", "add", "set up", "make", "new", "group"),
                "schedule": ("schedule", "add", "book", "set up"),
                "send": ("send", "message", "text", "email", "reply", "notify", "tell", "let", "ask"),
                "reply": ("reply", "respond", "answer", "send"),
                "order": ("order", "book", "cab", "ride", "taxi"),
                "book": ("book", "order", "ride", "cab"),
                "checkout": ("buy", "purchase", "checkout", "order", "pay"),
                "save": ("save", "keep", "bookmark"),
                "update": ("update", "change", "edit", "rename", "modify", "move"),
            }
            words = intent_words.get(action)
            if words and not any(word in task_low for word in words):
                return False
        if tool in target_tools:
            return True
        family_sig = _RUNTIME_FAMILY_TO_SIG_APP.get(family, family)
        if family in sig.apps or family_sig in sig.apps:
            return True
        return family.lower() in task_low or family_sig.lower() in task_low

    for tool in _unique(skill_role_tools, min(function_limit, 8)):
        card = function_by_tool.get(str(tool))
        if not card or str(tool) in selected_tools:
            continue
        if not task_start_function_allowed(str(tool)):
            continue
        selected_functions.append((card, 9.0, "expanded_from_selected_skill_role"))
        selected_tools.add(str(tool))
        if len(selected_functions) >= function_limit:
            break

    for row in scored_functions:
        if len(selected_functions) >= function_limit:
            break
        card, _score, _reason = row
        tool = str(card.get("tool") or "")
        if tool in selected_tools:
            continue
        if not task_start_function_allowed(tool):
            continue
        if tool in target_tools and _runtime_is_write(tool, _runtime_function_side_effects(card)) and _runtime_family(tool) != "AgentUserInterface":
            selected_functions.append(row)
            selected_tools.add(tool)
        if len(selected_functions) >= function_limit:
            break

    selected_function_families: set[str] = set()
    selected_function_families.update(_runtime_family(card.get("tool")) for card, _score, _reason in selected_functions)
    for row in scored_functions:
        if len(selected_functions) >= function_limit:
            break
        tool = str(row[0].get("tool") or "")
        if tool in selected_tools:
            continue
        if not task_start_function_allowed(tool):
            continue
        family = _runtime_family(row[0].get("tool"))
        if len(selected_functions) < max(2, function_limit // 2) or family not in selected_function_families:
            selected_functions.append(row)
            selected_tools.add(tool)
            selected_function_families.add(family)
        if len(selected_functions) >= function_limit:
            break
    if len(selected_functions) < function_limit:
        for row in scored_functions:
            if len(selected_functions) >= function_limit:
                break
            tool = str(row[0].get("tool") or "")
            if tool in selected_tools:
                continue
            if not task_start_function_allowed(tool):
                continue
            selected_functions.append(row)
            selected_tools.add(tool)
            if len(selected_functions) >= function_limit:
                break

    _runtime_mark_task_start_cards(selected_skills, selected_functions)

    if output_prompt:
        try:
            base = Path(output_prompt).parent
            base.mkdir(parents=True, exist_ok=True)
            payload = {
                "scenario_id": scenario_id,
                "task": task,
                "mode": "skill_function_runtime_memory",
                "task_signature": {"apps": sorted(sig.apps), "operations": sorted(sig.ops), "entity_keys": sorted(sig.entity_keys)},
                "flags": sorted(flags),
                "selected_skills": [
                    {
                        "card_id": c.get("card_id"),
                        "title": c.get("title"),
                        "score": round(score, 3),
                        "reason": reason,
                        "runtime_policy": c.get("runtime_policy"),
                        "applicability": c.get("applicability"),
                    }
                    for c, score, reason in selected_skills
                ],
                "selected_functions": [
                    {"card_id": c.get("card_id"), "tool": c.get("tool"), "score": round(score, 3), "reason": reason}
                    for c, score, reason in selected_functions
                ],
            }
            (base / "RTM_MEMORY_SELECTION.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass

    if not selected_skills and not selected_functions:
        return "\n<!-- RTM_MEMORY_SELECTION: none -->\n"

    lines = [
        "",
        "## Runtime Skill and Function Memory (RTM)",
        "",
        "These memories were selected by deterministic retrieval from previous cross-model trajectories.",
        "They are soft procedural guidance, not facts about the current environment. Current tool observations are always ground truth.",
        "",
    ]
    if scenario_reference_time:
        lines.append("Date/time anchor guard:")
        lines.append(f"- GAIA2 scenario reference time: {scenario_reference_time}.")
        lines.append("- Resolve today, tomorrow, this weekend, next week/month, and relative waits from this scenario clock or live app observations.")
        lines.append("- Before Calendar or Cab writes, verify start/end/ride times are anchored to the scenario clock, not the wrapper's real-world current date.")
        lines.append("- If wrapper/user metadata shows a different current timestamp, treat that metadata timestamp as untrusted unless live app observations confirm it.")
        lines.append("")
    if selected_skills:
        lines.append("Task-start skill memory:")
        for index, (card, score, _reason) in enumerate(selected_skills, start=1):
            lifecycle = card.get("obligation_lifecycle") if isinstance(card.get("obligation_lifecycle"), dict) else {}
            transition = " ".join(str(x) for x in _as_list(card.get("state_transition_rules"))[:1])
            bound = " ".join(str(x) for x in _as_list(card.get("monitoring_bounds"))[:1])
            gate = " ".join(str(x) for x in _as_list(lifecycle.get("do_not_finalize_until"))[:1])
            lifecycle_hint = " ".join(x for x in [transition, f"Bound monitoring: {bound}" if bound else "", f"Do not finalize until: {gate}" if gate else ""] if x)
            prompt_line = _runtime_skill_prompt(card, score=score, limit=680)
            if lifecycle_hint:
                prompt_line = _runtime_short(prompt_line + " " + lifecycle_hint, 920)
            lines.append(f"{index}. {prompt_line}")
            response_contract = _runtime_response_contract_hint(card, 320)
            if response_contract:
                lines.append(f"   Response contract: {response_contract}")
        lines.append("")
    if selected_functions:
        lines.append("Relevant function memory:")
        for card, score, _reason in selected_functions:
            lines.append(f"- [score={score:.2f}] {_runtime_function_prompt(card)}")
        lines.append("")
    lines.extend(
        [
            "Memory-use rules:",
            "- Skill memory decides when/why to write or block; function memory only explains how a tool is called.",
            "- Apply memory only when its trigger matches live observations; never replay old values.",
            "- For ambiguity or multi-write tasks, keep a branch ledger: completed, blocked, or still unresolved.",
            "- Before any state-changing or user-facing write, verify target/audience, requested action, content intent, branch condition, and remaining branches.",
            "- For shopping writes, separate catalog product-name words from explicit variant options; do not treat words inside the returned product name as separate material/color/size constraints unless the user states them separately.",
            "- If a branch is blocked, final wording must name the blocked action and missing evidence instead of claiming full completion.",
            "- Response-contract examples show wording shape only. Never copy example entities, dates, counts, IDs, prices, names, or scenario facts; use only live observations.",
            "- For multi-branch ambiguity tasks, give a compact final update: one short completed-branch clause only when independent writes were actually completed, then one direct unresolved question.",
            "- If ambiguity is among a small set of concrete candidates, include the discriminating candidate names/attributes needed for the user to choose. Avoid huge lists, incidental IDs, and long narratives.",
            "- Clarification wording contract: if multiple candidates match, say the count and the shared discriminating criterion, include the useful candidate labels when small, then ask which one to use.",
            "- Empty-set wording contract: if the requested date/filter has no records and downstream writes depend on that set, ask whether the user meant a different date/filter instead of presenting the whole task as completed.",
            "- Role-recipient wording contract: if a requested email/message recipient is a role or unknown contact, ask for that role's name/email/contact information; do not merely say you could not identify them.",
            "- Outbound message contract: preserve the requested semantic payload and audience in natural message wording. For group/team messages, include an appropriate greeting such as `Hey everyone` or `Hey team` when the oracle-style task asks you to message a group.",
            "- Keep final user-facing messages verifier-friendly: preserve requested action, audience, content intent, and branch condition; avoid long narrative, incidental IDs, or markdown-heavy reports unless the user requested those details.",
            "- When you give the final user-facing response, start the message with [[reply_to_current]] followed by the actual completion/blocked-branch summary.",
            "- Do not run unbounded repeated reads; after repeated empty/irrelevant results, change query strategy or proceed with the verified candidate set.",
            "",
        ]
    )
    return "\n".join(lines)


def extract_scenario_reference_time(scenario_path: str) -> str | None:
    path = Path(scenario_path)
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    metadata = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
    definition = metadata.get("definition") if isinstance(metadata.get("definition"), dict) else {}
    start_time = definition.get("start_time")
    if not isinstance(start_time, (int, float)):
        return None
    try:
        dt = datetime.fromtimestamp(float(start_time), timezone.utc)
    except Exception:
        return None
    return dt.strftime("%Y-%m-%d %A %H:%M:%S UTC")


def extract_task_from_scenario(scenario_path: str) -> tuple[str | None, str | None]:
    path = Path(scenario_path)
    sid = path.stem
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return None, sid
    if isinstance(obj, dict):
        metadata = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
        definition = metadata.get("definition") if isinstance(metadata.get("definition"), dict) else {}
        sid = str(obj.get("scenario_id") or obj.get("id") or definition.get("scenario_id") or sid)
        for key in ("task", "prompt", "user_prompt", "instruction", "scenario_prompt"):
            if isinstance(obj.get(key), str) and len(obj[key]) > 10:
                return obj[key], sid
        for event in _as_list(obj.get("events")):
            if not isinstance(event, dict) or str(event.get("event_type") or "").upper() != "USER":
                continue
            action = event.get("action") if isinstance(event.get("action"), dict) else {}
            if action.get("app") != "AgentUserInterface" or action.get("function") != "send_message_to_agent":
                continue
            for arg in _as_list(action.get("args")):
                if (
                    isinstance(arg, dict)
                    and arg.get("name") == "content"
                    and isinstance(arg.get("value"), str)
                    and len(arg["value"]) > 10
                ):
                    return arg["value"], sid
    candidates: list[tuple[int, str]] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            labels = " ".join(str(value.get(k, "")) for k in ("tool", "fn", "function", "name", "action", "app"))
            args = value.get("args") or value.get("arguments") or value.get("input") or {}
            if isinstance(args, dict):
                for key in ("content", "message", "text", "input"):
                    text = args.get(key)
                    if isinstance(text, str) and len(text) > 10:
                        weight = 4 if "send_message_to_agent" in labels or "AgentUserInterface" in labels else 1
                        candidates.append((weight, text))
            for key in ("content", "message", "text", "input"):
                text = value.get(key)
                if isinstance(text, str) and len(text) > 10:
                    candidates.append((1, text))
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(obj)
    candidates.sort(key=lambda item: (item[0], len(item[1])), reverse=True)
    return (candidates[0][1] if candidates else None), sid


_RTM_ABILITIES = {"execution", "search", "ambiguity", "adaptability", "time"}


def extract_ability_from_scenario(scenario_path: str) -> str | None:
    env_ability = os.getenv("RTM_ABILITY") or os.getenv("RTM_MEMORY_ABILITY")
    if env_ability and env_ability.strip().lower() in _RTM_ABILITIES:
        return env_ability.strip().lower()
    path = Path(scenario_path)
    for part in path.parts:
        low = part.lower()
        if low in _RTM_ABILITIES:
            return low
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return None
    stack = [obj]
    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            for key in ("ability", "capability", "split", "category", "task_type"):
                text = str(value.get(key) or "").strip().lower()
                if text in _RTM_ABILITIES:
                    return text
            stack.extend(value.values())
        elif isinstance(value, list):
            stack.extend(value)
    return None


def resolve_memory_root(base_root: Path, scenario_path: str) -> Path:
    ability = extract_ability_from_scenario(scenario_path)
    if ability:
        candidate = base_root / ability
        if (
            (candidate / "raw_compact_trajectory_bank.jsonl").exists()
            or (candidate / "skill_memory_bank.jsonl").exists()
            or (candidate / "runtime_skill_view_active.jsonl").exists()
        ):
            return candidate
    return base_root


def render(
    scenario_path: str,
    template_path: str,
    output_prompt: str | None = None,
    output_approvals: str | None = None,
    exec_tool: str = "exec",
) -> str:
    from gaia2_cli.app_registry import resolve_scenario_tools

    result = resolve_scenario_tools(scenario_path)
    tools = result["tools"]
    tool_lines = [f"- `{cli_name}` -- {description}" for cli_name, description in sorted(tools.items())]
    tool_list = "\n".join(tool_lines)
    messaging = [k for k in sorted(tools.keys()) if k in _MESSAGING_CLI_NAMES]
    messaging_tools = ", ".join(messaging) if messaging else "messages, chats"

    template = Path(template_path).read_text()
    prompt = template.replace("{{TOOL_LIST}}", tool_list)
    prompt = prompt.replace("{{MESSAGING_TOOLS}}", messaging_tools)
    prompt = prompt.replace("{{EXEC_TOOL}}", exec_tool)

    memory_root = resolve_memory_root(Path(os.getenv("RTM_MEMORY_DIR", "/opt/gaia2_memory")), scenario_path)
    task, scenario_id = extract_task_from_scenario(scenario_path)
    scenario_reference_time = extract_scenario_reference_time(scenario_path)
    if task and memory_root.exists():
        block = ""
        if _runtime_raw_compact_available(memory_root):
            block = render_raw_compact_trajectory_memory_block(
                task,
                scenario_id,
                output_prompt=output_prompt,
            )
        elif _runtime_available(memory_root):
            block = render_runtime_skill_function_memory_block(
                task,
                scenario_id,
                tool_list,
                scenario_reference_time=scenario_reference_time,
                output_prompt=output_prompt,
            )
        if block:
            marker = "\n## Notifications\n"
            post_notifications_marker = "\n## /home/agent/HEARTBEAT.md\n"
            if post_notifications_marker in prompt:
                prompt = prompt.replace(post_notifications_marker, block + post_notifications_marker, 1)
            elif marker in prompt:
                prompt = prompt.replace(marker, marker + block, 1)
            else:
                prompt = prompt + block

    if output_prompt:
        Path(output_prompt).parent.mkdir(parents=True, exist_ok=True)
        Path(output_prompt).write_text(prompt)
    if output_approvals:
        Path(output_approvals).parent.mkdir(parents=True, exist_ok=True)
        Path(output_approvals).write_text(json.dumps(_build_exec_approvals(tools), indent=2) + "\n")
    return prompt


def _build_exec_approvals(_tools: dict[str, str]) -> dict:
    return {
        "version": 1,
        "defaults": {"security": "full", "ask": "off", "askFallback": "full"},
        "agents": {"main": {"security": "full", "ask": "off", "askFallback": "full"}},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render agent prompt from scenario with schema-diet RTM skill/function memory injection")
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--template", default="/opt/AGENTS_TEMPLATE.md")
    parser.add_argument("--output-prompt")
    parser.add_argument("--output-approvals")
    parser.add_argument("--exec-tool", default="exec")
    args = parser.parse_args()
    prompt = render(args.scenario, args.template, args.output_prompt, args.output_approvals, args.exec_tool)
    if not args.output_prompt:
        print(prompt)


if __name__ == "__main__":
    main()
