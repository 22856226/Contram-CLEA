#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from function_memory_utils import read_jsonl, write_json


DEFAULT_FUNCTION_BANK = ""
DEFAULT_SKILL_BANK = ""
DEFAULT_SKILL_GRAPH = ""

TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_.-]{1,}")
STOPWORDS = {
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
    "me",
    "my",
}
DATE_WORDS = {
    "today",
    "tomorrow",
    "yesterday",
    "week",
    "month",
    "year",
    "date",
    "deadline",
    "before",
    "after",
    "earliest",
    "latest",
    "next",
    "last",
}
WRITE_WORDS = {
    "send",
    "email",
    "message",
    "reply",
    "create",
    "add",
    "delete",
    "remove",
    "cancel",
    "book",
    "order",
    "buy",
    "purchase",
    "checkout",
    "move",
    "schedule",
}
AMBIGUITY_WORDS = {"if", "unless", "or", "which", "either", "ambiguous", "clarify", "choose"}
REPEATED_WORDS = {"each", "all", "every", "both", "multiple", "several", "for each", "everyone"}
WRITE_FUNCTION_HINTS = (
    "add_",
    "append_",
    "book",
    "buy",
    "cancel",
    "checkout",
    "create",
    "delete",
    "move",
    "mv",
    "order",
    "pay",
    "purchase",
    "remove",
    "reply",
    "reserve",
    "send",
    "set_",
    "update",
    "write",
)
ENVIRONMENT_MUTATION_FUNCTIONS = {
    "EmailClientV2.create_and_add_email",
    "EmailClientV2.send_email_to_user_only",
    "EmailClientV2.reply_to_email_from_user",
    "EmailClientApp.create_and_add_email",
    "EmailClientApp.send_email_to_user_only",
    "EmailClientApp.reply_to_email_from_user",
    "MessagingApp.create_and_add_message",
    "MessagingAppV2.create_and_add_message",
    "Chats.create_and_add_message",
    "Calendar.add_calendar_event_by_attendee",
    "Shopping.add_product",
    "Shopping.add_item_to_product",
    "Shopping.add_discount_code",
    "CityApp.update_crime_rate",
}


def tokenize(value: Any) -> list[str]:
    text = json.dumps(value, ensure_ascii=False, default=str).lower()
    return [tok for tok in TOKEN_RE.findall(text) if tok not in STOPWORDS]


def raw_tokenize(value: Any) -> list[str]:
    text = json.dumps(value, ensure_ascii=False, default=str).lower()
    return TOKEN_RE.findall(text)


def compact_text(value: Any, limit: int = 500) -> str:
    text = " ".join(str(value or "").split())
    return text[:limit]


def function_family(tool: str) -> str:
    return str(tool).split(".", 1)[0] if "." in str(tool) else str(tool)


def is_write_function(tool: str) -> bool:
    name = str(tool).split(".", 1)[-1].lower()
    return any(hint in name for hint in WRITE_FUNCTION_HINTS)


def is_environment_mutation_tool(tool: str | None) -> bool:
    text = str(tool or "")
    name = text.split(".", 1)[-1]
    return text in ENVIRONMENT_MUTATION_FUNCTIONS or name.startswith("create_and_add")


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


FAMILY_ALIASES: dict[str, set[str]] = {
    "Calendar": {
        "calendar",
        "event",
        "events",
        "meeting",
        "meetings",
        "scheduled",
        "schedule",
        "sunday",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "am",
        "pm",
        "week",
        "month",
    },
    "Contacts": {
        "contact",
        "contacts",
        "person",
        "people",
        "friend",
        "friends",
        "attendee",
        "attendees",
        "lives",
        "aged",
        "age",
        "brother",
        "brothers",
        "sister",
        "sisters",
        "colleague",
        "colleagues",
    },
    "EmailClientV2": {"email", "emails", "emailed", "inbox", "subject", "sender", "recipient", "recipients"},
    "MessagingAppV2": {"message", "messages", "messaging", "chats", "chat", "conversation"},
    "SandboxLocalFileSystem": {"file", "files", "folder", "document", "documents", "picture", "pictures", "photo", "photos"},
    "Shopping": {"shopping", "cart", "buy", "purchase", "product", "products", "checkout", "gift", "gifts", "coupon", "discount", "available"},
    "RentAFlat": {"property", "properties", "rent", "rental", "apartment", "zip"},
    "CabApp": {"cab", "ride", "taxi", "van", "car", "vehicle", "transport"},
}


def contains_word_or_phrase(text: str, aliases: Iterable[str]) -> bool:
    low = text.lower()
    tokens = set(raw_tokenize(low))
    for alias in aliases:
        alias_low = alias.lower()
        if " " in alias_low:
            if alias_low in low:
                return True
        elif alias_low in tokens:
            return True
    return False


def infer_text_families(value: Any) -> set[str]:
    text = json.dumps(value, ensure_ascii=False, default=str).lower()
    families = {family for family, aliases in FAMILY_ALIASES.items() if contains_word_or_phrase(text, aliases)}
    if "MessagingAppV2" in families:
        final_answer_message = bool(
            re.search(r"\b(send|tell|reply|respond)\s+me\s+(a\s+)?message\b", text)
            or re.search(r"\bmessage\s+just\s+with\b", text)
        )
        explicit_message_data = bool(
            re.search(r"\b(messages|messaging|chats?|conversations?)\b", text)
            or re.search(r"\bin\s+(a\s+)?message\b", text)
            or re.search(r"\b(message|messages)\s+(from|sent|sender|conversation)\b", text)
            or re.search(r"\b(sent|send)\s+(a\s+)?message\s+to\b", text)
        )
        if final_answer_message and not explicit_message_data:
            families.discard("MessagingAppV2")
    for token in tokenize(text):
        cleaned = token.strip(".")
        if re.match(r"^[a-zA-Z][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*$", cleaned):
            families.add(function_family(cleaned))
    return families


def card_runtime_families(card: dict[str, Any]) -> set[str]:
    index = card.get("_retrieval_index") if isinstance(card.get("_retrieval_index"), dict) else {}
    families = {str(x) for x in as_list(index.get("function_families")) if x}
    families.update(str(x) for x in as_list(index.get("apps")) if x)
    if families:
        return families
    for tool in as_list(card.get("functions_used")):
        family = function_family(tool)
        if family:
            families.add(family)
    if families:
        return families
    return infer_text_families(
        {
            "title": card.get("title"),
            "applies_when": card.get("applies_when"),
            "solves": card.get("solves"),
            "tags": card.get("tags"),
            "skill": card.get("skill"),
            "evidence": card.get("evidence"),
            "functions_used": card.get("functions_used"),
            "trigger": card.get("trigger"),
            "runtime_prompt_view": card.get("runtime_prompt_view"),
            "do": card.get("do"),
            "avoid": card.get("avoid"),
            "recover": card.get("recover"),
        }
    )


def primary_skill_families(card: dict[str, Any]) -> set[str]:
    """Infer the skill's main app/tool domains from compact runtime fields.

    Runtime retrieval should follow the title, trigger, tags, and core rule.
    Full observed function lists are provenance and can make a card look
    broadly applicable to every app touched in a long trajectory.
    """

    skill = card.get("skill") if isinstance(card.get("skill"), dict) else {}
    return infer_text_families(
        {
            "title": card.get("title"),
            "applies_when": card.get("applies_when") or card.get("trigger"),
            "solves": card.get("solves"),
            "tags": card.get("tags"),
            "core_rule": skill.get("core_rule"),
        }
    )


def card_descriptor(card: dict[str, Any]) -> str:
    index = card.get("_retrieval_index") if isinstance(card.get("_retrieval_index"), dict) else {}
    if index.get("index_text"):
        return str(index.get("index_text")).lower()
    fields = [
        card.get("title"),
        card.get("applies_when"),
        card.get("solves"),
        card.get("tags"),
        card.get("skill"),
        card.get("evidence"),
        card.get("functions_used"),
        card.get("trigger"),
        card.get("runtime_prompt_view"),
        card.get("do"),
        card.get("avoid"),
        card.get("recover"),
    ]
    return json.dumps(fields, ensure_ascii=False, default=str).lower()


TAG_ALIASES: dict[str, set[str]] = {
    "calendar": {"calendar", "event", "events", "scheduled"},
    "attendee": {"attendee", "attendees", "invitee", "invitees"},
    "communication": {"email", "message", "messages", "chat", "chats", "reply", "recipient", "recipients"},
    "recipient": {"recipient", "recipients", "person", "people", "contact", "contacts"},
    "channel": {"channel", "channels", "chat id", "user id", "messaging id"},
    "date_window": {"date", "day", "week", "month", "earliest", "upcoming", "friday", "window"},
    "event_count": {"single event", "count", "biggest number", "number of planned events", "start-time", "starts at"},
    "calendar_cancellation": {"cancel all", "delete all event", "delete all the event", "events scheduled", "events planned", "delete each target event"},
    "write_verification": {"write", "writes", "side effect", "target", "delete", "create", "send", "cancel", "remove", "before any"},
    "empty_recovery": {"empty", "no events", "no matching", "recover", "broader"},
    "pagination": {"paginate", "pagination", "offset", "limit", "metadata", "page"},
    "identity_resolution": {"exact identity", "ambiguous", "lookup", "resolve", "unresolved", "wrong people"},
}


SKILL_CATEGORY_ALIASES: dict[str, tuple[str, ...]] = {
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
    "metric_monitoring": ("metric", "crime rate", "baseline", "increase", "decrease", "zip code", "property crime", "violent crime"),
    "availability_monitoring": ("availability", "newly available", "becomes available", "purchasable item", "existing variant"),
    "discount_code_monitoring": ("discount-code", "discount code", "coupon", "code source", "snapshot diff", "new codes"),
    "group_reply_monitoring": ("group", "conversation", "created conversation", "target conversation", "newly created group", "group-chat", "group chat"),
    "completion_ledger": ("ledger", "checklist", "write family", "write families", "downstream", "side effects", "before final", "before finalizing"),
    "identity_resolution": ("resolve", "recipient", "roster", "contact", "exact", "ambiguous", "non-unique", "lookup"),
    "date_calendar": ("relative-day", "date/time", "calendar", "event", "start time", "day window", "free day"),
    "destructive_write": ("delete", "remove", "cancel", "trash", "destructive"),
}


def categories_for_text(text: str) -> set[str]:
    low = text.lower()
    return {
        category
        for category, aliases in SKILL_CATEGORY_ALIASES.items()
        if any(alias in low for alias in aliases)
    }


def skill_categories(card: dict[str, Any]) -> set[str]:
    return categories_for_text(skill_text(card))


def query_categories(query: Any, phase_flags: set[str] | None = None) -> set[str]:
    text = json.dumps(query, ensure_ascii=False, default=str)
    categories = categories_for_text(text)
    flags = phase_flags or set()
    if "timed_monitoring" in flags:
        categories.add("timed_monitoring")
    if "metric_monitoring" in flags:
        categories.add("metric_monitoring")
    if "availability_monitoring" in flags:
        categories.add("availability_monitoring")
    if "discount_code_monitoring" in flags:
        categories.add("discount_code_monitoring")
    if "notification_received" in flags:
        text = json.dumps(query, ensure_ascii=False, default=str).lower()
        if any(term in text for term in ("monitor", "watch", "wait", "minute", "deadline", "reply", "email", "message", "availability", "available", "discount")):
            categories.add("timed_monitoring")
    if "write_intent_detected" in flags:
        categories.add("completion_ledger")
    if "ambiguous_lookup" in flags:
        categories.add("identity_resolution")
    if "date_window_ambiguous" in flags:
        categories.add("date_calendar")
    return categories


def generic_guardrail(card: dict[str, Any]) -> bool:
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


def strict_category_match(card: dict[str, Any], category: str) -> bool:
    text = skill_text(card).lower()
    strict_terms = {
        "discount_code_monitoring": ("discount code", "discount-code", "coupon", "code source", "snapshot diff", "new codes"),
        "metric_monitoring": ("crime rate", "metric", "baseline", "zip code", "increase", "decrease"),
        "availability_monitoring": ("availability", "newly available", "becomes available", "purchasable item", "existing variant"),
        "group_reply_monitoring": ("group", "conversation", "created conversation", "target conversation", "group chat", "group-chat"),
    }
    terms = strict_terms.get(category)
    return any(term in text for term in terms) if terms else category in skill_categories(card)


def category_pick_key(item: tuple[float, dict[str, Any], str], category: str, task_text: str) -> tuple[int, int, int, float]:
    score, card, _reason = item
    title_trigger = json.dumps({"title": card.get("title"), "applies_when": card.get("applies_when"), "trigger": card.get("trigger")}, ensure_ascii=False, default=str).lower()
    focused = 0
    if category == "discount_code_monitoring" and any(term in task_text.lower() for term in ("monitor", "new codes", "discount code", "discount codes")):
        if any(term in title_trigger for term in ("poll", "monitor", "newly appearing", "code source", "snapshot diff")):
            focused = 1
    if category == "metric_monitoring" and any(term in title_trigger for term in ("metric", "crime rate", "baseline", "monitored")):
        focused = 1
    if category == "group_reply_monitoring" and any(term in title_trigger for term in ("group", "conversation", "reply", "created conversation")):
        focused = 1
    strict_in_title = 1 if strict_category_match({"title": card.get("title"), "applies_when": card.get("applies_when"), "trigger": card.get("trigger")}, category) else 0
    return (focused, strict_in_title, -len(skill_categories(card)), score)


FAMILY_TAGS = {
    "Calendar": "calendar",
    "Contacts": "recipient",
    "EmailClientV2": "communication",
    "MessagingAppV2": "communication",
    "SandboxLocalFileSystem": "file",
    "Shopping": "shopping",
    "RentAFlat": "property",
    "CabApp": "cab",
}


def derived_retrieval_tags(card: dict[str, Any]) -> set[str]:
    tags = {str(x) for x in as_list(card.get("retrieval_tags")) if x}
    index = card.get("_retrieval_index") if isinstance(card.get("_retrieval_index"), dict) else {}
    tags.update(str(x) for x in as_list(index.get("tags")) if x)
    descriptor = card_descriptor(card)
    for tag, aliases in TAG_ALIASES.items():
        if contains_word_or_phrase(descriptor, aliases):
            tags.add(tag)
    for family in card_runtime_families(card):
        if FAMILY_TAGS.get(family):
            tags.add(FAMILY_TAGS[family])
    return tags


def derived_state_triggers(card: dict[str, Any]) -> set[str]:
    triggers = {str(x) for x in as_list(card.get("state_triggers")) if x}
    index = card.get("_retrieval_index") if isinstance(card.get("_retrieval_index"), dict) else {}
    triggers.update(str(x) for x in as_list(index.get("state_triggers")) if x)
    tags = derived_retrieval_tags(card)
    descriptor = card_descriptor(card)
    if "empty_recovery" in tags:
        triggers.add("empty_result")
    if "pagination" in tags:
        triggers.add("pagination_incomplete")
    if "date_window" in tags:
        triggers.add("date_window_ambiguous")
    if "identity_resolution" in tags:
        triggers.update({"ambiguous_lookup", "write_target_unresolved", "null_lookup"})
    if "write_verification" in tags or "before any send" in descriptor:
        triggers.add("write_intent_detected")
    if any(term in descriptor for term in ("notification", "incoming", "availability", "available", "monitor", "wait", "deadline", "discount code", "new codes")):
        triggers.add("notification_received")
    return triggers


def required_families(card: dict[str, Any]) -> set[str]:
    explicit = {str(x) for x in as_list(card.get("required_families")) if x}
    if explicit:
        return explicit
    tags = derived_retrieval_tags(card)
    families = card_runtime_families(card)
    descriptor = card_descriptor(card)
    if "calendar_cancellation" in tags or "event_count" in tags:
        return {"Calendar"}
    if "attendee" in tags and "calendar" in tags and any(
        phrase in descriptor for phrase in ("calendar-derived", "calendar-attendee", "attendee recipient set")
    ):
        return {"Calendar"}
    if {"recipient", "channel"} & tags and {"communication"} & tags:
        return families & {"MessagingAppV2", "EmailClientV2", "Contacts"}
    return set()


def optional_families(card: dict[str, Any]) -> set[str]:
    explicit = {str(x) for x in as_list(card.get("optional_families")) if x}
    return explicit or card_runtime_families(card)


def query_tags(value: Any, phase_flags: set[str] | None = None) -> set[str]:
    text = json.dumps(value, ensure_ascii=False, default=str).lower()
    tags = {tag for tag, aliases in TAG_ALIASES.items() if contains_word_or_phrase(text, aliases)}
    for flag in phase_flags or set():
        if flag == "empty_result":
            tags.add("empty_recovery")
        if flag == "pagination_incomplete":
            tags.add("pagination")
        if flag == "date_window_ambiguous":
            tags.add("date_window")
        if flag in {"ambiguous_lookup", "null_lookup", "write_target_unresolved"}:
            tags.add("identity_resolution")
        if flag == "write_intent_detected":
            tags.add("write_verification")
    return tags


def metadata_gate(
    card: dict[str, Any],
    query: Any,
    query_families: set[str],
    *,
    phase_flags: set[str],
    current_families: set[str] | None = None,
) -> bool:
    families = card_runtime_families(card)
    req = required_families(card)
    opt = optional_families(card)
    tags = derived_retrieval_tags(card)
    qtags = query_tags(query, phase_flags)
    relevant_families = current_families or query_families
    if req and not (req & relevant_families):
        return False
    if relevant_families and families and not (families & relevant_families or opt & relevant_families):
        if not (tags & qtags & {"write_verification", "empty_recovery", "pagination", "identity_resolution", "date_window"}):
            return False
    if "calendar_cancellation" in tags and "calendar_cancellation" not in qtags:
        return False
    if "event_count" in tags and "event_count" not in qtags:
        return False
    if "attendee" in tags and "calendar" in tags and not (qtags & {"attendee", "communication"}):
        return False
    if "channel" in tags and "recipient" in tags:
        if not (qtags & {"recipient", "communication", "channel", "identity_resolution"}):
            return False
    return True


COMMUNICATION_FAMILIES = {"MessagingAppV2", "EmailClientV2"}


def skill_matches_tool_for_pre_call(card: dict[str, Any], tool: str, task_text: str = "") -> bool:
    family = function_family(tool)
    tool_name = str(tool).split(".", 1)[-1].lower()
    families = card_runtime_families(card)
    tags = derived_retrieval_tags(card)
    task_tags = query_tags(task_text, {"write_intent_detected"} if task_text else set())
    communication_write_tool = family in COMMUNICATION_FAMILIES and any(
        part in tool_name for part in ("send", "reply", "message", "conversation")
    )
    if family in families:
        return True
    if tags & {"recipient", "channel", "communication"}:
        if not communication_write_tool:
            return False
    if family in {"AgentUserInterface", "UserInterface"} and tags & {"write_verification", "empty_recovery"}:
        return True
    if family in COMMUNICATION_FAMILIES and tags & {"recipient", "channel", "communication", "identity_resolution"}:
        return communication_write_tool or bool(task_tags & {"recipient", "channel"})
    if family not in COMMUNICATION_FAMILIES and tags & {"recipient", "channel", "communication"} and not (
        task_tags & {"recipient", "channel", "communication"} and family in families
    ):
        return False
    if "write_verification" in tags and not families:
        return True
    return False


def pre_tool_specificity_bonus(card: dict[str, Any], tool: str, task_text: str = "") -> float:
    family = function_family(tool)
    tags = derived_retrieval_tags(card)
    task_flags = initial_task_flags(task_text) if task_text else set()
    bonus = 0.0
    if family == "Calendar" and "date_window_ambiguous" in task_flags and "date_window" in tags:
        bonus += 20.0
    if family == "Shopping" and tags & {"shopping", "availability"}:
        bonus += 20.0
    if family in COMMUNICATION_FAMILIES and tags & {"recipient", "channel", "communication"}:
        bonus += 20.0
    if family in {"AgentUserInterface", "UserInterface"} and tags & {"write_verification", "empty_recovery"}:
        bonus += 8.0
    return bonus


def skill_text(card: dict[str, Any]) -> str:
    index = card.get("_retrieval_index") if isinstance(card.get("_retrieval_index"), dict) else {}
    if index.get("index_text"):
        return str(index.get("index_text"))
    skill = card.get("skill") if isinstance(card.get("skill"), dict) else {}
    fields = {
        "title": card.get("title"),
        "applies_when": card.get("applies_when") or card.get("trigger"),
        "solves": card.get("solves"),
        "tags": card.get("tags"),
        "core_rule": skill.get("core_rule"),
        "completion_condition": skill.get("completion_condition"),
        "success_contrast": skill.get("success_contrast"),
        "failure_contrast": skill.get("failure_contrast"),
        "recovery": skill.get("recovery"),
        "efficiency": skill.get("efficiency"),
        "runtime_prompt_view": card.get("runtime_prompt_view"),
    }
    return json.dumps(fields, ensure_ascii=False, sort_keys=True)


OPERATION_ALIASES: dict[str, set[str]] = {
    "date_filter": DATE_WORDS | {"date window", "time window", "relative date"},
    "candidate_set": {"candidate", "candidates", "only", "among", "participants", "attendees", "saved", "matching"},
    "join": {"join", "match", "map", "resolve", "same", "with whom", "attendees", "recipients"},
    "ranking_extreme": {"most", "least", "highest", "lowest", "best", "cheapest", "largest", "smallest", "rank"},
    "aggregation_count": {"count", "how many", "number", "total"},
    "aggregation_average": {"average", "mean", "round"},
    "tie_break": {"tie", "alphabetical", "alphabetically"},
    "write_verification": WRITE_WORDS | {"side effect", "before writing", "target"},
    "identity_resolution": {"identity", "recipient", "contact", "resolve", "ambiguous", "lookup"},
    "timed_monitoring": {"monitor", "watch", "wait", "deadline", "minute", "minutes", "poll"},
}

OPERATION_COMPONENT_ALIASES: dict[str, set[str]] = {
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
    "write": WRITE_WORDS | {"side effect", "complete", "completion"},
}


def operation_match(required: str, query_text: str, phase_flags: set[str]) -> bool:
    req = str(required or "").strip().lower().replace("-", "_")
    if not req:
        return False
    readable = req.replace("_", " ")
    if req in phase_flags or readable in query_text or req in query_text:
        return True
    aliases = OPERATION_ALIASES.get(req, set())
    if contains_word_or_phrase(query_text, aliases):
        return True
    parts = [part for part in re.split(r"[_\\W]+", req) if len(part) > 2]
    if not parts:
        return False
    hits = 0
    for part in parts:
        if part in phase_flags or contains_word_or_phrase(query_text, OPERATION_COMPONENT_ALIASES.get(part, {part})):
            hits += 1
    if "write" in parts and "write_intent_detected" in phase_flags:
        hits += 1
    return hits >= (2 if len(parts) > 1 else 1)


def family_requirement_match(required: str, query_text: str, query_families: set[str], current_families: set[str] | None = None) -> bool:
    req = str(required or "").strip().lower().replace(" ", "")
    if not req:
        return False
    families = {fam.lower().replace(" ", "") for fam in (query_families | (current_families or set()))}
    if any(req in fam or fam in req for fam in families):
        return True
    return req in query_text.replace(" ", "")


def phrase_match(phrase: Any, query_text: str, *, flexible: bool = True) -> bool:
    text = str(phrase or "").strip().lower()
    if not text:
        return False
    if " " in text or "_" in text or "-" in text:
        if text.replace("_", " ") in query_text or text in query_text:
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
            for tok in raw_tokenize(re.sub(r"<[^>]+>", " ", text))
            if len(tok) > 2 and tok not in stop
        ]
        query_tokens = {tok.rstrip("s") for tok in raw_tokenize(query_text)}
        if not phrase_tokens:
            return False
        hits = sum(1 for tok in phrase_tokens if tok in query_tokens)
        needed = len(phrase_tokens) if len(phrase_tokens) <= 2 else max(2, int(len(phrase_tokens) * 0.66 + 0.999))
        return hits >= needed
    return text.rstrip("s") in {tok.rstrip("s") for tok in raw_tokenize(query_text)}


GENERIC_EXACT_TRIGGER_TOKENS = {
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


def specific_phrase_match(phrase: Any, query_text: str) -> bool:
    """Return true only for exact-trigger phrases with real lexical bite.

    Exact-match memories should not activate just because a task mentions broad
    words like "message" or "sent me". They need a distinctive trigger such as
    "last message", "discount code", "newly available", or a concrete phrase
    from must_match_any.
    """

    text = str(phrase or "").strip().lower()
    if not text:
        return False
    if text in query_text or text.replace("_", " ") in query_text:
        tokens = [tok for tok in raw_tokenize(text) if tok not in GENERIC_EXACT_TRIGGER_TOKENS and len(tok) > 2]
        if len(tokens) >= 2:
            return True
        if any(marker in text for marker in ("last ", "latest", "earliest", "only ", "before ", "after ", "discount code", "coupon", "newly available")):
            return True
    tokens = [
        tok.rstrip("s")
        for tok in raw_tokenize(re.sub(r"<[^>]+>", " ", text))
        if len(tok) > 2 and tok not in GENERIC_EXACT_TRIGGER_TOKENS
    ]
    query_tokens = {tok.rstrip("s") for tok in raw_tokenize(query_text)}
    return len(tokens) >= 2 and sum(1 for tok in tokens if tok in query_tokens) >= min(len(tokens), 2)


def applicability_gate(
    card: dict[str, Any],
    query: Any,
    *,
    phase_flags: set[str],
    query_families: set[str],
    current_families: set[str] | None = None,
) -> tuple[bool, str, float]:
    index = card.get("_retrieval_index") if isinstance(card.get("_retrieval_index"), dict) else {}
    applicability = card.get("applicability") if isinstance(card.get("applicability"), dict) else {}
    if not applicability and isinstance(index.get("applicability"), dict):
        applicability = index.get("applicability") or {}
    if not applicability:
        return True, "no_applicability_fallback", 0.0
    mode = str(applicability.get("activation_mode") or "default")
    if mode in {"review_only", "disabled"}:
        return False, f"applicability_{mode}", 0.0
    query_text = json.dumps(query, ensure_ascii=False, default=str).lower()
    task_categories = query_categories(query, phase_flags)
    card_categories = {str(x) for x in as_list(applicability.get("task_category")) if str(x)}
    category_hit = bool(card_categories & task_categories)
    app_hits = [
        app
        for app in as_list(applicability.get("required_apps"))
        if family_requirement_match(str(app), query_text, query_families, current_families)
    ]
    required_apps = [str(x) for x in as_list(applicability.get("required_apps")) if str(x)]
    if required_apps and not app_hits:
        return False, "applicability_required_apps_absent", 0.0
    if any(phrase_match(item, query_text, flexible=False) for item in as_list(applicability.get("must_not_match_any"))):
        return False, "applicability_negative_scope", 0.0
    must_all = [item for item in as_list(applicability.get("must_match_all")) if str(item).strip()]
    must_all_hit = bool(must_all) and all(
        phrase_match(item, query_text) or family_requirement_match(str(item), query_text, query_families, current_families)
        for item in must_all
    )
    if must_all and not must_all_hit:
        return False, "applicability_must_match_all_absent", 0.0
    must_any = [item for item in as_list(applicability.get("must_match_any")) if str(item).strip()]
    any_hit = any(phrase_match(item, query_text) for item in must_any)
    specific_any_hit = any(specific_phrase_match(item, query_text) for item in must_any)
    if must_any and not any_hit:
        return False, "applicability_must_match_any_absent", 0.0
    state_reqs = {str(x) for x in as_list(applicability.get("state_triggers")) if str(x)}
    state_hit = bool(state_reqs & phase_flags)
    op_hits = [
        op
        for op in as_list(applicability.get("required_operations"))
        if operation_match(str(op), query_text, phase_flags)
    ]
    required_ops = [str(x) for x in as_list(applicability.get("required_operations")) if str(x)]
    if must_all and not must_all_hit and mode in {"exact_trigger", "pre_write"}:
        return False, "applicability_must_match_all_absent", 0.0
    if required_ops and not op_hits:
        # Operation labels are LLM-generated abstractions. If the task strongly
        # matches apps, triggers, categories, or execution state, absence of a
        # lexical operation hit should not suppress a relevant skill.
        strong_scope_hit = bool(app_hits) and (category_hit or any_hit or must_all_hit or state_hit)
        if not strong_scope_hit:
            return False, "applicability_required_operations_absent", 0.0
    if mode == "state_triggered" and state_reqs and not state_hit:
        return False, "applicability_state_trigger_absent", 0.0
    if mode == "pre_write" and "write_intent_detected" not in phase_flags:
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


class BM25Index:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self.docs = docs
        self.doc_tokens = [tokenize(doc.get("_search_text") or "") for doc in docs]
        self.lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avgdl = sum(self.lengths) / max(1, len(self.lengths))
        self.df: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            self.df.update(set(tokens))

    def score(self, query: Any, doc_index: int) -> float:
        query_terms = tokenize(query)
        if not query_terms:
            return 0.0
        tf = Counter(self.doc_tokens[doc_index])
        dl = self.lengths[doc_index] or 1
        k1 = 1.2
        b = 0.75
        score = 0.0
        n = max(1, len(self.docs))
        for term in query_terms:
            if term not in tf:
                continue
            idf = math.log(1 + (n - self.df[term] + 0.5) / (self.df[term] + 0.5))
            denom = tf[term] + k1 * (1 - b + b * dl / max(1e-6, self.avgdl))
            score += idf * (tf[term] * (k1 + 1)) / denom
        return score


def initial_task_flags(task_text: str) -> set[str]:
    text = task_text.lower()
    flags: set[str] = set()
    if contains_word_or_phrase(text, DATE_WORDS):
        flags.add("date_window_ambiguous")
    if any(word in text for word in ("monitor", "watch", "wait", "deadline", "as soon as", "after exactly", "exactly", "minutes", "minute", "no reply", "no-reply", "reply", "replies", "poll")):
        flags.add("timed_monitoring")
    if any(word in text for word in ("crime rate", "values increase", "values decrease", "rate increased", "rate decreased", "zip code", "zip codes")):
        flags.add("metric_monitoring")
    if any(word in text for word in ("discount code", "discount codes", "coupon", "available", "becomes available", "new codes")):
        flags.add("availability_monitoring")
    if any(word in text for word in ("discount code", "discount codes", "coupon", "new codes")):
        flags.add("discount_code_monitoring")
    if contains_word_or_phrase(text, WRITE_WORDS):
        flags.add("write_intent_detected")
    if contains_word_or_phrase(text, AMBIGUITY_WORDS):
        flags.add("ambiguous_lookup")
    if contains_word_or_phrase(text, REPEATED_WORDS):
        flags.add("repeated_equivalent_call")
    if "if no" in text or "if there are no" in text or "empty" in text:
        flags.add("empty_result")
    if "write_intent_detected" in flags and (
        flags
        & {
            "timed_monitoring",
            "availability_monitoring",
            "discount_code_monitoring",
            "metric_monitoring",
            "date_window_ambiguous",
            "ambiguous_lookup",
            "repeated_equivalent_call",
        }
    ):
        flags.add("pending_obligation_open")
        flags.add("premature_finalization_risk")
    return flags


def result_items(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        for key in ("items", "events", "contacts", "emails", "messages", "results", "records", "properties"):
            if isinstance(value.get(key), list):
                return value[key]
    return []


EMPTY_COLLECTION_KEYS = ("events", "emails", "contacts", "messages", "results", "records", "properties", "items")


def collection_lengths(value: Any) -> dict[str, int]:
    lengths: dict[str, int] = {}
    if isinstance(value, list):
        lengths["$"] = len(value)
    if isinstance(value, dict):
        for key in EMPTY_COLLECTION_KEYS:
            item = value.get(key)
            if isinstance(item, (list, dict)):
                lengths[key] = len(item)
        cart = value.get("cart")
        if isinstance(cart, (list, dict)):
            lengths["cart"] = len(cart)
    return lengths


def has_empty_result(value: Any) -> bool:
    if value in (None, "", {}) or value == []:
        return True
    if not isinstance(value, dict):
        return False
    lengths = collection_lengths(value)
    if any(length == 0 for length in lengths.values()):
        total_values = [
            value.get("total"),
            value.get("count"),
            value.get("total_emails"),
            value.get("total_returned_emails"),
            value.get("total_returned"),
        ]
        if any(total in (0, None) for total in total_values) or lengths:
            return True
    if isinstance(value.get("cart"), dict) and not value.get("cart"):
        return True
    return False


def pagination_incomplete(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    if value.get("has_more") is True:
        return True
    lengths = collection_lengths(value)
    returned = max(lengths.values()) if lengths else 0
    for total_key, returned_key in (
        ("total", None),
        ("count", None),
        ("total_emails", "total_returned_emails"),
        ("total_records", "total_returned_records"),
        ("total_items", "total_returned_items"),
    ):
        total = value.get(total_key)
        explicit_returned = value.get(returned_key) if returned_key else None
        if isinstance(total, int):
            compared_returned = explicit_returned if isinstance(explicit_returned, int) else returned
            if compared_returned and total > compared_returned:
                return True
    for meta_key in ("metadata", "range", "emails_range"):
        meta = value.get(meta_key)
        if isinstance(meta, dict):
            total = meta.get("total")
            returned_meta = meta.get("returned") or meta.get("limit")
            if isinstance(total, int) and isinstance(returned_meta, int) and total > returned_meta:
                return True
    return False


def is_lookup_like_function(tool: str | None) -> bool:
    name = str(tool or "").split(".", 1)[-1].lower()
    return any(part in name for part in ("lookup", "resolve", "get_user_id", "search_user", "find_user", "match"))


def ambiguous_lookup(value: Any, tool: str | None) -> bool:
    text = json.dumps(value, ensure_ascii=False, default=str).lower()
    if any(marker in text for marker in ("candidates", "matches", "multiple", "ambiguous")):
        return True
    if is_lookup_like_function(tool):
        if isinstance(value, list) and len(value) > 1:
            return True
        if isinstance(value, dict) and len(value) > 1 and not any(key in value for key in EMPTY_COLLECTION_KEYS):
            return True
    return False


def detect_state_flags(
    observation: Any,
    *,
    tool: str | None = None,
    args: dict[str, Any] | None = None,
    history: list[dict[str, Any]] | None = None,
    proposed_tool: str | None = None,
    proposed_args: dict[str, Any] | None = None,
) -> set[str]:
    flags: set[str] = set()
    if isinstance(observation, dict):
        status_text = str(observation.get("status") or observation.get("result_status") or "").lower()
        summary_text = str(observation.get("summary") or observation.get("observation_summary") or "").lower()
        if status_text in {"empty", "null"}:
            flags.add("empty_result")
        if status_text == "error":
            flags.add("tool_error")
        if any(marker in summary_text for marker in ("0 items", "empty", "no matching", "no results", "null")):
            flags.add("empty_result")
    if has_empty_result(observation):
        flags.add("empty_result")
    if ambiguous_lookup(observation, tool):
        flags.add("ambiguous_lookup")
    if isinstance(observation, dict):
        if any(
            key in observation and observation.get(key) is None
            for key in ("id", "event_id", "contact_id", "email_id", "conversation_id")
        ):
            flags.add("null_lookup")
        if pagination_incomplete(observation):
            flags.add("pagination_incomplete")
    if tool and history:
        current_key = json.dumps({"tool": tool, "args": args or {}}, sort_keys=True, default=str)
        seen = 0
        for row in history[-8:]:
            row_key = json.dumps({"tool": row.get("tool"), "args": row.get("args") or {}}, sort_keys=True, default=str)
            if row_key == current_key:
                seen += 1
        if seen >= 2:
            flags.add("repeated_equivalent_call")
    target_tool = proposed_tool or tool or ""
    target_args = proposed_args or args or {}
    if target_tool and is_environment_mutation_tool(target_tool):
        flags.add("notification_received")
    elif target_tool and is_write_function(target_tool):
        flags.add("write_intent_detected")
        arg_text = json.dumps(target_args, ensure_ascii=False, default=str).lower()
        if any(marker in arg_text for marker in ("null", "none", "\"\"", "<id>", "unknown")):
            flags.add("write_target_unresolved")
        if contains_word_or_phrase(arg_text, DATE_WORDS):
            flags.add("date_window_ambiguous")
    if target_tool and function_family(target_tool) in {"AgentUserInterface", "UserInterface"}:
        flags.add("finalization_ready")
    return flags


def function_lookup_key(tool: str) -> str:
    return f"function::{tool}"


def concise_function_text(card: dict[str, Any], tool: str) -> str:
    pieces = []
    if card.get("what_it_does"):
        pieces.append(compact_text(card.get("what_it_does"), 180))
    rules = [compact_text(x.get("content") if isinstance(x, dict) else x, 150) for x in (as_list(card.get("usage_rules")) or as_list(card.get("usage_patterns")) or as_list(card.get("when_to_use")))[:2]]
    mistakes = [compact_text(x.get("content") if isinstance(x, dict) else x, 150) for x in (as_list(card.get("common_mistakes")) or as_list(card.get("common_errors")) or as_list(card.get("when_not_to_use")))[:1]]
    effects = [compact_text(x.get("content") if isinstance(x, dict) else x, 150) for x in (as_list(card.get("side_effects")) or as_list(card.get("write_side_effects")) or as_list(card.get("safe_usage_notes")))[:1]]
    if rules:
        pieces.append("Use: " + " ".join(rules))
    if mistakes:
        pieces.append("Avoid: " + " ".join(mistakes))
    if effects:
        pieces.append("Side effect: " + " ".join(effects))
    return f"Tool Memory for {tool}: " + compact_text(" ".join(pieces), 650)


def compact_skill_text(card: dict[str, Any]) -> str:
    memory_type = card.get("memory_type") or "skill"
    title = card.get("title") or "Untitled"
    skill = card.get("skill") if isinstance(card.get("skill"), dict) else {}
    evidence = card.get("evidence") if isinstance(card.get("evidence"), dict) else {}
    pieces = [
        f"[{memory_type}] {title}",
        f"Use when: {compact_text(card.get('applies_when') or card.get('trigger'), 180)}" if (card.get("applies_when") or card.get("trigger")) else "",
        f"Solves: {compact_text(card.get('solves'), 160)}" if card.get("solves") else "",
        "Tags: " + ", ".join(str(x) for x in as_list(card.get("tags"))[:8]) if card.get("tags") else "",
        f"Core rule: {compact_text(skill.get('core_rule'), 220)}" if skill.get("core_rule") else "",
        "Complete when: " + "; ".join(compact_text(x, 140) for x in as_list(skill.get("completion_condition"))[:2]) if skill.get("completion_condition") else "",
        "Success contrast: " + "; ".join(compact_text(x, 140) for x in as_list(skill.get("success_contrast"))[:2]) if skill.get("success_contrast") else "",
        "Failure contrast: " + "; ".join(compact_text(x, 140) for x in as_list(skill.get("failure_contrast"))[:2]) if skill.get("failure_contrast") else "",
        "Recover: " + "; ".join(compact_text(x, 140) for x in as_list(skill.get("recovery"))[:2]) if skill.get("recovery") else "",
        "Efficiency: " + "; ".join(compact_text(x, 120) for x in as_list(skill.get("efficiency"))[:1]) if skill.get("efficiency") else "",
        "Feedback seen: " + "; ".join(compact_text(x, 100) for x in as_list(evidence.get("observed_feedback"))[:2]) if evidence.get("observed_feedback") else "",
        "State transition: " + "; ".join(compact_text(x, 120) for x in as_list(evidence.get("state_transition"))[:1]) if evidence.get("state_transition") else "",
        "Good example: " + compact_text(as_list(evidence.get("good_examples"))[0], 140) if as_list(evidence.get("good_examples")) else "",
        "Bad example: " + compact_text(as_list(evidence.get("bad_examples"))[0], 140) if as_list(evidence.get("bad_examples")) else "",
        "Functions used: " + ", ".join(str(x) for x in as_list(card.get("functions_used"))[:8]) if card.get("functions_used") else "",
    ]
    body = " ".join(piece for piece in pieces if piece)
    return compact_text(body, 1200)


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def trim_to_token_budget(lines: list[str], max_tokens: int) -> str:
    out: list[str] = []
    used = 0
    for line in lines:
        cost = approx_tokens(line)
        if out and used + cost > max_tokens:
            break
        out.append(line)
        used += cost
    return "\n".join(out)


class RuntimeMemoryRetriever:
    def __init__(
        self,
        *,
        function_bank_path: Path,
        skill_bank_path: Path,
        skill_index_path: Path | None = None,
        skill_graph_path: Path | None = None,
        llm_rerank_memory: bool = False,
    ) -> None:
        self.function_cards = read_jsonl(function_bank_path)
        self.skill_cards = [card for card in read_jsonl(skill_bank_path) if card.get("status") not in {"deprecated", "disabled"}]
        self.skill_index_rows = read_jsonl(skill_index_path) if skill_index_path and skill_index_path.exists() else []
        self.skill_index_by_id = {str(row.get("card_id")): row for row in self.skill_index_rows if row.get("card_id")}
        self.skill_edges = (
            read_jsonl(skill_graph_path)
            if skill_graph_path and skill_graph_path.exists() and skill_graph_path.is_file()
            else []
        )
        self.llm_rerank_memory = llm_rerank_memory
        self.function_by_tool = {}
        for card in self.function_cards:
            tool = str(card.get("tool") or "").strip()
            card_id = str(card.get("card_id") or "").strip()
            if tool:
                self.function_by_tool[tool] = card
            if card_id.startswith("function::"):
                self.function_by_tool[card_id.replace("function::", "", 1)] = card
        self.skill_docs = []
        for card in self.skill_cards:
            row = dict(card)
            index_row = self.skill_index_by_id.get(str(row.get("card_id")))
            if index_row:
                row["_retrieval_index"] = index_row
            row["_search_text"] = skill_text(row)
            self.skill_docs.append(row)
        self.skill_index = BM25Index(self.skill_docs)
        self.out_edges: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for edge in self.skill_edges:
            if edge.get("status") == "active" and edge.get("from_card_id") and edge.get("to_card_id"):
                self.out_edges[str(edge["from_card_id"])].append(edge)
        self.skill_by_id = {str(card.get("card_id")): card for card in self.skill_cards if card.get("card_id")}

    def _policy_threshold(self, card: dict[str, Any], phase_flags: set[str]) -> float | None:
        policy = str(card.get("runtime_policy") or "default_retrieval")
        if policy in {"review_only", "disabled"}:
            return None
        if policy == "default_retrieval":
            return 1.5
        if policy == "exact_match_only":
            return 4.0
        if policy == "state_triggered_only":
            if not phase_flags:
                return None
            return 1.0
        return 2.5

    def _score_skills(
        self,
        query: Any,
        *,
        phase_flags: set[str],
        current_families: set[str] | None = None,
    ) -> list[tuple[float, dict[str, Any], str]]:
        scored: list[tuple[float, dict[str, Any], str]] = []
        query_text = json.dumps(query, ensure_ascii=False, default=str)
        query_tokens = set(tokenize(query_text))
        query_families = infer_text_families(query)
        for idx, card in enumerate(self.skill_docs):
            threshold = self._policy_threshold(card, phase_flags)
            if threshold is None:
                continue
            app_allowed, app_reason, app_bonus = applicability_gate(
                card,
                query,
                phase_flags=phase_flags,
                query_families=query_families,
                current_families=current_families,
            )
            if not app_allowed:
                continue
            score = self.skill_index.score(query, idx) + app_bonus
            families = card_runtime_families(card)
            primary_families = primary_skill_families(card) or families
            families_lower = {fam.lower() for fam in primary_families}
            family_overlap = query_families & primary_families
            current_family_overlap = (current_families or set()) & primary_families
            if family_overlap:
                score += 0.8 * len(family_overlap)
            if current_family_overlap:
                score += 0.9 * len(current_family_overlap)
            if query_tokens & families_lower:
                score += 0.4
            family_mismatch = primary_families - query_families
            mismatch_penalty = 0.0
            if query_families and family_mismatch:
                mismatch_penalty = min(2.0, 0.45 * len(family_mismatch))
                if len(query_families) <= 2 and len(primary_families) > len(family_overlap):
                    mismatch_penalty += min(2.4, 0.8 * len(family_mismatch))
                score -= mismatch_penalty
            tags = derived_retrieval_tags(card)
            qtags = query_tags(query, phase_flags)
            tag_overlap = tags & qtags
            if tag_overlap:
                score += 0.4 * len(tag_overlap)
            category_overlap = skill_categories(card) & query_categories(query, phase_flags)
            # New compact-schema retrieval is lexical-first. Category labels are
            # kept only for diagnostics and task-start diversity, because broad
            # old labels such as group_reply_monitoring over-select unrelated
            # cards when title/trigger/tag already provide cleaner evidence.
            if "timed_monitoring" in query_categories(query, phase_flags) and "date_calendar" in skill_categories(card) and "timed_monitoring" not in skill_categories(card):
                score -= 0.9
            if card.get("runtime_policy") == "exact_match_only":
                trigger_tokens = set(tokenize({"title": card.get("title"), "applies_when": card.get("applies_when"), "trigger": card.get("trigger")}))
                if query_families and not family_overlap:
                    continue
                if len(query_tokens & trigger_tokens) < 2:
                    continue
                score += 4.0
            if score >= threshold:
                reason = (
                    f"score={score:.2f}, threshold={threshold:.2f}, policy={card.get('runtime_policy')}, "
                    f"{app_reason}, "
                    f"primary_families={sorted(primary_families)}, family_overlap={sorted(family_overlap)}, "
                    f"family_mismatch={sorted(family_mismatch)}, mismatch_penalty={mismatch_penalty:.2f}, "
                    f"current_family_overlap={sorted(current_family_overlap)}, tag_overlap={sorted(tag_overlap)}, "
                    f"category_overlap={sorted(category_overlap)}"
                )
                scored.append((score, card, reason))
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored

    def _expand_graph_one_hop(
        self,
        cards: list[dict[str, Any]],
        *,
        max_cards: int,
        query: Any,
        phase_flags: set[str],
        current_families: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        # Schema-diet runtime does not consume skill graphs by default.
        return cards[:max_cards]

    def _maybe_llm_rerank(self, query: Any, candidates: list[tuple[float, dict[str, Any], str]], top_k: int) -> list[tuple[float, dict[str, Any], str]]:
        if not self.llm_rerank_memory:
            return candidates[:top_k]
        from rtm_gaia2.llm_clients import call_azure_chat, extract_json_object

        payload = {
            "query": query,
            "candidates": [
                {
                    "rank": idx,
                    "card_id": card.get("card_id"),
                    "title": card.get("title"),
                    "memory_type": card.get("memory_type"),
                    "runtime_policy": card.get("runtime_policy"),
                    "trigger": card.get("trigger"),
                    "runtime_prompt_view": card.get("runtime_prompt_view"),
                }
                for idx, (_, card, _) in enumerate(candidates[:10], start=1)
            ],
        }
        prompt = (
            "Select at most 3 runtime memory candidates that are truly relevant. "
            "Return JSON only: {\"selected_ranks\":[1,2]}.\n"
            + json.dumps(payload, ensure_ascii=False, indent=2)
        )
        parsed = extract_json_object(call_azure_chat(prompt, model="gpt-5.5", reasoning_effort="low"))
        selected = []
        for rank in parsed.get("selected_ranks") or []:
            try:
                idx = int(rank) - 1
            except Exception:
                continue
            if 0 <= idx < min(10, len(candidates)):
                selected.append(candidates[idx])
        return selected[:top_k] or candidates[:top_k]

    @staticmethod
    def _selected_diagnostics(
        selected: list[dict[str, Any]],
        candidates: list[tuple[float, dict[str, Any], str]],
    ) -> list[dict[str, Any]]:
        by_id = {str(card.get("card_id")): (score, reason) for score, card, reason in candidates}
        rows = []
        for card in selected:
            card_id = str(card.get("card_id"))
            score, reason = by_id.get(card_id, (None, "graph_expanded" if card.get("_graph_expanded") else "selected"))
            rows.append(
                {
                    "card_id": card.get("card_id"),
                    "title": card.get("title"),
                    "policy": card.get("runtime_policy"),
                    "score": score,
                    "reason": reason,
                    "applicability": card.get("applicability"),
                    "graph_expanded": bool(card.get("_graph_expanded")),
                    "graph_edge_id": card.get("_graph_edge_id"),
                }
            )
        return rows

    @staticmethod
    def _select_task_start_candidates(
        task_text: str,
        candidates: list[tuple[float, dict[str, Any], str]],
    ) -> list[tuple[float, dict[str, Any], str]]:
        if not candidates:
            return []
        task_categories = query_categories(task_text, initial_task_flags(task_text))
        max_cards = 3 if task_categories & {"timed_monitoring", "metric_monitoring", "availability_monitoring", "discount_code_monitoring"} else 2
        selected: list[tuple[float, dict[str, Any], str]] = []
        selected_ids: set[str] = set()
        selected_categories: set[str] = set()
        top_score = max(float(candidates[0][0]), 0.0)
        strong_floor = max(1.0, top_score * 0.70)
        strong_candidates = [item for item in candidates if float(item[0]) >= strong_floor]

        def add(item: tuple[float, dict[str, Any], str]) -> bool:
            card = item[1]
            card_id = str(card.get("card_id") or card.get("title") or "")
            if card_id in selected_ids:
                return False
            selected.append(item)
            selected_ids.add(card_id)
            selected_categories.update(skill_categories(card))
            return True

        # Retrieval is score-first. Category diversity is allowed only among
        # strong candidates, so a weak card cannot displace the best task match
        # merely because it shares a broad label such as date_calendar.
        for item in strong_candidates:
            card_categories = skill_categories(item[1])
            if generic_guardrail(item[1]) and len(selected) < min(2, max_cards):
                specific_available = any(
                    not generic_guardrail(other[1])
                    and str(other[1].get("card_id")) not in selected_ids
                    and (skill_categories(other[1]) & task_categories)
                    for other in strong_candidates
                )
                if specific_available:
                    continue
            if "date_calendar" in card_categories and "date_calendar" in selected_categories and not (card_categories & {"timed_monitoring", "metric_monitoring", "availability_monitoring", "discount_code_monitoring"}):
                continue
            add(item)
            if len(selected) >= max_cards:
                break
        if len(selected) < max_cards:
            for item in candidates:
                add(item)
                if len(selected) >= max_cards:
                    break
        return selected[:max_cards]

    def retrieve_task_start(self, task_text: str) -> dict[str, Any]:
        flags = initial_task_flags(task_text)
        candidates = self._score_skills(task_text, phase_flags=flags)
        if self.llm_rerank_memory:
            selected_tuples = self._maybe_llm_rerank(task_text, candidates, 3)
        else:
            selected_tuples = self._select_task_start_candidates(task_text, candidates)
        max_cards = 3 if query_categories(task_text, flags) & {"timed_monitoring", "metric_monitoring", "availability_monitoring", "discount_code_monitoring"} else 2
        selected = [card for _, card, _ in selected_tuples[:max_cards]]
        selected = self._expand_graph_one_hop(selected, max_cards=max_cards, query=task_text, phase_flags=flags)
        lines = [compact_skill_text(card) for card in selected]
        return {
            "phase": "task_start",
            "flags": sorted(flags),
            "skills": selected,
            "functions": [],
            "diagnostics": [{"card_id": c.get("card_id"), "reason": r, "score": s} for s, c, r in candidates[:5]],
            "selected_diagnostics": self._selected_diagnostics(selected, candidates),
            "rendered_text": trim_to_token_budget(lines, 1000),
        }

    def retrieve_pre_tool_call(self, tool: str, args: dict[str, Any] | None = None, task_text: str = "") -> dict[str, Any]:
        function_card = None if is_environment_mutation_tool(tool) else self.function_by_tool.get(tool)
        flags = {"write_intent_detected"} if is_write_function(tool) or (function_card and function_card.get("side_effects")) else set()
        query = {
            "task_text": task_text,
            "tool": tool,
            "args": args or {},
            "phase": "pre_tool_call",
            "intent": "write target side effect verify" if flags else "tool usage",
        }
        skills: list[dict[str, Any]] = []
        diagnostics = []
        if flags:
            current_families = {function_family(tool)}
            candidates = self._score_skills(query, phase_flags=flags, current_families=current_families)
            write_candidates = []
            for score, card, reason in candidates:
                if skill_matches_tool_for_pre_call(card, tool, task_text):
                    bonus = pre_tool_specificity_bonus(card, tool, task_text)
                    if bonus:
                        reason = f"{reason}, pre_tool_specificity_bonus={bonus:.1f}"
                    write_candidates.append((score + bonus, card, reason))
            write_candidates.sort(key=lambda item: item[0], reverse=True)
            selected = self._maybe_llm_rerank(query, write_candidates, 1) if write_candidates else []
            skills = [card for _, card, _ in selected[:1]]
            diagnostics = [{"card_id": c.get("card_id"), "reason": r, "score": s} for s, c, r in (write_candidates or candidates)[:5]]
        lines = []
        if function_card:
            lines.append(concise_function_text(function_card, tool))
        lines.extend(compact_skill_text(card) for card in skills)
        return {
            "phase": "pre_tool_call",
            "flags": sorted(flags),
            "skills": skills,
            "functions": [function_card] if function_card else [],
            "diagnostics": diagnostics,
            "selected_diagnostics": self._selected_diagnostics(skills, write_candidates if flags else []),
            "rendered_text": trim_to_token_budget(lines, 800),
        }

    def retrieve_state_triggered(
        self,
        *,
        observation: Any,
        tool: str | None = None,
        args: dict[str, Any] | None = None,
        task_text: str = "",
        history: list[dict[str, Any]] | None = None,
        proposed_tool: str | None = None,
        proposed_args: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        real_flags = detect_state_flags(
            observation,
            tool=tool,
            args=args,
            history=history,
            proposed_tool=proposed_tool,
            proposed_args=proposed_args,
        )
        task_flags = initial_task_flags(task_text)
        # Task-level flags are useful for semantic scoring, but they are not
        # enough to justify a mid-execution injection. State-triggered memory
        # should fire because the current observation/proposed action changed
        # the execution state, not merely because the original task mentions
        # dates, writes, ambiguity, or multiple branches.
        scoring_flags = set(real_flags) | set(task_flags)
        query = {
            "task_text": task_text,
            "tool": tool,
            "proposed_tool": proposed_tool,
            "args": args or {},
            "observation_summary": compact_text(observation, 600),
            "state_flags": sorted(real_flags),
            "task_flags": sorted(task_flags),
            "phase": "state_triggered",
        }
        current_families = {
            function_family(str(x))
            for x in (tool, proposed_tool)
            if x
        }
        candidates = self._score_skills(query, phase_flags=scoring_flags, current_families=current_families or None)
        state_candidates = []
        state_text = " ".join(real_flags).replace("_", " ")
        query_families = infer_text_families(query)
        for score, card, reason in candidates:
            text = skill_text(card).lower()
            card_families = card_runtime_families(card)
            family_overlap = bool(query_families & card_families)
            current_family_overlap = bool(current_families & card_families)
            trigger_overlap = any(tok in text for tok in state_text.split())
            state_trigger_overlap = bool(derived_state_triggers(card) & real_flags)
            if card.get("runtime_policy") == "state_triggered_only" and state_trigger_overlap:
                state_candidates.append((score, card, reason))
            elif current_families:
                if current_family_overlap and (state_trigger_overlap or trigger_overlap):
                    state_candidates.append((score, card, reason))
            elif trigger_overlap and family_overlap:
                state_candidates.append((score, card, reason))
        selected = self._maybe_llm_rerank(query, state_candidates, 1) if state_candidates else []
        skills = [card for _, card, _ in selected[:1]]
        next_tool = proposed_tool or tool or ""
        function_card = self.function_by_tool.get(next_tool) if next_tool and not is_environment_mutation_tool(next_tool) else None
        include_function_card = bool(real_flags) or bool(skills) or bool(proposed_tool)
        lines = []
        if function_card and include_function_card:
            lines.append(concise_function_text(function_card, next_tool))
        lines.extend(compact_skill_text(card) for card in skills)
        return {
            "phase": "state_triggered",
            "flags": sorted(real_flags),
            "task_flags": sorted(task_flags),
            "skills": skills,
            "functions": [function_card] if function_card and include_function_card else [],
            "diagnostics": [{"card_id": c.get("card_id"), "reason": r, "score": s} for s, c, r in (state_candidates or candidates)[:5]],
            "selected_diagnostics": self._selected_diagnostics(skills, state_candidates),
            "rendered_text": trim_to_token_budget(lines, 800),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Deterministic runtime memory retriever.")
    ap.add_argument("--function-bank", required=True)
    ap.add_argument("--skill-bank", required=True)
    ap.add_argument("--skill-index")
    ap.add_argument("--skill-graph", default=DEFAULT_SKILL_GRAPH)
    ap.add_argument("--phase", choices=["task_start", "pre_tool_call", "state_triggered"], required=True)
    ap.add_argument("--task", default="")
    ap.add_argument("--tool")
    ap.add_argument("--args-json", default="{}")
    ap.add_argument("--observation-json", default="null")
    ap.add_argument("--history-jsonl")
    ap.add_argument("--proposed-tool")
    ap.add_argument("--proposed-args-json", default="{}")
    ap.add_argument("--llm-rerank-memory", action="store_true")
    ap.add_argument("--output")
    args = ap.parse_args()

    retriever = RuntimeMemoryRetriever(
        function_bank_path=Path(args.function_bank),
        skill_bank_path=Path(args.skill_bank),
        skill_index_path=Path(args.skill_index) if args.skill_index else None,
        skill_graph_path=Path(args.skill_graph) if args.skill_graph else None,
        llm_rerank_memory=args.llm_rerank_memory,
    )
    tool_args = json.loads(args.args_json)
    if args.phase == "task_start":
        result = retriever.retrieve_task_start(args.task)
    elif args.phase == "pre_tool_call":
        if not args.tool:
            raise SystemExit("--tool is required for pre_tool_call")
        result = retriever.retrieve_pre_tool_call(args.tool, tool_args, task_text=args.task)
    else:
        history = read_jsonl(Path(args.history_jsonl)) if args.history_jsonl else []
        result = retriever.retrieve_state_triggered(
            observation=json.loads(args.observation_json),
            tool=args.tool,
            args=tool_args,
            task_text=args.task,
            history=history,
            proposed_tool=args.proposed_tool,
            proposed_args=json.loads(args.proposed_args_json),
        )
    serializable = {
        **result,
        "skills": [
            {
                "card_id": card.get("card_id"),
                "title": card.get("title"),
                "memory_type": card.get("memory_type"),
                "runtime_policy": card.get("runtime_policy"),
            }
            for card in result.get("skills") or []
        ],
        "functions": [
            {"card_id": card.get("card_id"), "tool": card.get("tool"), "app": card.get("app")}
            for card in result.get("functions") or []
            if card
        ],
    }
    if args.output:
        write_json(Path(args.output), serializable)
    print(json.dumps(serializable, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
