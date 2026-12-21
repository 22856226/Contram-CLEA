from __future__ import annotations

import json
import math
import re
import shlex
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha1, sha256
from pathlib import Path
from typing import Any, Iterable

from .memory_v2 import (
    APP_ALIASES,
    OP_ALIASES,
    TaskSignature,
    cosine_bow,
    infer_task_signature,
    jaccard,
    tokenize,
)

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_@.+-]+|[0-9]+|[\u4e00-\u9fff]+")
PHONE_RE = re.compile(r"\+?\d[\d\s().-]{6,}\d")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
ZIP_RE = re.compile(r"\b\d{5}(?:-\d{4})?\b")
ID_TOKEN_RE = re.compile(
    r"\b(?:[a-f0-9]{24,64}|[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12})\b",
    re.IGNORECASE,
)
DATETIME_RE = re.compile(r"\b20\d{2}-\d{1,2}-\d{1,2}[ T]\d{1,2}:\d{2}(?::\d{2})?\b")
DATE_ONLY_RE = re.compile(r"\b20\d{2}-\d{1,2}-\d{1,2}\b")
TIME_ONLY_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AP]M)?\b", re.IGNORECASE)
DATE_RE = re.compile(
    r"\b(?:20\d{2}-\d{1,2}-\d{1,2}|20\d{2}|"
    r"January|February|March|April|May|June|July|August|September|October|November|December|"
    r"today|yesterday|tomorrow|this month|next month|last month|last 60 days)\b",
    re.IGNORECASE,
)
CITY_NAMES = {
    "Stockholm",
    "Copenhagen",
    "Shanghai",
    "Beijing",
    "Lisbon",
    "Porto",
    "Gothenburg",
    "Amherst",
    "Paris",
    "London",
    "New York",
    "Berlin",
    "Tokyo",
}

RUNTIME_PLACEHOLDER_REPLACEMENTS = {
    "<PERSON_NAME>": "the target person",
    "<CITY>": "the target city",
    "<ZIP_CODE>": "the relevant zip code",
    "<SCENARIO_DATE>": "the task reference date",
    "<PHONE_NUMBER>": "the relevant phone number",
    "<EMAIL_ADDRESS>": "the relevant email address",
    "<LONG_TEXT>": "the relevant text",
}

TOOL_FAMILY_CANON = {
    "AgentUserInterface": "UserInterface",
    "EmailClientV2": "Email",
    "Emails": "Email",
    "MessagingAppV2": "Messaging",
    "Messages": "Messaging",
    "Chats": "Chats",
    "Contacts": "Contacts",
    "Calendar": "Calendar",
    "RentAFlat": "RentAFlat",
    "CityApp": "City",
    "City": "City",
    "Shopping": "Shopping",
    "Cabs": "Cabs",
    "Files": "Files",
}

CLI_APP_TO_EVENT_APP = {
    "cabs": "CabApp",
    "calendar": "Calendar",
    "chats": "Chats",
    "city": "CityApp",
    "cloud-drive": "CloudDrive",
    "contacts": "Contacts",
    "emails": "EmailClientV2",
    "messages": "MessagingAppV2",
    "rent-a-flat": "RentAFlat",
    "shopping": "Shopping",
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_id(prefix: str, *parts: Any, length: int = 12) -> str:
    raw = "||".join(json.dumps(p, ensure_ascii=False, sort_keys=True, default=str) for p in parts)
    return f"{prefix}_{sha1(raw.encode('utf-8')).hexdigest()[:length]}"


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return {}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    return n


def write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def discover_scenario_dirs(run_roots: Iterable[str | Path]) -> list[Path]:
    dirs: set[Path] = set()
    for root in run_roots:
        for result_path in Path(root).rglob("result.json"):
            dirs.add(result_path.parent)
    return sorted(dirs)


def infer_model_from_path(path: Path) -> str:
    low = str(path).lower()
    if "gpt55" in low or "gpt-5.5" in low:
        return "GPT55"
    if "claude" in low or "sonnet" in low:
        return "claude_sonnet"
    if "deepseek" in low:
        return "deepseek"
    return "unknown"


def deidentify_text(text: str | None) -> str:
    if not text:
        return ""
    out = str(text)
    out = ID_TOKEN_RE.sub("<ID>", out)
    out = DATETIME_RE.sub("<DATETIME>", out)
    out = DATE_ONLY_RE.sub("<DATE>", out)
    out = TIME_ONLY_RE.sub("<TIME>", out)
    out = EMAIL_RE.sub("<EMAIL_ADDRESS>", out)

    def phone_repl(match: re.Match[str]) -> str:
        value = match.group(0)
        compact = re.sub(r"\s+", "", value)
        if re.fullmatch(r"\d+\.\d+", compact):
            return value
        if len(re.findall(r"\d", value)) < 8:
            return value
        return "<PHONE_NUMBER>"

    out = PHONE_RE.sub(phone_repl, out)
    out = ZIP_RE.sub("<ZIP_CODE>", out)
    out = DATE_RE.sub("<SCENARIO_DATE>", out)
    for city in sorted(CITY_NAMES, key=len, reverse=True):
        out = re.sub(rf"\b{re.escape(city)}\b", "<CITY>", out)
    return " ".join(out.split())


def json_dumps_stable(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def sha256_obj(obj: Any) -> str:
    return sha256_text(json_dumps_stable(obj))


class Pseudonymizer:
    """Stable, per-trajectory deidentifier for observed values.

    The same raw value maps to the same placeholder within one normalized
    trajectory, which preserves equality evidence for joins without leaking
    concrete PII-like strings.
    """

    def __init__(self) -> None:
        self._maps: dict[str, dict[str, str]] = defaultdict(dict)
        self._counts: Counter[str] = Counter()

    def placeholder(self, kind: str, value: Any) -> str:
        key = str(value)
        if key not in self._maps[kind]:
            self._counts[kind] += 1
            self._maps[kind][key] = f"<{kind}_{self._counts[kind]:04d}>"
        return self._maps[kind][key]

    def deidentify_text(self, text: str | None) -> str:
        if not text:
            return ""

        out = str(text)

        out = ID_TOKEN_RE.sub(lambda m: self.placeholder("ID", m.group(0)), out)
        out = DATETIME_RE.sub(lambda m: self.placeholder("DATETIME", m.group(0)), out)
        out = DATE_ONLY_RE.sub(lambda m: self.placeholder("DATE", m.group(0)), out)
        out = TIME_ONLY_RE.sub(lambda m: self.placeholder("TIME", m.group(0)), out)

        def repl_email(match: re.Match[str]) -> str:
            return self.placeholder("EMAIL", match.group(0).lower())

        def repl_phone(match: re.Match[str]) -> str:
            value = match.group(0)
            compact = re.sub(r"\s+", "", value)
            if re.fullmatch(r"\d+\.\d+", compact):
                return value
            if len(re.findall(r"\d", value)) < 8:
                return value
            return self.placeholder("PHONE", value)

        def repl_zip(match: re.Match[str]) -> str:
            return self.placeholder("ZIP", match.group(0))

        out = EMAIL_RE.sub(repl_email, out)
        out = PHONE_RE.sub(repl_phone, out)
        out = ZIP_RE.sub(repl_zip, out)
        for kind in ("ID", "EMAIL", "PHONE", "ZIP", "CITY", "PERSON", "JOB_TITLE", "TITLE_TEXT", "EMAIL_SUBJECT", "QUERY_TEXT", "TEXT", "DATETIME", "DATE", "TIME"):
            for raw_value, placeholder in sorted(self._maps.get(kind, {}).items(), key=lambda item: len(item[0]), reverse=True):
                if not raw_value or len(raw_value) < 2:
                    continue
                if raw_value not in out:
                    continue
                if re.search(r"\w", raw_value):
                    out = re.sub(rf"\b{re.escape(raw_value)}\b", placeholder, out)
                else:
                    out = out.replace(raw_value, placeholder)
        for city in sorted(CITY_NAMES, key=len, reverse=True):
            out = re.sub(
                rf"\b{re.escape(city)}\b",
                lambda m: self.placeholder("CITY", m.group(0)),
                out,
            )

        return " ".join(out.split())

    def deidentify_value(self, value: Any, key_hint: str = "") -> Any:
        key = key_hint.lower()
        if isinstance(value, dict):
            return {k: self.deidentify_value(v, str(k)) for k, v in value.items()}
        if isinstance(value, list):
            return [self.deidentify_value(item, key_hint) for item in value]
        if isinstance(value, str):
            if ID_TOKEN_RE.fullmatch(value):
                return self.placeholder("ID", value)
            if DATETIME_RE.fullmatch(value):
                return self.placeholder("DATETIME", value)
            if DATE_ONLY_RE.fullmatch(value):
                return self.placeholder("DATE", value)
            if TIME_ONLY_RE.fullmatch(value):
                return self.placeholder("TIME", value)
            if EMAIL_RE.fullmatch(value):
                return self.placeholder("EMAIL", value.lower())
            if PHONE_RE.fullmatch(value):
                return self.placeholder("PHONE", value)
            if ZIP_RE.fullmatch(value):
                return self.placeholder("ZIP", value)
            if any(token in key for token in ("email", "mail")) and "@" in value:
                return self.placeholder("EMAIL", value.lower())
            if key in {"sender", "recipient", "recipients", "to", "from", "cc", "bcc"} and "@" in value:
                return self.placeholder("EMAIL", value.lower())
            if "phone" in key:
                return self.placeholder("PHONE", value)
            if "city" in key or "location" in key:
                return self.placeholder("CITY", value)
            if "folder" in key:
                return value
            if key in {"id", "contact_id", "user_id", "conversation_id", "event_id", "email_id", "message_id", "property_id"} or key.endswith("_id"):
                return self.placeholder("ID", value)
            if key in {
                "first_name",
                "last_name",
                "full_name",
                "user_name",
                "contact_name",
                "person",
                "attendee",
                "attendees",
                "participant",
                "participants",
                "sender_name",
                "recipient_name",
            }:
                return self.placeholder("PERSON", value)
            if key in {"job", "job_title", "occupation", "role", "position"}:
                return self.placeholder("JOB_TITLE", value)
            if key in {"subject", "email_subject"}:
                return self.placeholder("EMAIL_SUBJECT", value)
            if key in {"title", "event_title"} or key.endswith("_title"):
                return self.placeholder("TITLE_TEXT", value)
            if key in {"query", "q", "search", "keyword"}:
                return self.placeholder("QUERY_TEXT", value)
            if key in {"content", "message", "text", "body", "description"}:
                if len(value) <= 240:
                    return self.deidentify_text(value)
                excerpt = self.deidentify_text(value[:240])
                return {"text_excerpt_deidentified": excerpt, "char_count": len(value), "sha256": sha256_text(value)}
            if len(value) > 240:
                excerpt = self.deidentify_text(value[:240])
                return {"text_excerpt_deidentified": excerpt, "char_count": len(value), "sha256": sha256_text(value)}
            return self.deidentify_text(value)
        return value

    def redaction_metadata(self) -> dict[str, Any]:
        return {
            "scheme": "per_trajectory_stable_placeholders",
            "placeholder_counts": dict(sorted(self._counts.items())),
        }


def runtime_safe_text(text: str | None) -> str:
    out = deidentify_text(text)
    for placeholder, replacement in RUNTIME_PLACEHOLDER_REPLACEMENTS.items():
        out = out.replace(placeholder, replacement)
    out = out.replace("scenario-relative date", "task reference date")
    out = out.replace("scenario date", "environment reference date")
    out = out.replace("scenario time", "environment reference time")
    out = out.replace("scenario-relative", "task-reference")
    out = out.replace("literal-the task reference date", "literal current-date")
    return " ".join(out.split())


def canonical_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: canonical_value(v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [canonical_value(v) for v in value[:5]]
    if isinstance(value, str):
        if re.search(r"\b20\d{2}-\d{1,2}-\d{1,2}", value) or re.search(r"\b20\d{2}-\d{1,2}-\d{1,2}\s+\d", value):
            return "<SCENARIO_DATE>"
        text = deidentify_text(value)
        if len(text) > 120:
            return "<LONG_TEXT>"
        return text
    if isinstance(value, (int, float)):
        return "<NUMBER>"
    if isinstance(value, bool) or value is None:
        return value
    return str(value)


DATE_TIME_ARG_KEYS = {
    "date",
    "datetime",
    "start",
    "end",
    "start_date",
    "end_date",
    "start_datetime",
    "end_datetime",
    "start_time",
    "end_time",
    "min_date",
    "max_date",
    "due_date",
    "timestamp",
    "time",
}

ID_ARG_KEYS = {
    "id",
    "email_id",
    "event_id",
    "contact_id",
    "user_id",
    "apartment_id",
    "property_id",
    "product_id",
    "item_id",
    "order_id",
    "message_id",
    "conversation_id",
}

TEXT_ARG_KEYS = {
    "query",
    "q",
    "search",
    "keyword",
    "title",
    "subject",
    "body",
    "content",
    "message",
    "description",
    "text",
}

PERSON_ARG_KEYS = {
    "attendee",
    "attendees",
    "participant",
    "participants",
    "contact_name",
    "user_name",
    "person",
    "people",
    "recipient",
    "recipients",
    "sender",
    "senders",
    "to",
    "from",
    "cc",
    "bcc",
}

GROUPING_ENUM_ARG_KEYS = {
    "folder_name",
    "folder",
    "tag",
    "tags",
    "saved_only",
    "furnished_status",
    "floor_level",
    "property_type",
    "bedrooms",
    "bedroom_count",
}


def key_tokens(key: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", key.lower().replace("-", "_")))


def canonical_arg_value(key: str, value: Any) -> Any:
    key_l = key.lower()
    tokens = key_tokens(key_l)
    if isinstance(value, dict):
        return {k: canonical_arg_value(str(k), v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        if key_l in {"attendee", "attendees", "participant", "participants"}:
            return ["<EMAIL>" if any(isinstance(item, str) and EMAIL_RE.search(item) for item in value) else "<PERSON>"]
        if key_l in {"recipient", "recipients", "sender", "senders", "to", "from", "cc", "bcc"}:
            return ["<EMAIL>" if any(isinstance(item, str) and EMAIL_RE.search(item) for item in value) else "<PERSON>"]
        return [canonical_arg_value(key, v) for v in value[:20]]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        if key_l in {"offset", "page", "page_offset"} or "offset" in key_l:
            return "<OFFSET>"
        if key_l in {"limit", "page_size", "max_results"} or "limit" in key_l:
            return "<PAGE_SIZE>"
        if "timeout" in key_l:
            return "<TIMEOUT_SECONDS>"
        if "price" in key_l or "budget" in key_l or "cost" in key_l:
            return "<PRICE>"
        if "age" in key_l:
            return "<AGE>"
        if "count" in key_l or "total" in key_l:
            return "<COUNT>"
        if key_l in {"zip_code", "zipcode", "postal_code"} or "zip" in tokens:
            return "<ZIP_CODE>"
        return "<NUMBER>"
    if isinstance(value, str):
        if key_l in {"command", "cmd"}:
            return "<SHELL_COMMAND>"
        if key_l in {"path1", "src", "source", "source_path", "from_path"}:
            return "<SOURCE_PATH>"
        if key_l in {"path2", "dst", "dest", "destination", "destination_path", "to_path"}:
            return "<DESTINATION_PATH>"
        if key_l in ID_ARG_KEYS or key_l.endswith("_id"):
            return "<ID>"
        if key_l in {"zip_code", "zipcode", "postal_code"} or "zip" in tokens or ZIP_RE.fullmatch(value):
            return "<ZIP_CODE>"
        if key_l in {"product_name", "item_name"}:
            return "<PRODUCT_NAME_OR_TEXT>"
        if "folder" in key_l:
            return "<FOLDER>"
        if key_l in DATE_TIME_ARG_KEYS or bool(tokens & {"date", "datetime", "time", "timestamp"}):
            return "<DATE_OR_TIME>"
        if key_l in {"start", "end"}:
            return "<DATE_OR_TIME>"
        if key_l in PERSON_ARG_KEYS:
            return "<EMAIL>" if EMAIL_RE.search(value) else "<PERSON_OR_CONTACT>"
        if key_l in TEXT_ARG_KEYS:
            return "<TEXT_OR_QUERY>"
        if "path" in key_l or "file" in key_l or "folder" in key_l or "workdir" in key_l:
            return "<PATH>"
        if "price" in key_l or "budget" in key_l or "cost" in key_l:
            return "<PRICE>"
        if "age" in key_l:
            return "<AGE>"
        if "count" in key_l or "total" in key_l:
            return "<COUNT>"
        if key_l == "offset" or "offset" in key_l:
            return "<OFFSET>"
        if key_l == "limit" or "limit" in key_l:
            return "<PAGE_SIZE>"
        if "email" in key_l or EMAIL_RE.search(value):
            return "<EMAIL>"
        if "phone" in key_l or PHONE_RE.search(value):
            return "<PHONE>"
        if "product" in key_l or "item" in key_l:
            return "<PRODUCT_NAME_OR_TEXT>"
        if "city" in key_l or "location" in key_l:
            return "<CITY>"
        if "name" in key_l or key_l in {"person", "attendee", "recipient", "sender"}:
            return "<PERSON_OR_CONTACT>"
        if len(value) > 120:
            return "<LONG_TEXT>"
        return value
    return str(value)


def canonical_args_for(args: Any) -> Any:
    if isinstance(args, dict):
        return {k: canonical_arg_value(str(k), v) for k, v in sorted(args.items())}
    if isinstance(args, list):
        return [canonical_arg_value("item", item) for item in args[:20]]
    return canonical_arg_value("value", args)


def grouping_canonical_arg_value(key: str, value: Any) -> Any:
    key_l = key.lower()
    tokens = key_tokens(key_l)
    if isinstance(value, dict):
        return {k: grouping_canonical_arg_value(str(k), v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [grouping_canonical_arg_value(key, item) for item in value[:20]]
    if key_l in GROUPING_ENUM_ARG_KEYS:
        if isinstance(value, str):
            return value.strip()
        return value
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        if key_l == "offset" or "offset" in key_l:
            return "<OFFSET>"
        if key_l == "limit" or "limit" in key_l or key_l in {"page_size", "max_results"}:
            return "<PAGE_SIZE>"
        if "timeout" in key_l:
            return "<TIMEOUT_SECONDS>"
        if "zip" in tokens:
            return "<ZIP_CODE>"
        return "<NUMBER>"
    if isinstance(value, str):
        if key_l in {"path1", "src", "source", "source_path", "from_path"}:
            return "<SOURCE_PATH>"
        if key_l in {"path2", "dst", "dest", "destination", "destination_path", "to_path"}:
            return "<DESTINATION_PATH>"
        if key_l in ID_ARG_KEYS or key_l.endswith("_id"):
            return "<ID>"
        if key_l in {"zip_code", "zipcode", "postal_code"} or "zip" in tokens or ZIP_RE.fullmatch(value):
            return "<ZIP_CODE>"
        if key_l in DATE_TIME_ARG_KEYS or bool(tokens & {"date", "datetime", "time", "timestamp"}):
            return "<DATE_OR_TIME>"
        if "path" in key_l or "file" in key_l or "folder" in key_l or "workdir" in key_l:
            return "<PATH>"
        if key_l in TEXT_ARG_KEYS or key_l in {"product_name", "item_name"}:
            return "<TEXT_OR_QUERY>"
        if key_l in PERSON_ARG_KEYS or "name" in key_l:
            return "<PERSON_OR_CONTACT>"
        if EMAIL_RE.search(value):
            return "<EMAIL>"
        if PHONE_RE.search(value):
            return "<PHONE>"
        if "city" in key_l or "location" in key_l:
            return "<CITY>"
        if len(value) > 120:
            return "<TEXT_OR_QUERY>"
        return value
    return str(value)


def grouping_canonical_args_for(args: Any) -> Any:
    if isinstance(args, dict):
        return {k: grouping_canonical_arg_value(str(k), v) for k, v in sorted(args.items())}
    if isinstance(args, list):
        return [grouping_canonical_arg_value("item", item) for item in args[:20]]
    return grouping_canonical_arg_value("value", args)


QUOTED_TEXT_RE = re.compile(r"([\"'“”])(.{2,120}?)(\1)")
PERSON_CONTEXT_RE = re.compile(
    r"\b(?:to|from|by|with|for|message|email|contact|attendee|attendees|manager|friend|colleague|person|sender|recipient|asked me to|reply to|sent by|sent from)\s+"
    r"([A-Z][A-Za-zÀ-ÖØ-öø-ÿ'-]+(?:\s+[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'-]+){0,3})"
)
CAPITALIZED_NAME_RE = re.compile(r"\b([A-Z][A-Za-zÀ-ÖØ-öø-ÿ'-]+(?:\s+[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'-]+){1,3})\b")
PRODUCT_CONTEXT_RE = re.compile(
    r"\b(?:(?:one|every|all|each)\s+of\s+)?(?:product|products|item|items|variant|variants)\s+of\s+(?:the\s+)?"
    r"([A-Z][A-Za-z0-9À-ÖØ-öø-ÿ&' -]{2,80}?)(?=(?:\s+(?:and|from|with|whose|that|if|after|before|then)\b)|[,.?]|$)"
)
PRODUCT_VERB_CONTEXT_RE = re.compile(
    r"\b(?:buy|order|purchase|checkout|add to cart|add)\s+(?:one\s+of\s+every\s+variant\s+of\s+|every\s+variant\s+of\s+|the\s+)?"
    r"([A-Z][A-Za-z0-9À-ÖØ-öø-ÿ&' -]{2,80}?)(?=(?:\s+(?:and|from|with|whose|that|if|after|before|then)\b)|[,.?]|$)",
    re.IGNORECASE,
)
TITLE_CONTEXT_RE = re.compile(
    r"\b(?:event|meeting|class|calendar|title|subject|named|called|titled)\s+(?:is\s+|was\s+|contains\s+|called\s+|named\s+|titled\s+)?"
    r"([A-Z][A-Za-z0-9À-ÖØ-öø-ÿ&' -]{2,80}?)(?=(?:\s+(?:and|from|with|whose|that|if|after|before|then|on|at|in)\b)|[,.?]|$)"
)
JOB_CONTEXT_RE = re.compile(
    r"\b(?:job|role|profession|position|works as|working as|employed as|hired as)\s+(?:is\s+|as\s+|a\s+|an\s+)?"
    r"([A-Za-z][A-Za-zÀ-ÖØ-öø-ÿ&' -]{2,80}?)(?=(?:\s+(?:and|from|with|whose|that|if|after|before|then|in|at)\b)|[,.?]|$)",
    re.IGNORECASE,
)
COUNTRY_NAMES = {
    "Portugal",
    "Sweden",
    "Denmark",
    "United States",
    "USA",
    "China",
    "Japan",
    "Germany",
    "France",
    "United Kingdom",
}


def task_for_learning_deidentified(text: str | None) -> str:
    """Backward-compatible name for task text prepared for LLM learning.

    This is intentionally light sanitization, not guaranteed semantic
    deidentification. It removes high-risk deterministic patterns while
    preserving task semantics such as product names, event titles, job titles,
    country/location names, and arbitrary Title Case phrases. Final memory
    artifacts are responsible for generalizing scenario-specific values.
    """
    return task_for_learning_text(text)


def task_for_learning_text(text: str | None) -> str:
    """Lightly sanitize task text without guessing semantic entity types."""
    if not text:
        return ""
    out = str(text)
    out = EMAIL_RE.sub("<EMAIL>", out)
    out = ID_TOKEN_RE.sub("<ID_OR_TOKEN>", out)
    out = re.sub(
        r"\b\d{1,6}\s+[A-Za-z0-9 .'-]+?,\s*[A-Za-z .'-]+,\s*[A-Z]{2}\s*\d{5}(?:-\d{4})?\b",
        "<ADDRESS>",
        out,
    )
    protected: list[str] = []

    def protect(match: re.Match[str]) -> str:
        protected.append(match.group(0))
        return f"__RTM_TIME_PROTECT_{len(protected) - 1:04d}__"

    out = DATETIME_RE.sub(protect, out)
    out = DATE_ONLY_RE.sub(protect, out)
    out = TIME_ONLY_RE.sub(protect, out)

    def phone_repl(match: re.Match[str]) -> str:
        value = match.group(0)
        if len(re.findall(r"\d", value)) < 8:
            return value
        return "<PHONE>"

    out = PHONE_RE.sub(phone_repl, out)
    for idx, value in enumerate(protected):
        out = out.replace(f"__RTM_TIME_PROTECT_{idx:04d}__", value)
    out = re.sub(r"(?<!\w)/(?:Users|home|tmp|var|private|Volumes)/[^\s,;:]+", "<PATH>", out)
    out = re.sub(r"[A-Za-z]:\\[^\s,;:]+", "<PATH>", out)
    return " ".join(out.split())


def value_for_llm_learning(value: Any) -> Any:
    """Lightly sanitize observed values for LLM learning.

    Unlike the legacy stable pseudonymizer, this deliberately does not guess
    whether a string is a person, product, event title, job title, or location.
    It only removes deterministic high-risk patterns and preserves task
    semantics for memory distillation.
    """
    if isinstance(value, dict):
        return {str(k): value_for_llm_learning(v) for k, v in value.items()}
    if isinstance(value, list):
        return [value_for_llm_learning(item) for item in value]
    if isinstance(value, str):
        if len(value) > 2000:
            return {
                "text_excerpt_for_llm": task_for_learning_text(value[:2000]),
                "char_count": len(value),
                "sha256": sha256_text(value),
            }
        return task_for_learning_text(value)
    return value


def tool_family(app: str | None, tool: str | None = None) -> str:
    if app:
        return TOOL_FAMILY_CANON.get(app, app)
    if tool and "." in tool:
        return TOOL_FAMILY_CANON.get(tool.split(".", 1)[0], tool.split(".", 1)[0])
    return "Unknown"


def event_type_for(app: str | None, fn: str | None, is_write: bool | None, raw: dict[str, Any]) -> str:
    blob = f"{app or ''}.{fn or ''}".lower()
    if app == "AgentUserInterface" and fn == "send_message_to_agent":
        return "USER_TURN"
    if app == "AgentUserInterface" and fn == "send_message_to_user":
        return "FINISH"
    if raw.get("error") or fn in {"error"}:
        return "ERROR"
    if "wait" in blob:
        return "WAIT"
    if "notify" in blob or "notification" in blob:
        return "NOTIFY"
    if fn and fn.startswith(("search", "lookup", "find", "list")):
        return "SEARCH"
    if is_write:
        return "WRITE"
    return "READ"


def event_kind_for(app: str | None, fn: str | None, is_write: bool | None, raw: dict[str, Any]) -> str:
    ev_type = event_type_for(app, fn, is_write, raw)
    if ev_type in {"READ", "SEARCH", "WRITE", "FINISH", "NOTIFY"}:
        return ev_type
    return "OTHER"


def step_kind(step: dict[str, Any]) -> str:
    return str(step.get("event_kind") or step.get("event_type") or "OTHER")


def raw_event_result(event: dict[str, Any]) -> Any:
    if "ret" in event:
        return event.get("ret")
    for key in ("result", "output", "observation", "error"):
        if key in event:
            return event.get(key)
    return None


ENVIRONMENT_MUTATION_FUNCTIONS = {
    ("EmailClientV2", "create_and_add_email"),
    ("EmailClientV2", "send_email_to_user_only"),
    ("EmailClientV2", "reply_to_email_from_user"),
    ("EmailClientApp", "create_and_add_email"),
    ("EmailClientApp", "send_email_to_user_only"),
    ("EmailClientApp", "reply_to_email_from_user"),
    ("MessagingApp", "create_and_add_message"),
    ("MessagingAppV2", "create_and_add_message"),
    ("Chats", "create_and_add_message"),
    ("Calendar", "add_calendar_event_by_attendee"),
    ("Shopping", "add_product"),
    ("Shopping", "add_item_to_product"),
    ("Shopping", "add_discount_code"),
    ("CityApp", "update_crime_rate"),
}


def actor_for_event(app: str | None, fn: str | None, raw: dict[str, Any], event_type: str | None = None) -> str:
    event_id = str(raw.get("event_id") or "")
    if event_id.startswith("Event-ENV"):
        return "environment"
    if (str(app or ""), str(fn or "")) in ENVIRONMENT_MUTATION_FUNCTIONS:
        return "environment"
    if str(fn or "").startswith("create_and_add_"):
        return "environment"
    if app == "AgentUserInterface" and fn == "send_message_to_agent":
        args = raw.get("args") if isinstance(raw.get("args"), dict) else {}
        content = str(args.get("content") or "")
        if "[Notification]" in content or content.strip().startswith("[Notification"):
            return "environment"
        return "user_interface"
    if event_type == "USER_TURN":
        return "user_interface"
    return "agent"


def event_source_fields(app: str | None, fn: str | None, raw: dict[str, Any], event_type: str | None = None) -> dict[str, Any]:
    actor = actor_for_event(app, fn, raw, event_type)
    raw_event_id = raw.get("event_id")
    return {
        "raw_event_id": raw_event_id,
        "actor": actor,
        "actor_source": "event_id" if raw_event_id else "normalizer_rule",
        "is_environment_event": actor == "environment",
        "is_agent_observed_action": actor == "agent",
    }


def normalize_tool_token(value: Any) -> str:
    text = str(value or "").lower()
    text = re.sub(r"[^a-z0-9]+", "", text)
    if text.endswith("ies"):
        return text[:-3] + "y"
    if text.endswith("s") and len(text) > 3:
        return text[:-1]
    return text


def cli_function_candidates(command_text: str) -> list[dict[str, str]]:
    try:
        tokens = shlex.split(command_text)
    except Exception:
        tokens = command_text.split()
    candidates: list[dict[str, str]] = []
    for i, token in enumerate(tokens[:-1]):
        app = CLI_APP_TO_EVENT_APP.get(token)
        if not app:
            continue
        subcommand = tokens[i + 1]
        if subcommand.startswith("-"):
            continue
        candidates.append(
            {
                "app": app,
                "cli_app": token,
                "subcommand": subcommand,
                "subcommand_norm": normalize_tool_token(subcommand),
            }
        )
    return candidates


def command_matches_step(candidate: dict[str, str], step: dict[str, Any]) -> bool:
    if candidate.get("app") != step.get("app"):
        return False
    fn_norm = normalize_tool_token(step.get("function"))
    sub_norm = str(candidate.get("subcommand_norm") or "")
    if not fn_norm or not sub_norm:
        return False
    return fn_norm == sub_norm or fn_norm in sub_norm or sub_norm in fn_norm


def align_trace_tool_calls_to_steps(trace_artifacts: dict[str, Any], turns: list[dict[str, Any]]) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []
    for turn in turns:
        if isinstance(turn, dict):
            steps.extend(step for step in (turn.get("steps") or []) if isinstance(step, dict))

    pending_step_indices = [
        idx for idx, step in enumerate(steps) if step.get("is_agent_observed_action", True)
    ]
    matched_events_by_action_seq: defaultdict[int, list[int]] = defaultdict(list)
    matched_count = 0
    unmatched_calls: list[dict[str, Any]] = []

    for action in trace_artifacts.get("agent_actions") or []:
        action_seq = int(action.get("seq") or 0)
        for call in action.get("tool_calls") or []:
            call_id = str(call.get("tool_call_id") or "")
            command_text = str(call.get("command_text_deidentified") or "")
            candidates = cli_function_candidates(command_text)
            call_matched = False
            for candidate in candidates:
                chosen_idx = None
                for step_idx in pending_step_indices:
                    if command_matches_step(candidate, steps[step_idx]):
                        chosen_idx = step_idx
                        break
                if chosen_idx is None:
                    continue
                step = steps[chosen_idx]
                ids = step.setdefault("trace_tool_call_ids", [])
                if call_id and call_id not in ids:
                    ids.append(call_id)
                seqs = step.setdefault("trace_action_seqs", [])
                if action_seq and action_seq not in seqs:
                    seqs.append(action_seq)
                matched_events_by_action_seq[action_seq].append(int(step.get("source_event_index") or 0))
                pending_step_indices.remove(chosen_idx)
                matched_count += 1
                call_matched = True
            if candidates and not call_matched:
                unmatched_calls.append(
                    {
                        "action_seq": action_seq,
                        "tool_call_id": call_id,
                        "command_text_sha256": call.get("command_text_sha256"),
                        "candidate_count": len(candidates),
                    }
                )

    for action in trace_artifacts.get("agent_actions") or []:
        seq = int(action.get("seq") or 0)
        if seq in matched_events_by_action_seq:
            action["emitted_event_indices"] = sorted({x for x in matched_events_by_action_seq[seq] if x})

    return {
        "matched_event_count": matched_count,
        "unmatched_trace_cli_call_count": len(unmatched_calls),
        "unmatched_trace_cli_calls": unmatched_calls[:25],
    }


def summarize_observation(value: Any) -> tuple[str, list[str]]:
    if value is None:
        return "", []
    fields: set[str] = set()

    def visit(obj: Any, depth: int = 0) -> None:
        if depth > 2:
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                fields.add(str(k))
                visit(v, depth + 1)
        elif isinstance(obj, list):
            for item in obj[:3]:
                visit(item, depth + 1)

    visit(value)
    if isinstance(value, dict):
        parts = []
        for k, v in value.items():
            if isinstance(v, list):
                parts.append(f"{k}[{len(v)}]")
            elif isinstance(v, dict):
                parts.append(f"{k}{{{len(v)}}}")
            else:
                parts.append(str(k))
        return "returns " + ", ".join(parts[:8]), sorted(fields)[:24]
    if isinstance(value, list):
        return f"returns list[{len(value)}]", sorted(fields)[:24]
    text = deidentify_text(str(value))
    return text[:240], sorted(fields)[:24]


def value_kind(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, dict):
        return "dict"
    if isinstance(value, list):
        return "list"
    if isinstance(value, str):
        return "string"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    return type(value).__name__


def compact_record(record: Any, redactor: Pseudonymizer, max_text: int = 500) -> Any:
    if isinstance(record, dict):
        compact: dict[str, Any] = {}
        for key, value in record.items():
            key_s = str(key)
            if isinstance(value, (dict, list)):
                serialized = json_dumps_stable(value)
                if len(serialized) > max_text:
                    compact[key_s] = {
                        "kind": value_kind(value),
                        "sha256": sha256_obj(value),
                        "serialized_char_count": len(serialized),
                        "deidentified_excerpt": redactor.deidentify_text(serialized[:max_text]),
                    }
                else:
                    compact[key_s] = compact_record(value, redactor, max_text=max_text)
            elif isinstance(value, str) and len(value) > max_text:
                compact[key_s] = {
                    "text_excerpt_deidentified": redactor.deidentify_text(value[:max_text]),
                    "char_count": len(value),
                    "sha256": sha256_text(value),
                }
            else:
                compact[key_s] = redactor.deidentify_value(value, key_s)
        return compact
    if isinstance(record, list):
        return [compact_record(item, redactor, max_text=max_text) for item in record[:10]]
    if isinstance(record, str) and len(record) > max_text:
        return {
            "text_excerpt_deidentified": redactor.deidentify_text(record[:max_text]),
            "char_count": len(record),
            "sha256": sha256_text(record),
        }
    return redactor.deidentify_value(record)


def is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def collect_schema_collections_scalars(
    value: Any,
    redactor: Pseudonymizer,
    path: str = "",
    depth: int = 0,
    max_depth: int = 5,
    max_records_per_collection: int = 10,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    schema: list[dict[str, Any]] = []
    collections: list[dict[str, Any]] = []
    scalars: list[dict[str, Any]] = []
    if depth > max_depth:
        return schema, collections, scalars

    if isinstance(value, dict):
        keys = sorted(str(k) for k in value.keys())
        schema.append({"path": path or "$", "kind": "dict", "fields": keys})
        for key, item in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            child_schema, child_collections, child_scalars = collect_schema_collections_scalars(
                item,
                redactor,
                child_path,
                depth + 1,
                max_depth,
                max_records_per_collection,
            )
            schema.extend(child_schema)
            collections.extend(child_collections)
            scalars.extend(child_scalars)
        return schema, collections, scalars

    if isinstance(value, list):
        fields: set[str] = set()
        for item in value[:max_records_per_collection]:
            if isinstance(item, dict):
                fields.update(str(k) for k in item.keys())
        collections.append(
            {
                "path": path or "$",
                "returned_count": len(value),
                "fields": sorted(fields),
                "records_compact_deidentified": [
                    compact_record(item, redactor) for item in value[:max_records_per_collection]
                ],
                "records_total_in_event": len(value),
                "records_stored": min(len(value), max_records_per_collection),
                "records_truncated": len(value) > max_records_per_collection,
            }
        )
        schema.append({"path": f"{path}[]" if path else "$[]", "kind": "list", "fields": sorted(fields)})
        for item in value[: min(len(value), 3)]:
            if isinstance(item, dict):
                for key, child in item.items():
                    if isinstance(child, (dict, list)):
                        child_schema, child_collections, child_scalars = collect_schema_collections_scalars(
                            child,
                            redactor,
                            f"{path}[].{key}" if path else f"$[].{key}",
                            depth + 1,
                            max_depth,
                            max_records_per_collection,
                        )
                        schema.extend(child_schema)
                        collections.extend(child_collections)
                        scalars.extend(child_scalars)
        return schema, collections, scalars

    if is_scalar(value):
        scalar_value = redactor.deidentify_value(value, path.split(".")[-1] if path else "")
        scalars.append({"path": path or "$", "value": scalar_value, "kind": value_kind(value)})
    return schema, collections, scalars


def path_template(path: str) -> str:
    if not path:
        return "$"
    out = str(path)
    out = re.sub(r"\b[a-f0-9]{16,64}\b", "<RECORD_ID>", out, flags=re.IGNORECASE)
    out = re.sub(r"\b[A-Za-z0-9_-]{20,}\b", "<DYNAMIC_KEY>", out)
    out = re.sub(
        r"(^|\.)([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){1,3})(?=\.|$)",
        lambda m: f"{m.group(1)}<DYNAMIC_KEY>",
        out,
    )
    out = re.sub(r"(^|\.)([^.\[\]]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})(?=\.|$)", r"\1<DYNAMIC_KEY>", out)
    return out


def result_schema_signature(result_summary: dict[str, Any]) -> dict[str, Any]:
    collections = []
    for item in result_summary.get("collections") or []:
        if not isinstance(item, dict):
            continue
        collections.append(
            {
                "path_template": path_template(str(item.get("path") or "$")),
                "fields": sorted(str(field) for field in item.get("fields") or []),
            }
        )
    scalars = []
    for item in result_summary.get("scalars") or []:
        if not isinstance(item, dict):
            continue
        scalars.append(
            {
                "path_template": path_template(str(item.get("path") or "$")),
                "kind": item.get("kind") or "unknown",
            }
        )
    top_templates = sorted({path_template(str(key)) for key in result_summary.get("top_level_keys") or []})
    signature = {
        "kind": result_summary.get("kind") or "unknown",
        "top_level_keys_template": top_templates,
        "collections": collections[:80],
        "scalars": scalars[:120],
    }
    signature["hash"] = sha256_obj(signature)
    return signature


def summarize_observed_result(
    value: Any,
    redactor: Pseudonymizer,
    max_text_excerpt: int = 2000,
    max_records_per_collection: int = 10,
) -> dict[str, Any]:
    serialized = json_dumps_stable(value)
    kind = value_kind(value)
    if value is None:
        status = "empty"
    elif isinstance(value, (list, dict)) and len(value) == 0:
        status = "empty"
    else:
        status = "ok"
    top_level_keys = sorted(str(k) for k in value.keys()) if isinstance(value, dict) else []
    schema, collections, scalars = collect_schema_collections_scalars(
        value,
        redactor,
        max_records_per_collection=max_records_per_collection,
    )
    text_excerpt = None
    if isinstance(value, str):
        text_excerpt = redactor.deidentify_text(value[:max_text_excerpt])
    elif kind not in {"dict", "list", "null"}:
        text_excerpt = redactor.deidentify_text(str(value)[:max_text_excerpt])

    if isinstance(value, dict):
        summary = f"Observed dict with {len(top_level_keys)} top-level keys"
        if collections:
            summary += "; collections: " + ", ".join(
                f"{item.get('path')}[{item.get('returned_count')}]" for item in collections[:6]
            )
    elif isinstance(value, list):
        summary = f"Observed list with {len(value)} items"
    elif value is None:
        summary = "Observed null result"
    else:
        summary = f"Observed {kind} result"

    result_summary = {
        "status": status,
        "kind": kind,
        "top_level_keys": top_level_keys,
        "schema": schema[:80],
        "collections": collections[:20],
        "scalars": scalars[:80],
        "text_excerpt_deidentified": text_excerpt,
        "serialized_char_count": len(serialized),
        "sha256": sha256_text(serialized),
        "truncated": any(c.get("records_truncated") for c in collections) or len(serialized) > max_text_excerpt,
        "redaction": redactor.redaction_metadata(),
        "summary": summary,
    }
    result_summary["schema_signature"] = result_schema_signature(result_summary)
    return result_summary


NORMALIZED_TRAJECTORY_SCHEMA_VERSION = "normalized_trajectory_observed_v2"


def classify_outcome(result: dict[str, Any], trace: list[dict[str, Any]], events: list[dict[str, Any]]) -> tuple[str, str | None]:
    success = result.get("success")
    daemon_status = ((result.get("daemon_status") or {}) if isinstance(result.get("daemon_status"), dict) else {}).get("status")
    response = str(result.get("agent_response") or "").lower()
    failure_text = " ".join(
        [
            json.dumps(result.get("failure_reasons") or [], ensure_ascii=False),
            str(((result.get("daemon_status") or {}).get("judgment") or {}).get("failure_reason") if isinstance(result.get("daemon_status"), dict) else ""),
            response,
        ]
    ).lower()
    provider_errors: list[str] = []
    for row in trace:
        try:
            status = int(row.get("http_status") or 0)
        except Exception:
            status = 0
        if status >= 400:
            provider_errors.append(str(status))
        raw_response = str(row.get("raw_response") or "").lower()
        if "network connection error" in raw_response or "llm request failed" in raw_response:
            provider_errors.append("provider_failure")
    if provider_errors or "network connection error" in response or "llm request failed" in response:
        return "infra_error", "provider_error"
    if success is True:
        return "pass", None
    if daemon_status == "error" or success is None:
        trace_tail = json.dumps(trace[-3:], ensure_ascii=False).lower() if trace else ""
        if "no-turn" in trace_tail or "turn boundary" in trace_tail:
            return "stuck", "no_turn_boundary"
        return "stuck", "unknown"
    if daemon_status == "timeout":
        return "timeout", "unknown"
    if any(token in failure_text for token in ("datetime_checker", "date_checker", "time_checker", "wrong date", "wrong time")):
        return "fail", "wrong_date_or_time"
    if "message" in response and "tool count mismatch" in response:
        return "fail", "wrong_final_tool"
    if any(word in response for word in ("may", "june", "2026")) and any(
        "this month" in json.dumps(e.get("args", {}), ensure_ascii=False).lower() for e in events[:2]
    ):
        return "fail", "wrong_date_or_time"
    return "fail", "unknown"


def evaluation_derived(result: dict[str, Any], trace: list[dict[str, Any]], events: list[dict[str, Any]]) -> dict[str, Any]:
    outcome, failure_mode = classify_outcome(result, trace, events)
    return {
        "outcome": outcome,
        "failure_mode": failure_mode,
        "source": "normalizer_heuristic",
        "heuristic_name": "classify_outcome_v2",
    }


def parsed_failure_signals(result: dict[str, Any]) -> dict[str, Any]:
    parts = [
        json.dumps(result.get("failure_reasons") or [], ensure_ascii=False),
        str(result.get("agent_response") or ""),
    ]
    daemon_status = result.get("daemon_status") if isinstance(result.get("daemon_status"), dict) else {}
    daemon_judgment = daemon_status.get("judgment") if isinstance(daemon_status.get("judgment"), dict) else {}
    parts.append(str(daemon_judgment.get("failure_reason") or ""))
    text = "\n".join(parts)
    low = text.lower()
    signals = {
        "tool_count_mismatch": "tool count mismatch" in low,
        "missing_or_underused_tools": bool(re.search(r"\bmissing\b|\bunder[- ]?used\b|expected more", low)),
        "extra_or_overused_tools": bool(re.search(r"\bextra\b|\bover[- ]?used\b|too many", low)),
        "datetime_mismatch": any(token in low for token in ("datetime_checker", "date_checker", "time_checker", "wrong date", "wrong time")),
        "argument_mismatch": any(token in low for token in ("argument", "args", "parameter", "wrong id", "wrong recipient")),
        "wrong_final_answer": any(token in low for token in ("wrong final", "incorrect answer", "expected answer", "final answer")),
    }
    return signals


def evaluation_block(result: dict[str, Any], trace: list[dict[str, Any]], events: list[dict[str, Any]], redactor: Pseudonymizer | None = None) -> dict[str, Any]:
    redactor = redactor or Pseudonymizer()
    failure_reasons = result.get("failure_reasons") if isinstance(result.get("failure_reasons"), list) else []
    daemon_status = result.get("daemon_status") if isinstance(result.get("daemon_status"), dict) else {}
    daemon_judgment = daemon_status.get("judgment") if isinstance(daemon_status.get("judgment"), dict) else {}
    failure_reason_raw = daemon_judgment.get("failure_reason")
    block = {
        "success": result.get("success"),
        "reward": result.get("reward"),
        "agent_response_raw": result.get("agent_response"),
        "agent_response_deidentified": redactor.deidentify_text(str(result.get("agent_response") or "")),
        "raw_failure_reasons": failure_reasons,
        "failure_reasons_deidentified": [redactor.deidentify_text(str(reason)) for reason in failure_reasons],
        "daemon_judgment": {
            "success": daemon_judgment.get("success"),
            "failure_reason_raw": failure_reason_raw,
            "failure_reason_deidentified": redactor.deidentify_text(str(failure_reason_raw or "")) if failure_reason_raw is not None else None,
        },
        "daemon_status": result.get("daemon_status"),
        "num_agent_events": result.get("num_agent_events"),
        "num_oracle_events": result.get("num_oracle_events"),
        "raw_result_keys": sorted(str(key) for key in result.keys()),
        "derived": evaluation_derived(result, trace, events),
        "parsed_failure_signals": parsed_failure_signals(result),
    }
    if "failure_mode" in result:
        block["raw_failure_mode"] = result.get("failure_mode")
    if "failure_reason" in result:
        block["raw_failure_reason"] = result.get("failure_reason")
    return block


def trajectory_derived(tr: dict[str, Any]) -> dict[str, Any]:
    evaluation = tr.get("evaluation") if isinstance(tr.get("evaluation"), dict) else {}
    derived = evaluation.get("derived") if isinstance(evaluation.get("derived"), dict) else {}
    return derived


def trajectory_legacy_inferred(tr: dict[str, Any]) -> dict[str, Any]:
    legacy = tr.get("legacy_inferred") if isinstance(tr.get("legacy_inferred"), dict) else {}
    return legacy


def trajectory_task_signature(tr: dict[str, Any]) -> dict[str, Any]:
    if isinstance(tr.get("task_signature"), dict):
        return tr.get("task_signature") or {}
    legacy = trajectory_legacy_inferred(tr)
    return legacy.get("task_signature") if isinstance(legacy.get("task_signature"), dict) else {}


def trajectory_operations(tr: dict[str, Any]) -> list[str]:
    sig = trajectory_task_signature(tr)
    ops = sig.get("operations") if isinstance(sig, dict) else None
    if ops:
        return sorted(str(op) for op in ops)
    if tr.get("operation_signature"):
        return sorted(str(op) for op in tr.get("operation_signature") or [])
    legacy = trajectory_legacy_inferred(tr)
    return sorted(str(op) for op in legacy.get("operation_signature") or [])


def trajectory_steps(tr: dict[str, Any]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for turn in tr.get("turns") or []:
        if isinstance(turn, dict):
            steps.extend([step for step in (turn.get("steps") or []) if isinstance(step, dict)])
    return steps


def trajectory_outcome(tr: dict[str, Any]) -> str:
    return str(trajectory_derived(tr).get("outcome") or tr.get("outcome") or "unknown")


def trajectory_failure_mode(tr: dict[str, Any]) -> str | None:
    value = trajectory_derived(tr).get("failure_mode")
    if value in (None, ""):
        value = tr.get("failure_mode")
    if value in (None, "", "none"):
        return None
    return str(value)


def trajectory_success(tr: dict[str, Any]) -> Any:
    evaluation = tr.get("evaluation") if isinstance(tr.get("evaluation"), dict) else {}
    if "success" in evaluation:
        return evaluation.get("success")
    result_summary = tr.get("result_summary") if isinstance(tr.get("result_summary"), dict) else {}
    return result_summary.get("success")


def trajectory_agent_response_deidentified(tr: dict[str, Any]) -> str:
    evaluation = tr.get("evaluation") if isinstance(tr.get("evaluation"), dict) else {}
    if evaluation.get("agent_response_deidentified") is not None:
        return str(evaluation.get("agent_response_deidentified") or "")
    result_summary = tr.get("result_summary") if isinstance(tr.get("result_summary"), dict) else {}
    return str(result_summary.get("agent_response_deidentified") or result_summary.get("agent_response") or "")


def trajectory_num_agent_events(tr: dict[str, Any]) -> Any:
    evaluation = tr.get("evaluation") if isinstance(tr.get("evaluation"), dict) else {}
    if "num_agent_events" in evaluation:
        return evaluation.get("num_agent_events")
    result_summary = tr.get("result_summary") if isinstance(tr.get("result_summary"), dict) else {}
    return result_summary.get("num_agent_events")


def trace_audit(trace: list[dict[str, Any]]) -> dict[str, Any]:
    provider_errors: list[str] = []
    memory_ids: set[str] = set()
    memory_block_present = False
    latency_ms: list[int] = []
    http_status_counts: Counter[str] = Counter()
    for row in trace:
        status_raw = row.get("http_status")
        if status_raw is not None:
            http_status_counts[str(status_raw)] += 1
        try:
            if status_raw and int(status_raw or 0) >= 400:
                provider_errors.append(f"{row.get('http_status')} {row.get('url', '')}")
        except Exception:
            pass
        try:
            latency = int(row.get("latency_ms") or 0)
            if latency > 0:
                latency_ms.append(latency)
        except Exception:
            pass
        request = row.get("request") if isinstance(row.get("request"), dict) else {}
        text = json.dumps(request, ensure_ascii=False)
        if "Task-Specific Reference Memory" in text or "RTM_MEMORY" in text:
            memory_block_present = True
        memory_ids.update(re.findall(r"id=([A-Za-z0-9_.:-]+)", text))
    return {
        "memory_block_present": memory_block_present,
        "memory_ids_seen": sorted(memory_ids),
        "provider_errors": provider_errors,
        "llm_call_count": len(trace),
        "total_latency_ms": sum(latency_ms),
        "max_latency_ms": max(latency_ms) if latency_ms else None,
        "http_status_counts": dict(sorted(http_status_counts.items())),
    }


def parse_json_maybe(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except Exception:
        return value


def canonical_tool_call_id(value: Any) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", str(value or "")).lower()


def extract_request_messages(request: Any) -> list[dict[str, Any]]:
    if not isinstance(request, dict):
        return []
    messages = request.get("messages")
    if isinstance(messages, list):
        return [m for m in messages if isinstance(m, dict)]
    input_value = request.get("input")
    if isinstance(input_value, list):
        return [m for m in input_value if isinstance(m, dict)]
    return []


def extract_tool_outputs_from_request(
    request: Any,
    redactor: Pseudonymizer,
    seen_ids: set[str],
    observed_in_trace_seq: int,
    call_id_to_seq: dict[str, int],
) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    for message in extract_request_messages(request):
        role = message.get("role")
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "tool_result":
                    continue
                tool_call_id = str(block.get("tool_use_id") or block.get("tool_call_id") or stable_id("toolout", block))
                canonical_id = canonical_tool_call_id(tool_call_id)
                if canonical_id in seen_ids:
                    continue
                seen_ids.add(canonical_id)
                block_content = block.get("content") or ""
                content_text = (
                    json.dumps(block_content, ensure_ascii=False, default=str)
                    if isinstance(block_content, (dict, list))
                    else str(block_content)
                )
                truncated = len(content_text) > 20000
                parsed_content = parse_json_maybe(content_text)
                if isinstance(parsed_content, (dict, list)):
                    deidentified_obj = redactor.deidentify_value(parsed_content)
                    deidentified_text = json.dumps(deidentified_obj, ensure_ascii=False, default=str)[:20000]
                else:
                    deidentified_text = redactor.deidentify_text(content_text[:20000])
                outputs.append(
                    {
                        "tool_call_id": tool_call_id,
                        "observed_in_trace_seq": observed_in_trace_seq,
                        "produced_by_agent_action_seq": call_id_to_seq.get(canonical_id),
                        "content_deidentified": deidentified_text,
                        "content_sha256": sha256_text(content_text),
                        "char_count": len(content_text),
                        "line_count": content_text.count("\n") + (1 if content_text else 0),
                        "truncated": truncated,
                    }
                )
            continue
        if role not in {"tool", "function"} and message.get("type") not in {"function_call_output", "tool_output"}:
            continue
        tool_call_id = str(message.get("tool_call_id") or message.get("call_id") or message.get("id") or stable_id("toolout", message))
        canonical_id = canonical_tool_call_id(tool_call_id)
        if canonical_id in seen_ids:
            continue
        seen_ids.add(canonical_id)
        content = message.get("content") or message.get("output") or ""
        if isinstance(content, list):
            content_text = json.dumps(content, ensure_ascii=False, default=str)
        else:
            content_text = str(content)
        truncated = len(content_text) > 20000
        parsed_content = parse_json_maybe(content_text)
        if isinstance(parsed_content, (dict, list)):
            deidentified_obj = redactor.deidentify_value(parsed_content)
            deidentified_text = json.dumps(deidentified_obj, ensure_ascii=False, default=str)[:20000]
        else:
            deidentified_text = redactor.deidentify_text(content_text[:20000])
        outputs.append(
            {
                "tool_call_id": tool_call_id,
                "observed_in_trace_seq": observed_in_trace_seq,
                "produced_by_agent_action_seq": call_id_to_seq.get(canonical_id),
                "content_deidentified": deidentified_text,
                "content_sha256": sha256_text(content_text),
                "char_count": len(content_text),
                "line_count": content_text.count("\n") + (1 if content_text else 0),
                "truncated": truncated,
            }
        )
    return outputs


def parse_anthropic_sse_response(raw: str) -> tuple[dict[str, Any], dict[str, Any]]:
    blocks: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except Exception:
            continue
        typ = obj.get("type")
        if typ == "message_start":
            message = obj.get("message") if isinstance(obj.get("message"), dict) else {}
            if isinstance(message.get("usage"), dict):
                usage.update(message.get("usage") or {})
            continue
        if typ == "message_delta":
            if isinstance(obj.get("usage"), dict):
                usage.update(obj.get("usage") or {})
            continue
        if typ == "content_block_start":
            idx = int(obj.get("index") or 0)
            block = obj.get("content_block") if isinstance(obj.get("content_block"), dict) else {}
            blocks[idx] = {
                "type": block.get("type"),
                "id": block.get("id"),
                "name": block.get("name"),
                "input": block.get("input") if isinstance(block.get("input"), dict) else {},
                "input_json": "",
                "text": str(block.get("text") or ""),
            }
            continue
        if typ == "content_block_delta":
            idx = int(obj.get("index") or 0)
            delta = obj.get("delta") if isinstance(obj.get("delta"), dict) else {}
            block = blocks.setdefault(idx, {"type": None, "input_json": "", "text": ""})
            delta_type = delta.get("type")
            if delta_type == "input_json_delta":
                block["input_json"] = str(block.get("input_json") or "") + str(delta.get("partial_json") or "")
            elif delta_type == "text_delta":
                block["text"] = str(block.get("text") or "") + str(delta.get("text") or "")
            continue

    tool_calls: list[dict[str, Any]] = []
    text_parts: list[str] = []
    for idx in sorted(blocks):
        block = blocks[idx]
        if block.get("type") == "tool_use":
            input_json = str(block.get("input_json") or "")
            parsed_input = parse_json_maybe(input_json) if input_json else block.get("input") or {}
            tool_calls.append(
                {
                    "id": block.get("id") or stable_id("tool", idx, block),
                    "name": block.get("name") or "unknown",
                    "arguments": parsed_input,
                }
            )
        elif block.get("type") == "text" and block.get("text"):
            text_parts.append(str(block.get("text") or ""))
    return {"content": "\n".join(text_parts), "tool_calls": tool_calls}, usage


def extract_message_from_raw_response(raw: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    if isinstance(raw, str) and "event:" in raw and "data:" in raw:
        return parse_anthropic_sse_response(raw)
    response = parse_json_maybe(raw)
    if not isinstance(response, dict):
        return {}, {}
    usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
    choices = response.get("choices")
    if isinstance(choices, list) and choices:
        choice = choices[0] if isinstance(choices[0], dict) else {}
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        return message, usage
    output = response.get("output")
    if isinstance(output, list):
        for item in output:
            if isinstance(item, dict) and item.get("type") in {"message", "assistant_message"}:
                content = item.get("content")
                text_parts: list[str] = []
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict):
                            text_parts.append(str(part.get("text") or part.get("content") or ""))
                        else:
                            text_parts.append(str(part))
                elif content is not None:
                    text_parts.append(str(content))
                return {"content": "\n".join(t for t in text_parts if t)}, usage
            if isinstance(item, dict) and item.get("type") in {"function_call", "tool_call"}:
                return {"tool_calls": [item]}, usage
    return {}, usage


def normalize_trace_tool_call(call: dict[str, Any], redactor: Pseudonymizer) -> dict[str, Any]:
    call_id = str(call.get("id") or call.get("call_id") or stable_id("call", call))
    fn_obj = call.get("function") if isinstance(call.get("function"), dict) else {}
    name = call.get("name") or fn_obj.get("name") or call.get("tool_name") or call.get("type") or "unknown"
    raw_args = fn_obj.get("arguments") if fn_obj else call.get("arguments") or call.get("args") or {}
    parsed_args = parse_json_maybe(raw_args)
    command_text = ""
    if isinstance(parsed_args, dict):
        command_text = str(parsed_args.get("cmd") or parsed_args.get("command") or "")
    elif isinstance(parsed_args, str):
        command_text = parsed_args
    args_raw = parsed_args if isinstance(parsed_args, (dict, list)) else {"raw": parsed_args}
    return {
        "tool_call_id": call_id,
        "tool_name": str(name),
        "arguments": {
            "raw": args_raw,
            "deidentified": redactor.deidentify_value(args_raw),
            "canonical": canonical_args_for(args_raw),
            "grouping_canonical": grouping_canonical_args_for(args_raw),
        },
        "command_text_deidentified": redactor.deidentify_text(command_text[:20000]) if command_text else "",
        "command_text_sha256": sha256_text(command_text) if command_text else None,
        "command_text_char_count": len(command_text),
        "command_text_truncated": len(command_text) > 20000,
    }


def extract_agent_trace_artifacts(trace: list[dict[str, Any]], redactor: Pseudonymizer) -> dict[str, Any]:
    actions: list[dict[str, Any]] = []
    trace_tool_outputs: list[dict[str, Any]] = []
    seen_tool_output_ids: set[str] = set()
    call_id_to_seq: dict[str, int] = {}
    for seq, row in enumerate(trace, 1):
        trace_seq = int(row.get("seq") or seq)
        request = row.get("request") if isinstance(row.get("request"), dict) else {}
        visible_tool_outputs = extract_tool_outputs_from_request(request, redactor, seen_tool_output_ids, trace_seq, call_id_to_seq)
        trace_tool_outputs.extend(visible_tool_outputs)
        message, usage = extract_message_from_raw_response(row.get("raw_response"))
        tool_calls_raw = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []
        if not tool_calls_raw and isinstance(message.get("function_call"), dict):
            tool_calls_raw = [message["function_call"]]
        tool_calls = [normalize_trace_tool_call(call, redactor) for call in tool_calls_raw if isinstance(call, dict)]
        content = message.get("content") if message else ""
        if isinstance(content, list):
            content_text = json.dumps(content, ensure_ascii=False, default=str)
        else:
            content_text = str(content or "")
        if not tool_calls and not content_text and not visible_tool_outputs and not usage:
            continue
        if tool_calls:
            action_kind = "assistant_tool_call"
        elif content_text:
            action_kind = "assistant_final_message"
        else:
            action_kind = "request_visible_tool_outputs"
        actions.append(
            {
                "seq": row.get("seq") or seq,
                "kind": action_kind,
                "assistant_content_deidentified": redactor.deidentify_text(content_text[:20000]) if content_text else "",
                "assistant_content_sha256": sha256_text(content_text) if content_text else None,
                "assistant_content_char_count": len(content_text),
                "tool_calls": tool_calls,
                "tool_outputs_visible_in_request_context": visible_tool_outputs,
                "usage": usage,
                "latency_ms": row.get("latency_ms"),
                "http_status": row.get("http_status"),
                "provider_url": row.get("url"),
                "emitted_event_indices": [],
            }
        )
        for call in tool_calls:
            if call.get("tool_call_id"):
                call_id_to_seq[canonical_tool_call_id(call["tool_call_id"])] = trace_seq
    return {"agent_actions": actions, "trace_tool_outputs": trace_tool_outputs}


def extract_agent_actions_from_trace(trace: list[dict[str, Any]], redactor: Pseudonymizer) -> list[dict[str, Any]]:
    return extract_agent_trace_artifacts(trace, redactor)["agent_actions"]


def source_file_metadata(path: Path, is_jsonl: bool = False) -> dict[str, Any]:
    meta: dict[str, Any] = {"present": path.exists(), "path": str(path)}
    if not path.exists():
        return meta
    data = path.read_bytes()
    meta["sha256"] = sha256(data).hexdigest()
    meta["byte_count"] = len(data)
    if is_jsonl:
        meta["row_count"] = sum(1 for line in data.splitlines() if line.strip())
    return meta


def result_summary_block(result: dict[str, Any], redactor: Pseudonymizer) -> dict[str, Any]:
    response_raw = result.get("agent_response")
    return {
        "success": result.get("success"),
        "reward": result.get("reward"),
        "agent_response_raw": response_raw,
        "agent_response_deidentified": redactor.deidentify_text(str(response_raw or "")),
        "daemon_status": result.get("daemon_status"),
        "num_agent_events": result.get("num_agent_events"),
        "num_oracle_events": result.get("num_oracle_events"),
        "status": result.get("status"),
        "judgment": result.get("judgment"),
        "failure_reason": result.get("failure_reason"),
        "raw_failure_mode": result.get("failure_mode") if "failure_mode" in result else None,
        "raw_result_keys": sorted(str(key) for key in result.keys()),
    }


def time_context_block(events: list[dict[str, Any]], trace: list[dict[str, Any]]) -> dict[str, Any]:
    first_event = events[0] if events else {}
    first_user = next(
        (
            event
            for event in events
            if (event.get("app") or event.get("tool") or event.get("name")) == "AgentUserInterface"
            and (event.get("fn") or event.get("function") or event.get("action")) == "send_message_to_agent"
        ),
        {},
    )
    trace_user_header_timestamp_raw = None
    for row in trace:
        request = row.get("request") if isinstance(row.get("request"), dict) else {}
        text = json.dumps(request, ensure_ascii=False)
        match = re.search(r"(?:timestamp|date|time)[^\\n]{0,80}(20\\d{2}[-/][0-9]{1,2}[-/][0-9]{1,2}[^\\n\\\"]{0,40})", text, re.IGNORECASE)
        if match:
            trace_user_header_timestamp_raw = match.group(1)
            break
    return {
        "first_event_sim_time": first_event.get("sim_t"),
        "first_user_turn_sim_time": first_user.get("sim_t"),
        "first_event_wall_time": first_event.get("t") or first_event.get("timestamp") or first_event.get("time"),
        "trace_user_header_timestamp_raw": trace_user_header_timestamp_raw,
        "source": {
            "first_event_sim_time": "events.jsonl[0].sim_t" if events else None,
            "first_user_turn_sim_time": "events.jsonl AgentUserInterface.send_message_to_agent sim_t" if first_user else None,
            "first_event_wall_time": "events.jsonl[0].t/timestamp/time" if events else None,
            "trace_user_header_timestamp_raw": "trace.jsonl request text best-effort regex" if trace_user_header_timestamp_raw else None,
        },
    }


def project_result_for_llm(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": result.get("status"),
        "kind": result.get("kind"),
        "top_level_keys": result.get("top_level_keys"),
        "schema": result.get("schema"),
        "collections": result.get("collections"),
        "scalars": result.get("scalars"),
        "text_excerpt_deidentified": result.get("text_excerpt_deidentified"),
        "summary": result.get("summary"),
        "truncated": result.get("truncated"),
        "sha256": result.get("sha256"),
    }


def build_llm_learning_view(normalized: dict[str, Any]) -> dict[str, Any]:
    turns: list[dict[str, Any]] = []
    for turn in normalized.get("turns") or []:
        user_event = turn.get("user_event") if isinstance(turn, dict) else {}
        steps: list[dict[str, Any]] = []
        for step in turn.get("steps") or []:
            args = step.get("args") if isinstance(step.get("args"), dict) else {}
            steps.append(
                {
                    "source_event_index": step.get("source_event_index"),
                    "app": step.get("app"),
                    "function": step.get("function"),
                    "tool": step.get("tool"),
                    "tool_family": step.get("tool_family"),
                    "args": {
                        "deidentified": args.get("deidentified"),
                        "canonical": args.get("canonical"),
                        "arg_keys": args.get("arg_keys"),
                    },
                    "is_write": step.get("is_write"),
                    "event_kind": step.get("event_kind"),
                    "sim_time": step.get("sim_time"),
                    "result": project_result_for_llm(step.get("result") or {}),
                }
            )
        turns.append(
            {
                "turn_id": turn.get("turn_id"),
                "user_event": {
                    "source_event_index": user_event.get("source_event_index") if isinstance(user_event, dict) else None,
                    "content_deidentified": user_event.get("content_deidentified") if isinstance(user_event, dict) else "",
                    "sim_time": user_event.get("sim_time") if isinstance(user_event, dict) else None,
                },
                "steps": steps,
            }
        )

    agent_actions: list[dict[str, Any]] = []
    for action in normalized.get("agent_actions") or []:
        calls = []
        for call in action.get("tool_calls") or []:
            arguments = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            calls.append(
                {
                    "tool_call_id": call.get("tool_call_id"),
                    "tool_name": call.get("tool_name"),
                    "arguments": {
                        "deidentified": arguments.get("deidentified"),
                        "canonical": arguments.get("canonical"),
                    },
                    "command_text_deidentified": call.get("command_text_deidentified"),
                    "command_text_sha256": call.get("command_text_sha256"),
                    "command_text_char_count": call.get("command_text_char_count"),
                    "command_text_truncated": call.get("command_text_truncated"),
                }
            )
        agent_actions.append(
            {
                "seq": action.get("seq"),
                "kind": action.get("kind"),
                "assistant_content_deidentified": action.get("assistant_content_deidentified"),
                "assistant_content_sha256": action.get("assistant_content_sha256"),
                "tool_calls": calls,
                "tool_outputs_visible_in_request_context": action.get("tool_outputs_visible_in_request_context") or [],
                "usage": action.get("usage"),
                "latency_ms": action.get("latency_ms"),
            }
        )

    evaluation = normalized.get("evaluation") if isinstance(normalized.get("evaluation"), dict) else {}
    return {
        "schema_version": normalized.get("schema_version"),
        "trajectory_id": normalized.get("trajectory_id"),
        "scenario_id": normalized.get("scenario_id"),
        "model": normalized.get("model"),
        "condition": normalized.get("condition"),
        "task_deidentified": (normalized.get("task") or {}).get("resolved_user_request_deidentified"),
        "task_for_llm": (normalized.get("task") or {}).get("task_for_learning_text")
        or (normalized.get("task") or {}).get("resolved_user_request_for_llm"),
        "sanitization_policy": (normalized.get("task") or {}).get("sanitization_policy")
        or "raw_or_lightly_sanitized_for_llm",
        "time_context": normalized.get("time_context"),
        "apps": normalized.get("apps"),
        "qualified_functions": normalized.get("qualified_functions"),
        "qualified_agent_functions": normalized.get("qualified_agent_functions"),
        "qualified_environment_functions": normalized.get("qualified_environment_functions"),
        "agent_tool_sequence": normalized.get("agent_tool_sequence"),
        "environment_event_sequence": normalized.get("environment_event_sequence"),
        "trace_event_alignment": normalized.get("trace_event_alignment"),
        "turns": turns,
        "agent_actions": agent_actions,
        "trace_tool_outputs": normalized.get("trace_tool_outputs") or [],
        "evaluation": {
            "success": evaluation.get("success"),
            "reward": evaluation.get("reward"),
            "agent_response_deidentified": evaluation.get("agent_response_deidentified"),
            "failure_reasons_deidentified": evaluation.get("failure_reasons_deidentified"),
            "daemon_judgment": {
                "success": (evaluation.get("daemon_judgment") or {}).get("success")
                if isinstance(evaluation.get("daemon_judgment"), dict)
                else None,
                "failure_reason_deidentified": (evaluation.get("daemon_judgment") or {}).get("failure_reason_deidentified")
                if isinstance(evaluation.get("daemon_judgment"), dict)
                else None,
            },
            "derived": evaluation.get("derived"),
        },
        "projection_policy": {
            "excludes_raw_args": True,
            "excludes_raw_command_text": True,
            "uses_deidentified_trace_outputs": True,
            "source": "deterministic_projection_from_normalized_trajectory_observed_v2",
        },
    }


def legacy_inferred_block(task_text: str, apps: Iterable[str]) -> dict[str, Any]:
    signature = infer_task_signature(task_text, apps)
    return {
        "operation_signature": sorted(signature.operations),
        "task_signature": signature.to_json(),
    }


def normalize_scenario_dir_hierarchical(
    path: Path,
    condition: str = "current_reference_no_memory",
    include_legacy_inferred: bool = False,
) -> dict[str, Any]:
    result = read_json(path / "result.json")
    events = read_jsonl(path / "events.jsonl")
    trace = read_jsonl(path / "trace.jsonl")
    scenario_id = result.get("scenario_id") or path.name
    model = infer_model_from_path(path)
    redactor = Pseudonymizer()

    turns: list[dict[str, Any]] = []
    current_turn: dict[str, Any] | None = None
    all_user_messages: list[dict[str, Any]] = []
    tool_sequence: list[str] = []
    agent_tool_sequence: list[str] = []
    environment_event_sequence: list[str] = []
    apps: set[str] = set()
    functions: set[str] = set()

    for i, event in enumerate(events, 1):
        app = event.get("app") or event.get("tool") or event.get("name")
        fn = event.get("fn") or event.get("function") or event.get("action")
        is_write = event.get("w") if isinstance(event.get("w"), bool) else event.get("is_write")
        ev_type = event_type_for(app, fn, is_write, event)
        ev_kind = event_kind_for(app, fn, is_write, event)
        source_fields = event_source_fields(app, fn, event, ev_type)
        args = event.get("args") or event.get("arguments") or event.get("input") or {}
        ret = raw_event_result(event)
        tool = f"{app}.{fn}" if app and fn else str(app or fn or "unknown")
        if app:
            apps.add(str(app))
        if fn:
            functions.add(str(fn))
        if ev_type not in {"USER_TURN", "NOTIFY"}:
            tool_sequence.append(tool)
            if source_fields.get("is_agent_observed_action"):
                agent_tool_sequence.append(tool)
            if source_fields.get("is_environment_event"):
                environment_event_sequence.append(tool)

        if ev_type == "USER_TURN":
            content = ""
            if isinstance(args, dict):
                content = str(args.get("content") or args.get("message") or args.get("text") or "")
            user_event = {
                "source_event_index": i,
                "event_kind": "USER_TURN",
                **source_fields,
                "turn_input_kind": "notification" if source_fields.get("is_environment_event") else "user_request",
                "app": app,
                "function": fn,
                "tool": tool,
                "content_raw": content,
                "content_deidentified": redactor.deidentify_text(content),
                "content_for_llm": task_for_learning_text(content),
                "sim_time": event.get("sim_t"),
                "wall_time": event.get("t") or event.get("timestamp") or event.get("time"),
                "source": "events.jsonl",
            }
            all_user_messages.append(dict(user_event))
            current_turn = {
                "turn_id": len(turns) + 1,
                "user_event": user_event,
                "steps": [],
            }
            turns.append(current_turn)
        else:
            if current_turn is None:
                current_turn = {
                    "turn_id": len(turns) + 1,
                    "user_event": {
                        "source_event_index": None,
                        "event_kind": "USER_TURN",
                        "content_raw": "",
                        "content_deidentified": "",
                        "sim_time": None,
                        "wall_time": None,
                        "source": "normalizer_implicit_empty_turn",
                    },
                    "steps": [],
                }
                turns.append(current_turn)

            args_deidentified = redactor.deidentify_value(args)
            args_canonical = canonical_args_for(args)
            result_obj = summarize_observed_result(ret, redactor)
            observation_summary = result_obj.get("summary") or ""
            return_fields = sorted(
                {
                    field
                    for schema_item in result_obj.get("schema") or []
                    for field in (schema_item.get("fields") or [])
                }
            )[:40]
            step = {
                "step_id": len(current_turn["steps"]) + 1,
                "turn_id": current_turn["turn_id"],
                "global_step_id": sum(len(t.get("steps") or []) for t in turns[:-1]) + len(current_turn["steps"]) + 1,
                "source_event_index": i,
                **source_fields,
                "app": app,
                "function": fn,
                "tool": tool,
                "tool_family": tool_family(app, tool),
                "args": {
                    "raw": args,
                    "deidentified": args_deidentified,
                    "for_llm": value_for_llm_learning(args),
                    "canonical": args_canonical,
                    "grouping_canonical": grouping_canonical_args_for(args),
                    "arg_keys": sorted(str(k) for k in args.keys()) if isinstance(args, dict) else [],
                },
                "is_write": bool(is_write),
                "event_kind": ev_kind,
                "sim_time": event.get("sim_t"),
                "wall_time": event.get("t") or event.get("timestamp") or event.get("time"),
                "result": result_obj,
                "trace_tool_call_ids": [],
                "source": "events.jsonl",
                # Compatibility fields for older memory builders. These are
                # structural observations, not procedural advice.
                "canonical_args": args_canonical,
                "observation_summary": observation_summary,
                "return_fields": return_fields,
            }
            current_turn["steps"].append(step)

    initial_user_message = (all_user_messages[0].get("content_raw") if all_user_messages else "") or ""
    resolved_user_request_raw = "\n\n".join(str(m.get("content_raw") or "") for m in all_user_messages if m.get("content_raw"))
    resolved_user_request_deidentified = "\n\n".join(
        str(m.get("content_deidentified") or "") for m in all_user_messages if m.get("content_raw")
    )
    trace_artifacts = extract_agent_trace_artifacts(trace, redactor)
    trace_event_alignment = align_trace_tool_calls_to_steps(trace_artifacts, turns)
    evaluation = evaluation_block(result, trace, events, redactor)
    qualified_functions = sorted({tool for tool in tool_sequence if "." in str(tool)})
    qualified_agent_functions = sorted({tool for tool in agent_tool_sequence if "." in str(tool)})
    qualified_environment_functions = sorted({tool for tool in environment_event_sequence if "." in str(tool)})
    normalized: dict[str, Any] = {
        "schema_version": NORMALIZED_TRAJECTORY_SCHEMA_VERSION,
        "trajectory_id": f"{condition}:{model}:{scenario_id}",
        "scenario_id": scenario_id,
        "model": model,
        "condition": condition,
        "task_text": initial_user_message,
        "task": {
            "initial_user_message": initial_user_message,
            "initial_user_message_deidentified": redactor.deidentify_text(initial_user_message),
            "initial_user_message_for_llm": task_for_learning_text(initial_user_message),
            "all_user_messages": all_user_messages,
            "resolved_user_request_raw": resolved_user_request_raw,
            "resolved_user_request_deidentified": resolved_user_request_deidentified,
            "resolved_user_request_for_llm": task_for_learning_text(resolved_user_request_raw),
            "task_for_learning_text": task_for_learning_text(resolved_user_request_raw or initial_user_message),
            "task_for_learning_deidentified": task_for_learning_deidentified(resolved_user_request_raw or initial_user_message),
            "sanitization_policy": "raw_or_lightly_sanitized_for_llm",
        },
        "turns": turns,
        "agent_actions": trace_artifacts["agent_actions"],
        "trace_tool_outputs": trace_artifacts["trace_tool_outputs"],
        "tool_sequence": tool_sequence,
        "agent_tool_sequence": agent_tool_sequence,
        "environment_event_sequence": environment_event_sequence,
        "apps": sorted(apps),
        "functions": sorted(functions),
        "qualified_functions": qualified_functions,
        "qualified_agent_functions": qualified_agent_functions,
        "qualified_environment_functions": qualified_environment_functions,
        "trace_event_alignment": trace_event_alignment,
        "time_context": time_context_block(events, trace),
        "evaluation": evaluation,
        "result_summary": result_summary_block(result, redactor),
        "trace_audit": trace_audit(trace),
        "source": {
            "source_dir": str(path),
            "normalizer_version": NORMALIZED_TRAJECTORY_SCHEMA_VERSION,
            "files": {
                "events.jsonl": source_file_metadata(path / "events.jsonl", is_jsonl=True),
                "trace.jsonl": source_file_metadata(path / "trace.jsonl", is_jsonl=True),
                "result.json": source_file_metadata(path / "result.json", is_jsonl=False),
            },
        },
        "normalization_policy": {
            "evidence_only_default": True,
            "legacy_inferred_included": include_legacy_inferred,
            "pseudonym_scope": "per_trajectory",
            "result_truncation": "collection records capped; raw source hashes retained",
            "derived_outcome_fields": "evaluation.derived outcome/failure_mode are normalizer heuristics; raw failure reasons remain primary evidence",
            "high_level_semantic_fields_omitted_by_default": True,
        },
    }
    if include_legacy_inferred:
        normalized["legacy_inferred"] = legacy_inferred_block(initial_user_message, apps)
    normalized["llm_learning_view"] = build_llm_learning_view(normalized)
    return normalized


def canonical_signature(tool: str, canonical_args: Any) -> str:
    keys = []
    if isinstance(canonical_args, dict):
        keys = sorted(canonical_args.keys())
    return f"{tool}({', '.join(f'{k}=...' for k in keys)})"


def purpose_for_step(step: dict[str, Any], task_text: str) -> str:
    family = step.get("tool_family") or "Unknown"
    ev_type = step_kind(step)
    sig = infer_task_signature(task_text, [family])
    ops = ", ".join(sorted(sig.operations)[:3])
    if ev_type == "FINISH":
        return "produce the direct final answer for the user"
    if ops:
        return f"gather {family} evidence for {ops}"
    return f"inspect {family} records needed by the task"


L4_OPERATION_PRIORITY = [
    "date_filter",
    "candidate_set",
    "join",
    "duration_sum",
    "aggregation_average",
    "aggregation_count",
    "ranking_extreme",
    "tie_break",
    "exclusion",
    "final_answer_format",
    "search_answer",
]


def l4_operation_bucket(rec: dict[str, Any]) -> str:
    text = " ".join(
        [
            str(rec.get("observed_purpose") or ""),
            str(rec.get("direct_next_step_hint") or ""),
            str(rec.get("canonical_signature") or ""),
            " ".join(str(x) for x in rec.get("observed_returns") or []),
        ]
    )
    ops = set(infer_operations_from_text(text))
    for op in L4_OPERATION_PRIORITY:
        if op in ops:
            return op
    family = str(rec.get("tool_family") or "unknown").lower()
    tool = str(rec.get("tool") or "unknown").lower()
    if any(token in tool for token in ("search", "list", "get")):
        return f"{family}_lookup"
    return "general_use"


def l4_argument_bucket(rec: dict[str, Any]) -> str:
    args = rec.get("canonical_args")
    if not isinstance(args, dict) or not args:
        return "no_args"
    keys = set(args.keys())
    if "query" in args:
        query = str(args.get("query") or "").lower()
        if "<city>" in query or "city" in query:
            return "query_location"
        if "<scenario_date>" in query or any(month in query for month in ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")):
            return "query_time_keyword"
        if "<person_name>" in query or any(ch.isupper() for ch in str(args.get("query") or "")):
            return "query_identity"
        return "query_keyword"
    if "contact_id" in keys or "user_id" in keys:
        return "id_lookup"
    if "conversation_id" in keys:
        if "min_date" in keys or "max_date" in keys:
            return "conversation_window_read"
        return "conversation_id_read"
    if "zip_code" in keys:
        return "zip_lookup"
    if "tag" in keys or "tags" in keys:
        return "tag_filter"
    if any(k in keys for k in ("min_date", "max_date", "start_time", "end_time", "start_datetime", "end_datetime")):
        return "date_window"
    if "folder_name" in keys:
        return "folder_page"
    if "user_name" in keys:
        return "user_name_lookup"
    if "content" in keys:
        return "content_payload"
    if keys <= {
        "offset",
        "limit",
        "limit_recent_messages_per_conversation",
        "offset_recent_messages_per_conversation",
    }:
        return "pagination"
    return "args_" + "_".join(sorted(keys)[:3])


def l4_granularity_key(rec: dict[str, Any]) -> str:
    return f"{l4_operation_bucket(rec)}__{l4_argument_bucket(rec)}"


def l4_bucket_title(bucket: str) -> str:
    return bucket.replace("__", " / ").replace("_", " ").title()


def next_step_hint(step: dict[str, Any], task_text: str) -> str:
    family = step.get("tool_family")
    if family == "Contacts":
        return "After contact lookup, preserve stable contact identifiers, names, city, age, and email fields for joins."
    if family == "Calendar":
        return "After calendar lookup, filter by explicit date/title/tag conditions before aggregating attendees or durations."
    if family == "Email":
        return "After email lookup, map sender/recipient addresses back to contacts before counting or joining."
    if family == "Messaging":
        return "After message lookup, extract participant or sender identities before joining to Contacts or Calendar."
    if family == "Chats":
        return "After chat lookup, separate one-on-one versus group conversations before deriving people."
    if family == "RentAFlat":
        return "After property lookup, keep price, city, bedroom count, and property name for ranking or threshold checks."
    if family == "City":
        return "After city lookup, apply city-level thresholds before ranking candidate properties or people."
    if step_kind(step) == "FINISH":
        return "Answer directly and keep the final format aligned with the user's requested format."
    return "Use returned identifiers and fields as join keys for the next filtering step."


def extract_l1(trajectories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str, str, str], dict[str, Any]] = {}
    for tr in trajectories:
        task_text = tr.get("task_text") or ""
        outcome = trajectory_outcome(tr)
        step_outcome = "success" if outcome == "pass" else "failure" if outcome in {"fail", "stuck", "timeout"} else "unknown"
        for step in trajectory_steps(tr):
            tool = step.get("tool") or "unknown"
            if tool.startswith("AgentUserInterface.send_message_to_agent"):
                continue
            canonical_args = step.get("canonical_args")
            signature = canonical_signature(tool, canonical_args)
            purpose = purpose_for_step(step, task_text)
            mistake = ""
            if step_outcome == "failure":
                mistake = f"Using {tool} did not by itself resolve the task; verify filters, joins, and final answer format."
            if step_kind(step) == "ERROR":
                mistake = f"Check arguments for {tool}; this call produced an error."
            key = (
                tr["trajectory_id"],
                tool,
                signature,
                json.dumps(canonical_args, sort_keys=True, ensure_ascii=False),
                purpose,
                mistake,
            )
            if key not in grouped:
                grouped[key] = {
                    "record_type": "pending_L1",
                    "level": "L1",
                    "memory_type": "atomic_function_evidence",
                    "tool": tool,
                    "tool_family": step.get("tool_family") or tool_family(step.get("app"), tool),
                    "canonical_signature": signature,
                    "observed_args": step.get("args") or {},
                    "canonical_args": canonical_args,
                    "observed_returns": step.get("return_fields") or [],
                    "observed_purpose": purpose,
                    "direct_next_step_hint": next_step_hint(step, task_text),
                    "common_mistake_candidate": mistake,
                    "outcome": step_outcome,
                    "source_model": tr.get("model"),
                    "source_scenario_id": tr.get("scenario_id"),
                    "source_trajectory_id": tr.get("trajectory_id"),
                    "source_step_ids": [],
                    "created_at": now_iso(),
                }
            grouped[key]["source_step_ids"].append(step.get("step_id"))
            grouped[key]["observed_returns"] = sorted(
                set(grouped[key]["observed_returns"]) | set(step.get("return_fields") or [])
            )[:30]
    records = list(grouped.values())
    for record in records:
        if len(record["source_step_ids"]) > 4 and record["outcome"] != "success":
            record["outcome"] = "inefficient"
            record["common_mistake_candidate"] = (
                record["common_mistake_candidate"]
                or "Repeated similar calls may indicate pagination or broad-scan inefficiency; set stop criteria before continuing."
            )
    return records


def compact_l1_to_l4(l1_records: list[dict[str, Any]], batch_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in l1_records:
        buckets[(rec["tool_family"], rec["tool"], l4_granularity_key(rec))].append(rec)

    cards: list[dict[str, Any]] = []
    ledger: list[dict[str, Any]] = []
    for (family, tool, bucket), records in sorted(buckets.items()):
        returns = sorted({field for rec in records for field in rec.get("observed_returns", [])})[:20]
        if not returns:
            returns = ["no structured return observed"]
        patterns = Counter(json.dumps(rec.get("canonical_args"), sort_keys=True, ensure_ascii=False) for rec in records)
        purposes = [rec.get("observed_purpose", "") for rec in records if rec.get("observed_purpose")]
        hints = sorted({rec.get("direct_next_step_hint", "") for rec in records if rec.get("direct_next_step_hint")})[:4]
        mistakes = sorted({rec.get("common_mistake_candidate", "") for rec in records if rec.get("common_mistake_candidate")})[:4]
        sources = {(rec.get("source_scenario_id"), rec.get("source_model")) for rec in records}
        title = f"{tool} {l4_bucket_title(bucket)} function card"
        when = sorted(set(purposes))[:3] or [f"Use when the task needs {family} evidence for {bucket.replace('_', ' ')}."]
        arg_patterns = {
            "canonical_signatures": sorted({rec.get("canonical_signature") for rec in records if rec.get("canonical_signature")}),
            "common_canonical_args": [json.loads(k) for k, _ in patterns.most_common(3)],
        }
        prompt_view = format_l4_prompt_view(family, tool, when, arg_patterns, returns, mistakes, hints)
        card = {
            "record_type": "active_L4",
            "level": "L4",
            "memory_type": "function_card",
            "memory_id": stable_id("L4", family, tool, bucket),
            "status": "active",
            "tool_family": family,
            "tools": [tool],
            "granularity_key": bucket,
            "operation_type": bucket,
            "title": title,
            "when_to_use": when,
            "argument_patterns": arg_patterns,
            "useful_returns": returns,
            "common_mistakes": mistakes,
            "when_not_to_use": infer_when_not_to_use(family, tool),
            "direct_next_step_hints": hints,
            "prompt_view": prompt_view,
            "last_updated_batch": batch_id,
            "support_summary": {
                "merged_l1_count": len(records),
                "source_scenario_count": len({s for s, _m in sources if s}),
                "source_model_count": len({m for _s, m in sources if m}),
            },
            "retrieval_keys": {
                "tool_families": [family],
                "tools": [tool],
                "operation_type": bucket,
                "operations": infer_operations_from_text(" ".join(purposes + hints)),
            },
        }
        cards.append(card)
        for rec in records:
            ledger.append(
                {
                    "l4_memory_id": card["memory_id"],
                    "source_l1": {
                        "tool": rec.get("tool"),
                        "source_model": rec.get("source_model"),
                        "source_scenario_id": rec.get("source_scenario_id"),
                        "source_trajectory_id": rec.get("source_trajectory_id"),
                        "source_step_ids": rec.get("source_step_ids"),
                        "outcome": rec.get("outcome"),
                    },
                }
            )
    return cards, ledger


def l4_card_key(card: dict[str, Any]) -> tuple[str, str, str]:
    family = str(card.get("tool_family") or "")
    tools = card.get("tools") if isinstance(card.get("tools"), list) else []
    tool = str(tools[0] if tools else card.get("tool") or "")
    retrieval_keys = card.get("retrieval_keys") if isinstance(card.get("retrieval_keys"), dict) else {}
    bucket = str(card.get("granularity_key") or card.get("operation_type") or retrieval_keys.get("operation_type") or "")
    if not bucket:
        bucket = "legacy_general"
    return family, tool, bucket


def _unique_str(items: Iterable[Any], limit: int | None = None) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item).strip()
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


def _merge_arg_patterns(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    prev_patterns = previous.get("argument_patterns") if isinstance(previous.get("argument_patterns"), dict) else {}
    cur_patterns = current.get("argument_patterns") if isinstance(current.get("argument_patterns"), dict) else {}
    signatures = _unique_str(
        list(cur_patterns.get("canonical_signatures") or []) + list(prev_patterns.get("canonical_signatures") or []),
        16,
    )
    args: list[Any] = []
    seen: set[str] = set()
    for item in list(cur_patterns.get("common_canonical_args") or []) + list(prev_patterns.get("common_canonical_args") or []):
        key = json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        args.append(item)
        if len(args) >= 6:
            break
    return {"canonical_signatures": signatures, "common_canonical_args": args}


def _merge_retrieval_keys(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    prev = previous.get("retrieval_keys") if isinstance(previous.get("retrieval_keys"), dict) else {}
    cur = current.get("retrieval_keys") if isinstance(current.get("retrieval_keys"), dict) else {}
    return {
        "tool_families": _unique_str(list(cur.get("tool_families") or []) + list(prev.get("tool_families") or []), 12),
        "tools": _unique_str(list(cur.get("tools") or []) + list(prev.get("tools") or []), 12),
        "operation_type": cur.get("operation_type") or prev.get("operation_type") or current.get("granularity_key") or previous.get("granularity_key"),
        "operations": _unique_str(list(cur.get("operations") or []) + list(prev.get("operations") or []), 16),
    }


def _merge_support_summary(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    prev = previous.get("support_summary") if isinstance(previous.get("support_summary"), dict) else {}
    cur = current.get("support_summary") if isinstance(current.get("support_summary"), dict) else {}
    return {
        "merged_l1_count": int(prev.get("merged_l1_count") or 0) + int(cur.get("merged_l1_count") or 0),
        "source_scenario_count": int(prev.get("source_scenario_count") or 0) + int(cur.get("source_scenario_count") or 0),
        "source_model_count": max(int(prev.get("source_model_count") or 0), int(cur.get("source_model_count") or 0)),
        "previous_support_summary": prev,
        "new_batch_support_summary": cur,
    }


def merge_l4_with_previous(
    current_l4: list[dict[str, Any]],
    previous_l4: list[dict[str, Any]],
    batch_id: str,
    retain_previous: bool = True,
) -> list[dict[str, Any]]:
    """Update function cards with new L1-derived evidence while retaining old cards.

    L4 is keyed by concrete function identity rather than semantic text retrieval:
    same tool family + same tool/function updates the existing card; unseen tools
    create new cards; old cards with no new evidence are carried forward.
    """
    previous_by_key = {l4_card_key(card): card for card in previous_l4 if l4_card_key(card)[1]}
    current_by_key = {l4_card_key(card): card for card in current_l4 if l4_card_key(card)[1]}
    merged: list[dict[str, Any]] = []

    for key, current in sorted(current_by_key.items()):
        previous = previous_by_key.get(key)
        if not previous:
            created = dict(current)
            created["update_policy"] = "create_new_l4"
            created["last_updated_batch"] = batch_id
            merged.append(created)
            continue

        updated = dict(previous)
        updated.update(
            {
                "record_type": "active_L4",
                "level": "L4",
                "memory_type": "function_card",
                "memory_id": previous.get("memory_id") or current.get("memory_id") or stable_id("L4", *key),
                "status": current.get("status") or previous.get("status") or "active",
                "tool_family": current.get("tool_family") or previous.get("tool_family"),
                "tools": _unique_str(list(current.get("tools") or []) + list(previous.get("tools") or []), 8),
                "granularity_key": current.get("granularity_key") or previous.get("granularity_key") or key[2],
                "operation_type": current.get("operation_type") or previous.get("operation_type") or key[2],
                "title": current.get("title") or previous.get("title"),
                "when_to_use": _unique_str(list(current.get("when_to_use") or []) + list(previous.get("when_to_use") or []), 10),
                "argument_patterns": _merge_arg_patterns(previous, current),
                "useful_returns": _unique_str(list(current.get("useful_returns") or []) + list(previous.get("useful_returns") or []), 24),
                "common_mistakes": _unique_str(list(current.get("common_mistakes") or []) + list(previous.get("common_mistakes") or []), 10),
                "when_not_to_use": _unique_str(list(current.get("when_not_to_use") or []) + list(previous.get("when_not_to_use") or []), 8),
                "direct_next_step_hints": _unique_str(
                    list(current.get("direct_next_step_hints") or []) + list(previous.get("direct_next_step_hints") or []),
                    10,
                ),
                "retrieval_keys": _merge_retrieval_keys(previous, current),
                "support_summary": _merge_support_summary(previous, current),
                "prompt_view": current.get("prompt_view") or previous.get("prompt_view") or "",
                "previous_prompt_view": previous.get("prompt_view") or "",
                "update_policy": "update_existing_l4",
                "last_updated_batch": batch_id,
            }
        )
        history = list(previous.get("update_history") or [])[-8:]
        history.append(
            {
                "batch_id": batch_id,
                "action": "update_existing_l4",
                "new_l1_count": (current.get("support_summary") or {}).get("merged_l1_count", 0),
            }
        )
        updated["update_history"] = history
        merged.append(updated)

    if retain_previous:
        current_family_tool = {(family, tool) for family, tool, _bucket in current_by_key}
        for key, previous in sorted(previous_by_key.items()):
            if key in current_by_key:
                continue
            if key[2] == "legacy_general" and (key[0], key[1]) in current_family_tool:
                continue
            carried = dict(previous)
            carried["update_policy"] = "carry_forward_l4"
            carried["carried_forward_in_batch"] = batch_id
            merged.append(carried)

    return sorted(merged, key=lambda card: (card.get("tool_family", ""), ",".join(card.get("tools") or []), card.get("memory_id", "")))


def infer_when_not_to_use(family: str, tool: str) -> list[str]:
    if family in {"Messaging", "Chats", "Email"}:
        return ["Do not use communication tools to deliver the final answer unless the user explicitly asks to contact another person."]
    if family == "Contacts":
        return ["Do not treat all contacts as the target set when the task defines a narrower set elsewhere."]
    if family == "Calendar":
        return ["Do not aggregate calendar events before applying explicit title, date, tag, attendee, and duration filters."]
    return ["Do not rely on this tool alone when the task requires a join with another app or data source."]


def format_l4_prompt_view(
    family: str,
    tool: str,
    when: list[str],
    arg_patterns: dict[str, Any],
    returns: list[str],
    mistakes: list[str],
    hints: list[str],
) -> str:
    args = ", ".join(arg_patterns.get("canonical_signatures", [])[:2]) or tool
    ret = ", ".join(returns[:5]) or "returned fields"
    mistake = mistakes[0] if mistakes else "Do not ignore returned identifiers or pagination metadata."
    hint = hints[0] if hints else "Preserve returned identifiers for later joins."
    return (
        f"Tool family: {family}. Use {tool} when: {runtime_safe_text('; '.join(when[:2]))}. "
        f"Args: {runtime_safe_text(args)}. Useful returns: {runtime_safe_text(ret)}. "
        f"Next: {runtime_safe_text(hint)} Guardrail: {runtime_safe_text(mistake)}"
    )


def infer_operations_from_text(text: str) -> list[str]:
    sig = infer_task_signature(text)
    return sorted(sig.operations)


def step_family_sequence(tr: dict[str, Any]) -> list[str]:
    seq: list[str] = []
    for step in trajectory_steps(tr):
        family = step.get("tool_family")
        if not family or family == "UserInterface":
            continue
        if not seq or seq[-1] != family:
            seq.append(family)
    return seq


def segment_mini_tasks(tr: dict[str, Any]) -> list[dict[str, Any]]:
    steps = [s for s in trajectory_steps(tr) if s.get("tool_family") != "UserInterface"]
    if not steps:
        return []
    segments: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    last_family = None
    for step in steps:
        family = step.get("tool_family")
        ev_type = step_kind(step)
        boundary = bool(current and (family != last_family or ev_type in {"WRITE", "FINISH"}))
        if boundary:
            segments.append(current)
            current = []
        current.append(step)
        last_family = family
    if current:
        segments.append(current)

    mini_tasks: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments, 1):
        families = sorted({s.get("tool_family") for s in seg if s.get("tool_family")})
        ops = infer_operations_from_text(" ".join(s.get("tool", "") + " " + s.get("observation_summary", "") for s in seg))
        name = mini_task_name(families, ops, idx)
        mini_tasks.append(
            {
                "mini_task_name": name,
                "plan": [f"Use {s.get('tool')} to {purpose_for_step(s, tr.get('task_text') or '')}." for s in seg[:5]],
                "tool_families": families,
                "information_flow": " -> ".join(families) if families else "unknown",
                "outcome": "success" if trajectory_outcome(tr) == "pass" else "failure",
                "step_ids": [s.get("step_id") for s in seg],
                "operations": ops,
            }
        )
    return mini_tasks


def mini_task_name(families: list[str], ops: list[str], idx: int) -> str:
    joined = " + ".join(families) if families else "Evidence"
    if any("aggregation" in op for op in ops):
        return f"{joined} aggregation stage"
    if "ranking_extreme" in ops:
        return f"{joined} ranking stage"
    if "join" in ops:
        return f"{joined} join stage"
    if "date_filter" in ops:
        return f"{joined} date-filter stage"
    return f"{joined} stage {idx}"


def extract_l2(trajectories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for tr in trajectories:
        mini_tasks = segment_mini_tasks(tr)
        families = step_family_sequence(tr)
        outcome = trajectory_outcome(tr)
        failure_mode = trajectory_failure_mode(tr)
        task_pattern = summarize_task_pattern(tr.get("task_text") or "")
        plan = []
        if families:
            plan.append("Follow information flow: " + " -> ".join(families) + ".")
        operations = trajectory_operations(tr)
        if operations:
            plan.append("Apply operations: " + ", ".join(operations) + ".")
        plan.append("Finish with the requested answer format using live observations.")
        records.append(
            {
                "level": "L2",
                "memory_type": "single_trajectory_plan",
                "memory_id": stable_id("L2", tr["trajectory_id"]),
                "title": f"{tr.get('model')} plan for {task_pattern}",
                "task_pattern": task_pattern,
                "mini_tasks": mini_tasks,
                "overall_plan": plan,
                "source_model": tr.get("model"),
                "source_scenario_id": tr.get("scenario_id"),
                "source_trajectory_id": tr.get("trajectory_id"),
                "outcome": outcome,
                "failure_mode": failure_mode or "unknown",
                "tool_families": families,
                "operations": operations,
                "prompt_view": "",
            }
        )
    return records


def summarize_task_pattern(task_text: str) -> str:
    sig = infer_task_signature(task_text)
    apps = ", ".join(sorted(sig.apps)) or "multi-app"
    ops = ", ".join(sorted(sig.operations)) or "search-answer"
    ents = ", ".join(sorted(sig.entity_keys)) or "entities"
    return f"{apps} task with {ops} over {ents}"


def extract_l3(trajectories: list[dict[str, Any]], l2_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)
    l2_by_traj = {r["source_trajectory_id"]: r for r in l2_records}
    for tr in trajectories:
        if trajectory_outcome(tr) == "infra_error":
            continue
        by_scenario[tr["scenario_id"]].append(tr)

    records: list[dict[str, Any]] = []
    for scenario_id, group in sorted(by_scenario.items()):
        if len(group) < 2:
            continue
        successes = [tr for tr in group if trajectory_outcome(tr) == "pass"]
        failures = [tr for tr in group if trajectory_outcome(tr) not in {"pass", "infra_error"}]
        step_counts = {tr["model"]: len(tr.get("agent_tool_sequence") or tr.get("tool_sequence") or []) for tr in group}
        if not successes:
            # All-failure cases are handled by the LLM refiner as rescue memories.
            # A deterministic "best failed path" tends to become unsafe runtime advice.
            continue
        if not failures:
            # Still record efficiency contrast only when all successful trajectories
            # show a clear step gap.
            if len(set(step_counts.values())) < 2 or max(step_counts.values()) - min(step_counts.values()) < 8:
                continue
        efficient_models = [m for m, n in step_counts.items() if n == min(step_counts.values())]
        inefficient_models = [m for m, n in step_counts.items() if n >= min(step_counts.values()) + 8]
        first_success = successes[0] if successes else min(group, key=lambda tr: step_counts[tr["model"]])
        first_failure = failures[0] if failures else max(group, key=lambda tr: step_counts[tr["model"]])
        divergence = find_critical_divergence(first_success, first_failure)
        related_families = sorted(set(step_family_sequence(first_success)) | set(step_family_sequence(first_failure)))
        related_ops = sorted(set(trajectory_operations(first_success)) | set(trajectory_operations(first_failure)))
        positive = [
            f"{first_success.get('model')} used: {' -> '.join(step_family_sequence(first_success)) or 'no tool sequence'}.",
            "It preserved candidate-set filters and joined evidence before final response."
            if trajectory_outcome(first_success) == "pass"
            else "It used fewer steps than alternative trajectories.",
        ]
        first_failure_mode = trajectory_failure_mode(first_failure)
        failed_summary = (
            f"{first_failure.get('model')} path: {' -> '.join(step_family_sequence(first_failure)) or 'no tool sequence'}; "
            f"outcome={trajectory_outcome(first_failure)} failure_mode={first_failure_mode or 'unknown'}."
        )
        lesson = contrastive_lesson(related_families, related_ops, first_failure_mode)
        records.append(
            {
                "level": "L3",
                "memory_type": "head_to_head_contrast",
                "memory_id": stable_id("L3", scenario_id, [tr["trajectory_id"] for tr in group]),
                "title": f"Contrast for {summarize_task_pattern(first_success.get('task_text') or '')}",
                "status": "active",
                "scenario_id": scenario_id,
                "task_pattern": summarize_task_pattern(first_success.get("task_text") or ""),
                "positive_path": positive,
                "negative_contrast": {
                    "failed_path": failed_summary,
                    "avoid": lesson,
                },
                "efficiency_contrast": {
                    "efficient_models": efficient_models,
                    "inefficient_models": inefficient_models,
                    "efficiency_lesson": "Prefer the shortest path that still preserves all explicit filters, joins, and final-format checks.",
                },
                "head_to_head_evidence": {
                    "successful_models": [tr["model"] for tr in successes],
                    "failed_models": [tr["model"] for tr in failures],
                    "efficient_models": efficient_models,
                    "inefficient_models": inefficient_models,
                    "critical_divergence": divergence,
                },
                "transferable_lesson": lesson,
                "related_tool_families": related_families,
                "related_operations": related_ops,
                "children_L2": [
                    l2_by_traj[tr["trajectory_id"]]["memory_id"]
                    for tr in group
                    if tr["trajectory_id"] in l2_by_traj
                ],
                "prompt_view": format_l3_prompt_view(positive, failed_summary, lesson),
            }
        )
    return records


def find_critical_divergence(success: dict[str, Any], failure: dict[str, Any]) -> str:
    s_seq = step_family_sequence(success)
    f_seq = step_family_sequence(failure)
    for idx, (s, f) in enumerate(zip(s_seq, f_seq), 1):
        if s != f:
            return f"At stage {idx}, successful path used {s}; failed/less useful path used {f}."
    if len(s_seq) != len(f_seq):
        return "Paths shared early app families but diverged in how long they continued scanning or when they finalized."
    return "Critical divergence is in filter/join/final-format handling rather than app family order."


def contrastive_lesson(families: list[str], ops: list[str], failure_mode: str | None) -> str:
    if failure_mode == "wrong_date":
        return "Anchor relative dates to the environment reference time before calendar or message searches; do not substitute real-world current dates."
    if failure_mode == "wrong_final_tool":
        return "For answer-only tasks, respond directly instead of using communication tools to send the result."
    if failure_mode == "over_scanning":
        return "Set stop criteria before broad scans: use metadata totals, explicit filters, and answer-format needs."
    if "Contacts" in families and any(f in families for f in ("Email", "Messaging", "Chats", "Calendar")):
        return "Derive the candidate set from the defining app first, then join to Contacts for attributes; do not aggregate all contacts."
    if "Calendar" in families:
        return "Apply title/date/tag filters before counting, ranking, or summing calendar-derived candidates."
    if "RentAFlat" in families and "City" in families:
        return "Filter properties by city-level constraints before ranking by price or selecting a property name."
    return "Keep explicit filters, joins, and final answer format checks in order; do not answer from a partial candidate set."


def format_l3_prompt_view(positive: list[str], failed_summary: str, lesson: str) -> str:
    return (
        "Successful prior trajectories did: "
        + runtime_safe_text(" ".join(positive))[:280]
        + " Failed/inefficient path: "
        + runtime_safe_text(failed_summary)[:220]
        + " Avoid: "
        + runtime_safe_text(lesson)[:220]
    )


CLUSTER_RULES = [
    (
        "person_contact_resolution",
        {"Contacts"},
        {"candidate_set", "join"},
        "Resolve people or contacts before using their attributes.",
    ),
    (
        "calendar_event_set_construction",
        {"Calendar"},
        {"date_filter", "candidate_set", "duration_sum"},
        "Construct a filtered calendar event set before aggregation.",
    ),
    (
        "messaging_participant_extraction",
        {"Messaging", "Chats"},
        {"candidate_set", "join"},
        "Extract senders or participants from messages/chats before joining elsewhere.",
    ),
    (
        "email_contact_filtering",
        {"Email", "Contacts"},
        {"candidate_set", "join", "aggregation_count"},
        "Use email sender/recipient evidence to filter contacts before counting.",
    ),
    (
        "ranking_threshold_tiebreak",
        {"RentAFlat", "City", "Contacts", "Calendar"},
        {"ranking_extreme", "tie_break"},
        "Rank only after all thresholds and tie-break rules are applied.",
    ),
    (
        "final_answer_guardrail",
        {"UserInterface", "Messaging", "Email", "Chats"},
        {"final_answer_format", "search_answer"},
        "Keep final answers direct unless contacting another person is required.",
    ),
]


def promote_l5(
    l2_records: list[dict[str, Any]],
    l3_records: list[dict[str, Any]],
    l4_cards: list[dict[str, Any]],
    use_l2: bool = False,
) -> list[dict[str, Any]]:
    """Promote runtime playbooks from contrastive memories.

    L2 records are single-trajectory plans. They are useful audit evidence, but
    unsafe as default playbook seeds because failed trajectories can accidentally
    become executable advice. The v3 default therefore promotes L5 from L3
    contrast/rescue memories plus L4 function cards. Set ``use_l2=True`` only
    for an explicit ablation.
    """
    children: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_records = (l2_records if use_l2 else []) + l3_records
    for rec in all_records:
        families = set(rec.get("tool_families") or rec.get("related_tool_families") or [])
        ops = set(rec.get("operations") or rec.get("related_operations") or [])
        matched = False
        for name, req_families, req_ops, _desc in CLUSTER_RULES:
            if families & req_families and (not req_ops or ops & req_ops):
                children[name].append(rec)
                matched = True
        if not matched and families:
            children["multi_app_join_and_filter"].append(rec)

    cards_by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for card in l4_cards:
        cards_by_family[card.get("tool_family", "")].append(card)

    playbooks: list[dict[str, Any]] = []
    for name, records in sorted(children.items()):
        if len(records) < 2:
            continue
        families = sorted({f for rec in records for f in (rec.get("tool_families") or rec.get("related_tool_families") or [])})
        ops = sorted({op for rec in records for op in (rec.get("operations") or rec.get("related_operations") or [])})
        failures = sorted({rec.get("failure_mode") for rec in records if rec.get("failure_mode") and rec.get("failure_mode") != "none"})
        scored_l4: list[tuple[int, str]] = []
        op_set = set(ops)
        for family in families:
            for card in cards_by_family.get(family, []):
                keys = card.get("retrieval_keys") if isinstance(card.get("retrieval_keys"), dict) else {}
                card_ops = set(keys.get("operations") or [])
                bucket = str(card.get("granularity_key") or card.get("operation_type") or keys.get("operation_type") or "")
                score = len(op_set & card_ops)
                if bucket in op_set:
                    score += 2
                if score <= 0:
                    score = 1
                scored_l4.append((score, card["memory_id"]))
        related_l4 = []
        for _score, mid in sorted(scored_l4, reverse=True):
            if mid not in related_l4:
                related_l4.append(mid)
            if len(related_l4) >= 4:
                break
        child_ids = [rec["memory_id"] for rec in records if rec.get("memory_id")]
        trigger = playbook_trigger(name, families, ops)
        plan = recommended_plan(name, families, ops)
        abstain_when = abstain_when_for_cluster(name)
        prompt_view = format_l5_prompt_view(name, trigger, plan, failures, related_l4, abstain_when)
        playbooks.append(
            {
                "level": "L5",
                "memory_type": "task_cluster_playbook",
                "memory_id": stable_id("L5", name, families, ops),
                "status": "active",
                "title": name.replace("_", " ").title(),
                "trigger": trigger,
                "task_pattern": name,
                "user_condition_pattern": deidentify_text(trigger),
                "abstain_when": abstain_when,
                "recommended_plan": plan,
                "mini_task_sequence": infer_mini_sequence(name, families),
                "tool_families": families,
                "common_failure_branches": common_failure_branches(name, failures),
                "guardrails": guardrails_for_cluster(name),
                "related_L4_function_cards": related_l4,
                "children_L2_L3": child_ids,
                "retrieval_keys": {"tool_families": families, "operations": ops, "pattern": name},
                "prompt_view": prompt_view,
            }
        )
    return playbooks


def playbook_trigger(name: str, families: list[str], ops: list[str]) -> str:
    if name == "person_contact_resolution":
        return "A task defines a subset of people in one app and asks for contact attributes such as city, age, email, or identity."
    if name == "calendar_event_set_construction":
        return "A task asks about events, attendees, durations, titles, tags, or relative date windows."
    if name == "messaging_participant_extraction":
        return "A task asks who sent or participated in a message/chat, then uses that person for another lookup."
    if name == "email_contact_filtering":
        return "A task filters contacts by email senders/recipients or counts email exchanges with a derived person."
    if name == "ranking_threshold_tiebreak":
        return "A task ranks candidates after thresholds or applies tie-break rules."
    if name == "final_answer_guardrail":
        return "A task asks to tell the user, answer only, or provide a number/name directly."
    return f"A task combines {', '.join(families)} with operations {', '.join(ops)}."


def abstain_when_for_cluster(name: str) -> list[str]:
    if name == "person_contact_resolution":
        return ["Ignore when the task does not define a person subset outside Contacts or does not ask for contact attributes."]
    if name == "calendar_event_set_construction":
        return ["Ignore when calendar events are not the source of the candidate set or date window."]
    if name == "messaging_participant_extraction":
        return ["Ignore when the target person is not derived from a message/chat sender or participant set."]
    if name == "email_contact_filtering":
        return ["Ignore when email evidence is not part of the contact filter or exchange count."]
    if name == "ranking_threshold_tiebreak":
        return ["Ignore when there is no ranking, threshold, or explicit tie-break operation."]
    return ["Ignore when the current task does not match the stated dataflow trigger."]


def recommended_plan(name: str, families: list[str], ops: list[str]) -> list[str]:
    if name == "person_contact_resolution":
        return [
            "Identify exactly how the target person set is defined.",
            "Use the defining app first to create the candidate set.",
            "Join to Contacts only for requested attributes.",
            "Apply aggregation, ranking, or tie-breaks after the join.",
        ]
    if name == "calendar_event_set_construction":
        return [
            "Anchor relative dates to the environment reference time.",
            "Search/filter Calendar by title, tag, attendee, and date before aggregation.",
            "Preserve attendee names and durations for downstream joins or sums.",
        ]
    if name == "messaging_participant_extraction":
        return [
            "Search both relevant messaging surfaces when the prompt is ambiguous.",
            "Extract sender/participant identity, then join through Contacts if attributes are needed.",
            "Do not count unrelated conversations after the candidate set is fixed.",
        ]
    if name == "email_contact_filtering":
        return [
            "Gather email senders/recipients matching the prompt condition.",
            "Map email addresses to contacts before counting people or attributes.",
            "Count bidirectional exchanges only after the target person is identified.",
        ]
    if name == "ranking_threshold_tiebreak":
        return [
            "Apply all eligibility filters and thresholds before ranking.",
            "Rank with the requested metric only on eligible candidates.",
            "Apply tie-break rules at the final candidate-selection stage.",
        ]
    if name == "final_answer_guardrail":
        return [
            "Check whether the user asks for a direct final answer or for contacting someone else.",
            "Use direct assistant response for answer-only search tasks.",
            "Keep the final answer format exact: number only, name only, or concise text.",
        ]
    return ["Build candidate set, join required evidence, apply operations, then answer in the requested format."]


def infer_mini_sequence(name: str, families: list[str]) -> list[str]:
    if name == "final_answer_guardrail":
        return ["verify answer format", "direct final response"]
    return [f"{family} evidence" for family in families] + ["join/filter", "final answer"]


def common_failure_branches(name: str, failures: list[str]) -> list[str]:
    base = [f for f in failures if f and f != "unknown"][:4]
    if name == "calendar_event_set_construction":
        base.append("Using real-world current dates instead of the task reference date.")
    if name == "person_contact_resolution":
        base.append("Aggregating all contacts instead of the prompt-defined subset.")
    if name == "final_answer_guardrail":
        base.append("Using message/email/chat tools to send the final answer when a direct answer is required.")
    return sorted(set(base))[:6]


def guardrails_for_cluster(name: str) -> list[str]:
    if name == "final_answer_guardrail":
        return ["Do not use communication tools for final answer delivery unless the task explicitly requires contacting another person."]
    if name == "calendar_event_set_construction":
        return ["Never aggregate calendar records until the explicit date, title, tag, and attendee filters are applied."]
    if name == "ranking_threshold_tiebreak":
        return ["Tie-break only after eligibility filtering and metric ranking."]
    return ["Do not blindly replay prior trajectories; live observations are ground truth."]


def format_l5_prompt_view(
    name: str,
    trigger: str,
    plan: list[str],
    failures: list[str],
    related_l4: list[str],
    abstain_when: list[str] | None = None,
) -> str:
    avoid = "; ".join(common_failure_branches(name, failures)[:3]) or "partial joins or premature final answers"
    abstain = (abstain_when or abstain_when_for_cluster(name))[0]
    return (
        f"Apply when: {runtime_safe_text(trigger)} Plan: "
        + " ".join(f"- {runtime_safe_text(step)}" for step in plan[:4])
        + f" Avoid: {runtime_safe_text(avoid)} Abstain when: {runtime_safe_text(abstain)} "
        + f"Related function cards: {', '.join(related_l4[:4])}."
    )


def is_runtime_active_memory(memory: dict[str, Any]) -> bool:
    if memory.get("status", "active") != "active" or not memory.get("prompt_view"):
        return False
    if memory.get("level") == "L4":
        tools = " ".join(memory.get("tools") or []).lower()
        if "get_api_call_count" in tools or "get_api_call_limit" in tools:
            return False
    return True


def active_memory_bank(
    l4: list[dict[str, Any]],
    l5: list[dict[str, Any]],
    l3: list[dict[str, Any]],
    l2: list[dict[str, Any]] | None = None,
    include_l2_runtime: bool = False,
) -> list[dict[str, Any]]:
    active_l2 = (l2 or []) if include_l2_runtime else []
    active = [m for m in l5 + l4 + l3 + active_l2 if is_runtime_active_memory(m)]
    order = {"L5": 0, "L4": 1, "L3": 2, "L2": 3}
    return sorted(active, key=lambda m: (order.get(m.get("level"), 99), m.get("memory_id", "")))


def memory_retrieval_text(memory: dict[str, Any]) -> str:
    chunks = [
        memory.get("title", ""),
        memory.get("prompt_view", ""),
        memory.get("trigger", ""),
        " ".join(memory.get("abstain_when") or []),
        memory.get("task_pattern", ""),
        " ".join(memory.get("tool_families") or memory.get("related_tool_families") or []),
        " ".join(memory.get("tools") or []),
        " ".join(memory.get("related_operations") or []),
        json.dumps(memory.get("retrieval_keys") or {}, ensure_ascii=False),
        json.dumps(memory.get("transfer_contract") or {}, ensure_ascii=False),
        json.dumps(memory.get("decision_gates") or {}, ensure_ascii=False),
        json.dumps(memory.get("runtime_checks") or {}, ensure_ascii=False),
        memory.get("coverage_rule", ""),
        memory.get("failure_signature", ""),
        memory.get("identity_resolution_rule", ""),
        memory.get("candidate_eligibility_rule", ""),
        " ".join(memory.get("repair_plan") or []),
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
    task_sig: TaskSignature,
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
        if pattern == "messaging_participant_extraction" and "Calendar" in task_domains:
            if "attendee" in low_task or "attendees" in low_task:
                boost -= 0.12
        if pattern == "calendar_event_set_construction" and "Calendar" not in task_domains:
            return False, "calendar_playbook_requires_calendar_task", 0.0
        if pattern == "calendar_event_set_construction" and "Calendar" in task_domains:
            if "date_filter" in task_sig.operations:
                boost += 0.08
            if "calendar_attendee" in task_sig.entity_keys or "attendee" in low_task:
                boost += 0.08
            if "aggregation_average" in task_sig.operations:
                boost += 0.05
        if pattern == "ranking_threshold_tiebreak":
            ranking_ops = {"ranking_extreme", "tie_break"} & set(task_sig.operations)
            if not ranking_ops:
                return False, "ranking_playbook_requires_ranking_or_tiebreak", 0.0
            if {"RentAFlat", "City"} & task_domains:
                boost += 0.10
            else:
                boost += 0.02
            if not ({"RentAFlat", "City"} & task_domains) and {"Email", "Messaging", "Chats", "Calendar"} & task_domains:
                boost -= 0.08
        if pattern == "person_contact_resolution" and {"RentAFlat", "City"} & task_domains and "Email" not in task_domains:
            boost -= 0.08

    if level == "L3":
        if {"RentAFlat", "City"} & task_domains and not ({"RentAFlat", "City"} & mem_domains):
            return False, "l3_domain_mismatch_property_city", 0.0
        if "Email" in task_domains and "Email" not in mem_domains and not ({"Messaging", "Calendar"} & task_domains):
            return False, "l3_domain_mismatch_email", 0.0

    return True, "", boost


def score_memory_for_task(
    task_text: str,
    task_sig: TaskSignature,
    memory: dict[str, Any],
    scenario_id: str | None = None,
    exclude_same_scenario: bool = True,
) -> tuple[float, dict[str, float | str]]:
    if memory.get("status", "active") != "active":
        return -999.0, {"excluded": "inactive"}
    sources = set(memory.get("source_scenario_ids") or [])
    if not sources:
        sources.update(memory.get("head_to_head_evidence", {}).get("source_scenario_ids") or [])
    same_scenario_match = bool(scenario_id and scenario_id == memory.get("scenario_id"))
    if exclude_same_scenario and scenario_id:
        if scenario_id == memory.get("scenario_id") or scenario_id in sources:
            return -999.0, {"excluded": "same_scenario"}
        if scenario_id in set(memory.get("children_L2_L3") or []):
            return -999.0, {"excluded": "same_scenario"}

    text = memory_retrieval_text(memory)
    mem_sig = infer_task_signature(text, memory.get("tool_families") or memory.get("related_tool_families") or [])
    mem_domains = memory_domain(memory, text)
    allowed, excluded_reason, domain_boost = retrieval_gate(task_text, task_sig, memory, mem_domains)
    if same_scenario_match and not exclude_same_scenario:
        domain_boost += 0.25
    if not allowed:
        return -999.0, {"excluded": excluded_reason}
    lex = cosine_bow(task_text, text)
    app = jaccard(task_sig.apps, mem_sig.apps)
    op = jaccard(task_sig.operations, mem_sig.operations)
    entity = jaccard(task_sig.entity_keys, mem_sig.entity_keys)
    level_bonus = {"L5": 0.10, "L4": 0.03, "L3": 0.05, "L2": 0.07}.get(memory.get("level"), 0.0)
    support = memory.get("support_summary") or {}
    evidence_bonus = min(0.08, 0.01 * int(support.get("source_scenario_count") or 0))
    families = memory.get("tool_families") or memory.get("related_tool_families") or []
    breadth_penalty = 0.0
    if memory.get("level") == "L5":
        breadth_penalty = 0.04 * max(0, len(set(families)) - 4)
    if memory.get("level") == "L3" and (app < 0.35 or op < 0.30):
        breadth_penalty += 0.12
    if memory.get("level") == "L2" and (app >= 0.50 and op >= 0.40):
        domain_boost += 0.08
    score = 0.30 * lex + 0.28 * app + 0.24 * op + 0.10 * entity + level_bonus + evidence_bonus + domain_boost
    score -= breadth_penalty
    return score, {
        "lexical": lex,
        "app_overlap": app,
        "operation_overlap": op,
        "entity_overlap": entity,
        "level_bonus": level_bonus,
        "evidence_bonus": evidence_bonus,
        "domain_boost": domain_boost,
        "breadth_penalty": breadth_penalty,
    }


def retrieve_hierarchical(
    task_text: str,
    memories: list[dict[str, Any]],
    scenario_id: str | None = None,
    exclude_same_scenario: bool = True,
    max_l5: int = 1,
    max_l4: int = 1,
    max_l3: int = 2,
    max_l2: int = 0,
    min_score: float = 0.30,
    min_margin: float = 0.0,
) -> tuple[list[tuple[dict[str, Any], float, dict[str, Any]]], list[str]]:
    task_sig = infer_task_signature(task_text)
    scored: list[tuple[dict[str, Any], float, dict[str, Any]]] = []
    excluded: list[str] = []
    for memory in memories:
        score, parts = score_memory_for_task(task_text, task_sig, memory, scenario_id, exclude_same_scenario)
        if score < -100:
            if memory.get("memory_id"):
                excluded.append(memory["memory_id"])
            continue
        if memory.get("level") == "L3":
            if float(parts.get("app_overlap", 0.0)) < 0.30 or float(parts.get("operation_overlap", 0.0)) < 0.10:
                continue
            level_min_score = max(min_score, 0.42)
        else:
            level_min_score = min_score
        if score >= level_min_score:
            scored.append((memory, score, parts))
    scored.sort(key=lambda item: item[1], reverse=True)
    limits = {"L5": max_l5, "L4": max_l4, "L3": max_l3, "L2": max_l2}
    if scored and min_margin > 0:
        margin_pool = [item for item in scored if limits.get(item[0].get("level"), 0) > 0]
        runner_up = margin_pool[1][1] if len(margin_pool) > 1 else 0.0
        if margin_pool and margin_pool[0][1] - runner_up < min_margin:
            return [], excluded
    selected: list[tuple[dict[str, Any], float, dict[str, Any]]] = []
    counts = Counter()
    l4_semantic_seen: set[str] = set()
    for item in scored:
        level = item[0].get("level")
        if counts[level] >= limits.get(level, 0):
            continue
        if level == "L4":
            key = l4_semantic_key(item[0])
            if key in l4_semantic_seen:
                continue
            l4_semantic_seen.add(key)
        selected.append(item)
        counts[level] += 1
    selected.sort(key=lambda item: ({"L5": 0, "L4": 1, "L3": 2, "L2": 3}.get(item[0].get("level"), 9), -item[1]))
    return selected, excluded


def l4_semantic_key(memory: dict[str, Any]) -> str:
    tool = " ".join(memory.get("tools") or []).lower()
    family = str(memory.get("tool_family") or "").lower()
    if family == "messaging":
        if "regex_search" in tool or re.search(r"\bsearch\b", tool):
            return "messaging.search"
        if "lookup_user_id" in tool or "get_user_id" in tool:
            return "messaging.identity_lookup"
        if "get_user_name_from_id" in tool:
            return "messaging.identity_reverse_lookup"
    if family == "city" and "api_call" in tool:
        return "city.api_budget"
    return family + ":" + tool


def render_hierarchical_prompt(
    task_text: str,
    selected: list[tuple[dict[str, Any], float, dict[str, Any]]],
    scenario_id: str | None = None,
) -> str:
    sig = infer_task_signature(task_text)
    if not selected:
        return ""
    lines = [
        "## Task-Specific Reference Memory",
        "",
        "These memories are distilled from previous model trajectories.",
        "They are soft guidance, not facts about the current environment.",
        "Use live tool observations as ground truth.",
        "Ignore any memory whose trigger does not match the current task.",
        "",
        "Inferred task signature:",
        f"- apps: {', '.join(sorted(sig.apps)) or 'unknown'}",
        f"- operations: {', '.join(sorted(sig.operations)) or 'unknown'}",
        f"- entity keys: {', '.join(sorted(sig.entity_keys)) or 'unknown'}",
        "",
    ]
    for idx, (memory, score, _parts) in enumerate(selected, 1):
        level = memory.get("level")
        label = {"L5": "TASK PLAYBOOK", "L4": "FUNCTION CARD", "L3": "HEAD-TO-HEAD GUARDRAIL"}.get(level, level)
        if level == "L3" and memory.get("memory_type") == "all_model_failure_rescue":
            label = "RESCUE GUARDRAIL"
        lines.append(f"{idx}. [{label}][id={memory.get('memory_id')}][score={score:.3f}]")
        if level == "L5":
            lines.append(f"Apply when: {runtime_safe_text(memory.get('trigger', ''))}")
            lines.append("Plan:")
            for step in memory.get("recommended_plan", [])[:3]:
                lines.append(f"- {runtime_safe_text(step)}")
            avoids = memory.get("common_failure_branches") or memory.get("guardrails") or []
            if avoids:
                lines.append("Avoid:")
                for item in avoids[:2]:
                    lines.append(f"- {runtime_safe_text(item)}")
        elif level == "L4":
            lines.append(runtime_safe_text(memory.get("prompt_view", ""))[:300])
        else:
            lines.append(runtime_safe_text(memory.get("prompt_view", ""))[:300])
        lines.append("")
    lines.extend(
        [
            "Rules:",
            "- Prefer current observations over memory.",
            "- Do not blindly replay prior trajectories.",
            "- Keep final answer format aligned with the user request.",
            "- If memory seems irrelevant, ignore it.",
        ]
    )
    return "\n".join(lines).strip() + "\n"


def selection_payload(
    scenario_id: str,
    task_text: str,
    selected: list[tuple[dict[str, Any], float, dict[str, Any]]],
    excluded: list[str],
    memory_bank_paths: dict[str, str],
    prompt_path: str | None = None,
) -> dict[str, Any]:
    return {
        "scenario_id": scenario_id,
        "task_text": task_text,
        "inferred_task_signature": infer_task_signature(task_text).to_json(),
        "selected_memory_ids": [m["memory_id"] for m, _score, _parts in selected],
        "selected_memory_levels": [m["level"] for m, _score, _parts in selected],
        "selection_scores": {
            m["memory_id"]: {"score": round(score, 4), "parts": {k: round(float(v), 4) for k, v in parts.items() if isinstance(v, (int, float))}}
            for m, score, parts in selected
        },
        "excluded_same_scenario_memory_ids": excluded,
        "top_k": len(selected),
        "memory_bank_paths": memory_bank_paths,
        "rendered_prompt_path": prompt_path,
    }


def build_retrieval_preview(
    trajectories: list[dict[str, Any]],
    active_memories: list[dict[str, Any]],
    memory_bank_paths: dict[str, str],
    prompt_dir: Path,
    selection_log_dir: Path | None = None,
) -> list[dict[str, Any]]:
    seen: set[str] = set()
    previews: list[dict[str, Any]] = []
    prompt_dir.mkdir(parents=True, exist_ok=True)
    for tr in trajectories:
        scenario_id = tr["scenario_id"]
        if scenario_id in seen:
            continue
        seen.add(scenario_id)
        selected, excluded = retrieve_hierarchical(tr.get("task_text") or "", active_memories, scenario_id=scenario_id)
        prompt = render_hierarchical_prompt(tr.get("task_text") or "", selected, scenario_id=scenario_id)
        prompt_path = prompt_dir / f"{scenario_id}_prompt_memory_block.txt"
        prompt_path.write_text(prompt, encoding="utf-8")
        payload = selection_payload(
            scenario_id,
            tr.get("task_text") or "",
            selected,
            excluded,
            memory_bank_paths,
            str(prompt_path),
        )
        if selection_log_dir is not None:
            scenario_dir = selection_log_dir / scenario_id
            scenario_dir.mkdir(parents=True, exist_ok=True)
            scenario_prompt = scenario_dir / "prompt_memory_block.txt"
            scenario_prompt.write_text(prompt, encoding="utf-8")
            payload["rendered_prompt_path"] = str(scenario_prompt)
            write_json(scenario_dir / "RTM_MEMORY_SELECTION.json", payload)
        previews.append(payload)
    return previews


def quality_checks(
    active: list[dict[str, Any]],
    l1: list[dict[str, Any]],
    l2: list[dict[str, Any]],
    l3: list[dict[str, Any]],
    l4: list[dict[str, Any]],
    l5: list[dict[str, Any]],
    previews: list[dict[str, Any]],
) -> tuple[dict[str, Any], str, str]:
    levels = Counter(memory.get("level", "unknown") for memory in active + l1)
    hard_failures: list[str] = []
    warnings: list[str] = []
    if any(memory.get("level") == "L1" for memory in active):
        hard_failures.append("Active runtime memory contains raw L1 evidence.")
    for memory in active:
        if not memory.get("prompt_view"):
            hard_failures.append(f"{memory.get('memory_id')} missing prompt_view.")
        if len(tokenize(memory.get("prompt_view", ""))) > 160:
            warnings.append(f"{memory.get('memory_id')} prompt_view may be too long.")
        lowered = memory.get("prompt_view", "").lower()
        if any(label in lowered for label in ("gaia2 search", "execution split", "heldout", "oracle", "gold answer")):
            hard_failures.append(f"{memory.get('memory_id')} contains benchmark/verifier leakage wording.")
        if "scenario_universe" in lowered:
            hard_failures.append(f"{memory.get('memory_id')} contains source scenario id in prompt_view.")
        if any(token in memory.get("prompt_view", "") for token in RUNTIME_PLACEHOLDER_REPLACEMENTS):
            warnings.append(f"{memory.get('memory_id')} prompt_view contains placeholder tokens; convert to natural runtime wording.")
    for memory in l4:
        if not memory.get("tools") or not memory.get("argument_patterns") or not memory.get("useful_returns"):
            warnings.append(f"{memory.get('memory_id')} L4 card lacks tools, argument patterns, or useful returns.")
        if len(memory.get("tool_family", "")) == 0:
            hard_failures.append(f"{memory.get('memory_id')} L4 card missing tool_family.")
    for memory in l5:
        if not memory.get("recommended_plan") or not memory.get("common_failure_branches"):
            warnings.append(f"{memory.get('memory_id')} L5 lacks plan or failure branches.")
        if not memory.get("related_L4_function_cards"):
            warnings.append(f"{memory.get('memory_id')} L5 has no related L4 cards.")
    for memory in l3:
        ev = memory.get("head_to_head_evidence") or {}
        is_all_failure_rescue = memory.get("memory_type") == "all_model_failure_rescue" or memory.get("contrast_type") == "all_model_failure"
        if not (ev.get("successful_models") or ev.get("efficient_models")) or not (
            ev.get("failed_models") or ev.get("inefficient_models")
        ):
            if not is_all_failure_rescue:
                warnings.append(f"{memory.get('memory_id')} L3 contrast has weak head-to-head evidence.")
    signatures = Counter(" | ".join(p.get("selected_memory_ids", [])) for p in previews)
    if len(signatures) <= 2 and len(previews) > 4:
        warnings.append("Retrieval preview may be insufficiently task-specific; many scenarios share the same selection.")
    same_scenario_leaks = 0
    for p in previews:
        if any(mid in p.get("selected_memory_ids", []) for mid in p.get("excluded_same_scenario_memory_ids", [])):
            same_scenario_leaks += 1
    if same_scenario_leaks:
        hard_failures.append("Same-scenario excluded memories appeared in selected_memory_ids.")

    metrics = {
        "created_at": now_iso(),
        "counts": {
            "pending_l1": len(l1),
            "l2_single_trajectory_plans": len(l2),
            "l3_head_to_head_contrasts": len(l3),
            "l4_function_cards": len(l4),
            "l5_task_cluster_playbooks": len(l5),
            "active_runtime_memories": len(active),
            "active_by_level": dict(Counter(m.get("level", "unknown") for m in active)),
        },
        "quality": {
            "hard_failures": hard_failures,
            "warnings": warnings,
            "passes_hard_checks": not hard_failures,
            "retrieval_signature_count": len(signatures),
            "same_scenario_leaks": same_scenario_leaks,
        },
    }
    report_lines = [
        "# Hierarchical Memory Quality Report",
        "",
        "## Counts",
        "",
    ]
    for key, value in metrics["counts"].items():
        report_lines.append(f"- {key}: {value}")
    report_lines.extend(["", "## Hard Failures", ""])
    report_lines.extend(f"- {item}" for item in hard_failures) if hard_failures else report_lines.append("- none")
    report_lines.extend(["", "## Warnings", ""])
    report_lines.extend(f"- {item}" for item in warnings) if warnings else report_lines.append("- none")
    report_lines.extend(
        [
            "",
            "## Self-Review",
            "",
            "- Active runtime memory contains L4 function cards, L5 task playbooks, and L3 guardrails only.",
            "- L1 evidence is kept as pending/archive evidence and is not injected.",
            "- L2 single-trajectory plans are audit-only by default; runtime memory is L3/L4/L5 unless an explicit L2 ablation enables it.",
            "- L4 and L5 are separated: L4 is function-centered; L5 is task/mini-task-centered.",
            "- Retrieval preview uses task signature, app/tool-family overlap, operation overlap, text similarity, level priority, and same-scenario exclusion.",
            "- The current 10-task set is treated as a development sanity check, not a held-out generalization result.",
        ]
    )
    revision_lines = [
        "# Revision Plan",
        "",
        "Quality status: " + ("acceptable" if not hard_failures else "needs revision"),
        "",
    ]
    if hard_failures or warnings:
        revision_lines.append("Recommended next revisions:")
        for item in hard_failures + warnings[:8]:
            revision_lines.append(f"- {item}")
    else:
        revision_lines.append("No immediate revision required for cycle_1.")
    return metrics, "\n".join(report_lines) + "\n", "\n".join(revision_lines) + "\n"


def build_manifest(output_dir: Path, run_roots: list[str], commands: list[str], claude_enabled: bool) -> dict[str, Any]:
    return {
        "created_at": now_iso(),
        "pipeline": "hierarchical_memory_L1_L2_L3_L4_L5",
        "run_roots": run_roots,
        "external_api_calls": {
            "claude_refiner_enabled": claude_enabled,
            "note": "Deterministic pipeline does not call external APIs unless ENABLE_CLAUDE_MEMORY_REFINER=1.",
        },
        "script_module_paths": {
            "module": "src/rtm_gaia2/hierarchical_memory.py",
            "script": "scripts/26_build_hierarchical_memory.py",
            "prompt_templates": [
                "prompts/hierarchical_memory_extraction.md",
                "prompts/hierarchical_memory_injection.md",
                "prompts/hierarchical_memory_quality.md",
            ],
        },
        "output_paths": {
            "root": str(output_dir),
            "cycle_1": str(output_dir / "cycle_1"),
            "active_runtime_memory": str(output_dir / "active_runtime_memory.jsonl"),
            "pending_l1": str(output_dir / "pending_l1_buffer.jsonl"),
            "l4_cards": str(output_dir / "l4_function_cards.jsonl"),
            "l5_playbooks": str(output_dir / "l5_task_cluster_playbooks.jsonl"),
        },
        "required_env_vars": [
            "ARE_ROOT",
            "ANTHROPIC_API_KEY for Claude model runs and optional refiner",
            "CLAUDE_MEMORY_MODEL only if ENABLE_CLAUDE_MEMORY_REFINER=1",
            "ENABLE_CLAUDE_MEMORY_REFINER=1 to allow bounded Claude memory refinement",
        ],
        "commands_executed": commands,
    }
