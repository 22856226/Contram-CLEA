#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from function_memory_utils import (
    estimated_tokens,
    read_json,
    read_jsonl,
    result_status,
    stable_hash,
    stable_id,
    trajectory_steps,
    utc_now,
    write_json,
    write_jsonl,
)


def agent_trajectory_steps(record: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        step
        for step in trajectory_steps(record)
        if isinstance(step, dict) and step.get("tool") and step.get("is_agent_observed_action") is not False
    ]


def environment_trajectory_steps(record: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        step
        for step in trajectory_steps(record)
        if isinstance(step, dict) and step.get("tool") and step.get("is_environment_event") is True
    ]


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple) or isinstance(value, set):
        return list(value)
    return [value]


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


FORBIDDEN_RUNTIME_KEYS = {
    "evidence_refs",
    "evidence_ref",
    "evidence_map",
    "evidence_maps",
    "raw_llm_output",
    "raw_output",
    "llm_output",
    "prompt_rendered",
    "rendered_prompt",
    "debug",
    "debug_artifacts",
    "trajectory_id",
    "trajectory_ids",
    "source_trajectory_id",
    "global_step_id",
    "source_event_index",
    "scenario_id",
    "scenario_ids",
    "model",
    "models",
    "model_name",
    "model_names",
    "judge_feedback",
    "judge_feedback_for_llm",
    "failure_reason_raw",
    "raw_failure_reason",
    "raw_failure_reasons",
}
RUNTIME_SKILL_ALLOWED_KEYS = {
    "card_id",
    "title",
    "applies_when",
    "solves",
    "tags",
    "skill",
    "evidence",
    "functions_used",
    # Optional Time-variant scope used by pinned runtime slots.
    "scope",
}
VALID_MEMORY_TYPES = {"skill", "workflow", "principle"}
VALID_STATUSES = {"active", "candidate", "needs_review", "deprecated"}
VALID_CONFIDENCE = {"low", "medium", "high"}
VALID_RUNTIME_POLICIES = {"default_retrieval", "exact_match_only", "state_triggered_only", "review_only", "disabled"}
VALID_RISK_LEVELS = {"low", "medium", "high"}
VALID_SPECIFICITY = {"narrow", "moderate", "broad"}
VALID_CONTRAST_SIGNALS = {
    "mixed_success_failure",
    "all_success_efficiency_gap",
    "self_recovery",
    "all_failed_diagnostic",
    "all_success_similar",
    "unknown",
}
VALID_ACTIVATION_MODES = {"default", "exact_trigger", "state_triggered", "pre_write", "review_only", "disabled"}
VALID_STATE_TRIGGERS = {
    "empty_result",
    "ambiguous_lookup",
    "null_lookup",
    "repeated_equivalent_call",
    "pagination_incomplete",
    "write_intent_detected",
    "write_target_unresolved",
    "date_window_ambiguous",
    "finalization_ready",
    "notification_received",
    "deadline_elapsed",
    "pending_obligation_open",
    "dependent_write_missing",
    "premature_finalization_risk",
}
MAX_APPLICABILITY_ITEMS = 8
VALID_GRAPH_RELATIONS = {"requires", "produces", "blocks", "repairs", "finalizes", "refines"}
VALID_CASE_TYPES = {
    "mixed_success_failure",
    "all_success_efficiency_gap",
    "self_recovery",
    "all_failed",
    "all_success_similar",
    "unclear",
    "unknown",
}
CASE_SUPPORT_KEYS = (
    "mixed_success_failure",
    "all_success_efficiency_gap",
    "self_recovery",
    "all_failed",
    "all_success_similar",
)
MAX_RUNTIME_LIST_ITEMS = 3
MAX_VERIFIER_FEEDBACK_ITEMS = 3
MAX_RESPONSE_EXAMPLES = 2
MAX_RESPONSE_CONTRACT_ITEMS = 4
MAX_EXAMPLE_FUNCTIONS = 8
MAX_PREREQUISITE_FAMILIES = 8
MAX_DIRECT_WRITE_FUNCTIONS = 8
MAX_RETRIEVAL_TAG_ITEMS = 8
RETRIEVAL_TAG_FIELDS = ("general", "operation", "state", "task")
SKILL_FUNCTION_ROLE_FIELDS = (
    "verification_reads",
    "candidate_building_reads",
    "state_monitoring_reads",
    "required_downstream_writes",
    "suspicious_or_failed_writes",
    "finalization_tools",
)
FUNCTION_ROLE_ALIASES = {
    "evidence_read": "verification_reads",
    "verification_read": "verification_reads",
    "verify_read": "verification_reads",
    "lookup_read": "verification_reads",
    "candidate_read": "candidate_building_reads",
    "candidate_building_read": "candidate_building_reads",
    "search_read": "candidate_building_reads",
    "monitoring_read": "state_monitoring_reads",
    "state_monitoring_read": "state_monitoring_reads",
    "state_monitor": "state_monitoring_reads",
    "polling_read": "state_monitoring_reads",
    "required_write": "required_downstream_writes",
    "write_action": "required_downstream_writes",
    "downstream_write": "required_downstream_writes",
    "failed_or_suspicious_write": "suspicious_or_failed_writes",
    "suspicious_or_failed_write": "suspicious_or_failed_writes",
    "failed_write": "suspicious_or_failed_writes",
    "suspicious_write": "suspicious_or_failed_writes",
    "finalization": "finalization_tools",
    "finalize": "finalization_tools",
    "final_tool": "finalization_tools",
}
SKILL_REASONING_FIELDS = (
    "failure_analysis",
    "correct_reasoning_flow",
    "preconditions_before_write",
    "finalization_conditions",
    "state_transition_rules",
    "monitoring_bounds",
)
OBLIGATION_LIFECYCLE_FIELDS = (
    "open_when",
    "update_when",
    "close_when",
    "do_not_finalize_until",
)
VALID_PATCH_OPS = {
    "ADD_CARD",
    "PATCH_CARD",
    "MERGE_CARD",
    "NARROW_TRIGGER",
    "ADD_RELATION",
    "PROMOTE_ABSTRACT",
    "MARK_NEEDS_REVIEW",
    "DEPRECATE",
    "NOOP",
}
PLACEHOLDER_RE = re.compile(r"<[A-Z][A-Z0-9_]*>")
APP_FUNCTION_RE = re.compile(r"\b[A-Z][A-Za-z0-9_]*\.[A-Za-z0-9_]+\b")
HASH_OR_DYNAMIC_KEY_RE = re.compile(r"\b(?:[a-f0-9]{16,64}|[A-Za-z0-9_-]{24,})\b", re.IGNORECASE)
TITLE_STOPWORDS = {
    "a",
    "an",
    "and",
    "app",
    "before",
    "for",
    "from",
    "in",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}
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


def compact_text(value: Any, limit: int = 500) -> str:
    text = " ".join(str(value or "").split())
    text = HASH_OR_DYNAMIC_KEY_RE.sub("<DYNAMIC_KEY>", text)
    text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "<EMAIL>", text)
    text = re.sub(
        r"\b\d{1,6}\s+[A-Za-z0-9 .'-]+?,\s*[A-Za-z .'-]+,\s*[A-Z]{2}\s*\d{5}(?:-\d{4})?\b",
        "<ADDRESS>",
        text,
    )
    protected: list[str] = []

    def protect(match: re.Match[str]) -> str:
        protected.append(match.group(0))
        return f"__RTM_TIME_PROTECT_{len(protected) - 1:04d}__"

    text = re.sub(r"\b20\d{2}-\d{1,2}-\d{1,2}[ T]\d{1,2}:\d{2}(?::\d{2})?\b", protect, text)
    text = re.sub(r"\b20\d{2}-\d{1,2}-\d{1,2}\b", protect, text)
    text = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AP]M)?\b", protect, text, flags=re.IGNORECASE)
    text = re.sub(r"\b[a-f0-9]{8}-[a-f0-9-]{8,}\b", "<ID>", text, flags=re.IGNORECASE)
    text = re.sub(r"\b\d{8,}\b", "<ID>", text)
    text = re.sub(r"\+?\d[\d\s().-]{6,}\d", "<PHONE>", text)
    for idx, original in enumerate(protected):
        text = text.replace(f"__RTM_TIME_PROTECT_{idx:04d}__", original)
    if len(text) <= limit:
        return text
    clipped = text[:limit].rstrip()
    if limit <= 20:
        return clipped
    if limit < len(text) and clipped and text[limit - 1].isalnum() and text[limit].isalnum():
        cut_points = [
            clipped.rfind(" "),
            clipped.rfind(". "),
            clipped.rfind("; "),
            clipped.rfind(", "),
            clipped.rfind(": "),
        ]
        cut = max(cut_points)
        if cut >= max(20, int(limit * 0.65)):
            clipped = clipped[:cut].rstrip(" ,;:")
    return clipped


def compact_value(value: Any, *, max_str: int = 180, max_items: int = 8) -> Any:
    if isinstance(value, dict):
        return {str(k): compact_value(v, max_str=max_str, max_items=max_items) for k, v in list(value.items())[:20]}
    if isinstance(value, list):
        return [compact_value(v, max_str=max_str, max_items=max_items) for v in value[:max_items]]
    if isinstance(value, str):
        return compact_text(value, limit=max_str)
    return value


def task_text_for(record: dict[str, Any]) -> str:
    task = record.get("task") if isinstance(record.get("task"), dict) else {}
    return (
        task.get("task_for_learning_text")
        or task.get("task_for_learning_deidentified")
        or task.get("resolved_user_request_for_llm")
        or task.get("resolved_user_request_deidentified")
        or task.get("initial_user_message_deidentified")
        or compact_text(record.get("task_text") or "", limit=1200)
    )


def derived_outcome(record: dict[str, Any]) -> str:
    evaluation = record.get("evaluation") if isinstance(record.get("evaluation"), dict) else {}
    if evaluation.get("success") is True:
        return "pass"
    if evaluation.get("success") is False:
        return "fail"
    derived = evaluation.get("derived") if isinstance(evaluation.get("derived"), dict) else {}
    return str(derived.get("outcome") or "unknown")


def failure_feedback_for_llm(record: dict[str, Any], limit: int = 700) -> str:
    evaluation = record.get("evaluation") if isinstance(record.get("evaluation"), dict) else {}
    reasons = evaluation.get("raw_failure_reasons") or evaluation.get("failure_reasons_deidentified") or []
    if not reasons:
        daemon = evaluation.get("daemon_judgment") if isinstance(evaluation.get("daemon_judgment"), dict) else {}
        if daemon.get("failure_reason_raw"):
            reasons = [daemon.get("failure_reason_raw")]
        elif daemon.get("failure_reason_deidentified"):
            reasons = [daemon.get("failure_reason_deidentified")]
    if not reasons:
        return ""
    return compact_text(" | ".join(str(x) for x in reasons), limit=limit)


def tool_family(tool: str) -> str:
    return str(tool).split(".", 1)[0] if "." in str(tool) else str(tool)


def call_bucket(count: int) -> str:
    if count <= 1:
        return "single"
    if count <= 3:
        return "few"
    return "many"


def tool_count_bucket(count: int) -> str:
    if count <= 8:
        return "short"
    if count <= 30:
        return "medium"
    return "long"


def compact_result_summary(step: dict[str, Any], limit: int = 260) -> dict[str, Any]:
    result = step.get("result") if isinstance(step.get("result"), dict) else {}
    schema = result.get("schema_signature") if isinstance(result.get("schema_signature"), dict) else {}

    def is_dynamic_key(value: Any) -> bool:
        text = str(value or "")
        if text in {"<RECORD_ID>", "<DYNAMIC_KEY>", "$.<RECORD_ID>", "$.<DYNAMIC_KEY>"}:
            return True
        return bool(HASH_OR_DYNAMIC_KEY_RE.fullmatch(text.strip("$.[]")))

    def normalize_path(value: Any) -> str:
        text = str(value or "")
        text = HASH_OR_DYNAMIC_KEY_RE.sub("<DYNAMIC_KEY>", text)
        text = text.replace("$[]", "items[]").replace("$", "records")
        return text

    object_fields = []
    top_keys = schema.get("top_level_keys_template")
    if isinstance(top_keys, list):
        object_fields = [str(x) for x in top_keys if not is_dynamic_key(x)][:16]
    elif isinstance(top_keys, str):
        object_fields = [] if is_dynamic_key(top_keys) else [top_keys]
    record_collections = []
    record_maps = []
    nested_lists = []
    key_result_hints: list[str] = []
    dynamic_key_map_present = any(is_dynamic_key(x) for x in (top_keys if isinstance(top_keys, list) else [top_keys] if top_keys else []))
    for coll in schema.get("collections") or []:
        if isinstance(coll, dict):
            path = normalize_path(coll.get("path_template") or "")
            fields = [str(x) for x in (coll.get("fields") or [])[:12] if str(x).strip()]
            lower_path = path.lower()
            if not fields:
                if "attendee" in lower_path:
                    if "nested attendees list present" not in key_result_hints:
                        key_result_hints.append("nested attendees list present")
                elif any(name in lower_path for name in ("range", "total", "count", "status")):
                    hint = f"{lower_path.strip('$.[]') or 'metadata'} metadata present"
                    if hint not in key_result_hints:
                        key_result_hints.append(hint)
                continue
            row = {
                "path": path,
                "fields": fields,
            }
            if "<dynamic_key>" in lower_path or "<record_id>" in lower_path:
                record_maps.append({"path": path, "fields": fields[:8], "hint": "dynamic-key record map"})
                dynamic_key_map_present = True
            else:
                record_collections.append(row)
            if path.count("[]") > 1:
                nested_lists.append({"path": row["path"], "hint": "nested list present"})
    metadata = []
    for scalar in schema.get("scalars") or []:
        if isinstance(scalar, dict):
            raw_path = str(scalar.get("path_template") or "")
            path = normalize_path(raw_path)
            item = {"path": path, "kind": scalar.get("kind")}
            if (
                "metadata" in path.lower()
                or raw_path.startswith("$.meta")
                or path.lower().strip("$.").strip("records.") in {"range", "total", "count", "status"}
            ):
                metadata.append(item)
            elif re.search(r"\.\*|\{\}|<DYNAMIC_KEY>|<RECORD_ID>", path):
                record_maps.append(item)
                dynamic_key_map_present = True
    status = result_status(result)
    summary_text = compact_text(result.get("summary") or "", limit=limit)
    kind = result.get("kind") or schema.get("kind") or "unknown"
    result_summary_for_skill = summary_text
    if status in {"empty_collection", "empty_dict"}:
        result_summary_for_skill = f"returned empty {kind}"
    elif status == "error":
        result_summary_for_skill = "returned an error or invalid result"
    elif record_collections:
        first = record_collections[0]
        fields_text = "/".join(str(x) for x in first.get("fields", [])[:5])
        result_summary_for_skill = compact_text(f"returned {kind} records with {fields_text} fields", limit=limit)
    elif dynamic_key_map_present or record_maps:
        result_summary_for_skill = "returned dynamic-key record map"
    elif key_result_hints:
        result_summary_for_skill = compact_text("; ".join(key_result_hints), limit=limit)
    elif status == "ok_null":
        result_summary_for_skill = "write call returned ok/null"
    return {
        "status": status,
        "kind": kind,
        "summary": summary_text,
        "result_summary_for_skill": result_summary_for_skill,
        "key_result_hints": key_result_hints[:4],
        "result_schema": {
            "object_fields": object_fields[:16],
            "record_collections": record_collections[:4],
            "record_maps": record_maps[:4],
            "metadata": metadata[:8],
            "nested_lists": nested_lists[:4],
        },
    }


def normalize_title(value: Any) -> str:
    text = str(value or "").strip()
    if text.startswith("skill::") and not re.match(r"^skill::skill_[a-f0-9]{12}$", text):
        text = text[len("skill::") :]
    text = re.sub(r"[_-]+", " ", text.lower())
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def build_title_id_map(cards: Iterable[dict[str, Any]]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for card in cards:
        card_id = str(card.get("card_id") or "")
        title_key = normalize_title(card.get("title"))
        if card_id and title_key and title_key not in mapping:
            mapping[title_key] = card_id
    return mapping


def title_token_set(value: Any) -> set[str]:
    return {tok for tok in normalize_title(value).split() if len(tok) >= 3 and tok not in TITLE_STOPWORDS}


def function_set(value: Any) -> set[str]:
    if isinstance(value, dict):
        values = (
            list(value.get("related_functions") or [])
            + list(value.get("example_functions") or [])
            + list(value.get("direct_write_functions") or [])
            + list(value.get("functions") or [])
        )
    else:
        values = value or []
    if isinstance(values, str):
        values = [values]
    return {str(x) for x in values if "." in str(x)}


def new_skill_card_id(patch: dict[str, Any], task_index: int, ordinal: int, existing_ids: set[str]) -> str:
    base = f"skill::{stable_id('skill', 'add_card', task_index, ordinal, stable_hash(patch))}"
    if base not in existing_ids:
        return base
    suffix = 1
    while True:
        candidate = f"skill::{stable_id('skill', 'add_card', task_index, ordinal, stable_hash(patch), suffix)}"
        if candidate not in existing_ids:
            return candidate
        suffix += 1


def resolve_skill_refs(
    refs: Iterable[Any],
    *,
    known_card_ids: set[str],
    title_to_card_id: dict[str, str],
    self_card_id: str | None = None,
) -> tuple[list[str], list[str]]:
    resolved: list[str] = []
    unresolved: list[str] = []
    seen: set[str] = set()
    for ref in refs or []:
        raw = str(ref or "").strip()
        if not raw:
            continue
        card_id = raw if raw in known_card_ids else title_to_card_id.get(normalize_title(raw))
        if not card_id:
            unresolved.append(raw)
            continue
        if self_card_id and card_id == self_card_id:
            continue
        if card_id not in seen:
            seen.add(card_id)
            resolved.append(card_id)
    return resolved, unresolved


def raw_merge_unique(existing: Iterable[str], incoming: Iterable[str], limit: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in list(existing or []) + list(incoming or []):
        text = str(item or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
        if len(out) >= limit:
            break
    return out


def case_support_default() -> dict[str, int]:
    return {key: 0 for key in CASE_SUPPORT_KEYS}


def normalized_case_type(value: Any) -> str:
    text = str(value or "unknown").strip()
    return text if text in VALID_CASE_TYPES else "unknown"


def merge_case_support(existing: dict[str, Any] | None, case_type: str | None) -> dict[str, int]:
    support = case_support_default()
    if isinstance(existing, dict):
        for key in CASE_SUPPORT_KEYS:
            try:
                support[key] = int(existing.get(key) or 0)
            except Exception:
                support[key] = 0
    case = normalized_case_type(case_type)
    if case in support:
        support[case] += 1
    return support


def list_from_fields(card: dict[str, Any], *field_names: str, limit: int = MAX_RUNTIME_LIST_ITEMS) -> list[str]:
    values: list[str] = []
    for field_name in field_names:
        raw = card.get(field_name)
        if isinstance(raw, str):
            raw_values = [raw]
        else:
            raw_values = raw or []
        values.extend(str(x) for x in raw_values if str(x).strip())
    return merge_unique([], values, limit)


def normalize_response_examples(value: Any) -> dict[str, Any]:
    """Compact pass/fail wording examples for runtime-safe skill cards."""

    if not isinstance(value, dict):
        return {}
    passed: list[str] = []
    for item in value.get("passed") or value.get("passed_agent_final_messages") or []:
        text = compact_text(item, limit=420)
        if text and text not in passed:
            passed.append(text)
        if len(passed) >= MAX_RESPONSE_EXAMPLES:
            break

    failed: list[dict[str, Any]] = []
    for item in value.get("failed") or value.get("failed_agent_final_messages") or []:
        if isinstance(item, dict):
            message = item.get("message") or item.get("content") or item.get("text")
            feedback = item.get("verifier_feedback") or item.get("feedback") or []
        else:
            message = item
            feedback = []
        message_text = compact_text(message, limit=420)
        if not message_text:
            continue
        row: dict[str, Any] = {"message": message_text}
        feedback_values = feedback if isinstance(feedback, list) else [feedback]
        feedback_items = [compact_text(x, limit=220) for x in feedback_values if str(x or "").strip()]
        if feedback_items:
            row["verifier_feedback"] = feedback_items[:MAX_RESPONSE_EXAMPLES]
        if row not in failed:
            failed.append(row)
        if len(failed) >= MAX_RESPONSE_EXAMPLES:
            break

    notes: list[str] = []
    for item in value.get("notes") or value.get("lessons") or []:
        text = compact_text(item, limit=220)
        if text and text not in notes:
            notes.append(text)
        if len(notes) >= MAX_RESPONSE_EXAMPLES:
            break

    out: dict[str, Any] = {}
    if passed:
        out["passed"] = passed
    if failed:
        out["failed"] = failed
    if notes:
        out["notes"] = notes
    return out


def merge_response_examples(base: Any, incoming: Any) -> dict[str, Any]:
    base_norm = normalize_response_examples(base)
    inc_norm = normalize_response_examples(incoming)
    out: dict[str, Any] = {}
    passed = merge_unique(base_norm.get("passed") or [], inc_norm.get("passed") or [], MAX_RESPONSE_EXAMPLES)
    if passed:
        out["passed"] = passed
    failed = list(base_norm.get("failed") or [])
    for item in inc_norm.get("failed") or []:
        if item not in failed:
            failed.append(item)
        if len(failed) >= MAX_RESPONSE_EXAMPLES:
            break
    if failed:
        out["failed"] = failed[:MAX_RESPONSE_EXAMPLES]
    notes = merge_unique(base_norm.get("notes") or [], inc_norm.get("notes") or [], MAX_RESPONSE_EXAMPLES)
    if notes:
        out["notes"] = notes
    return out


VALID_RESPONSE_CONTRACT_APPLIES_TO = {"final_user_update", "outbound_message", "clarification"}


def _contract_list_from_fields(value: dict[str, Any], *field_names: str, limit: int = MAX_RESPONSE_CONTRACT_ITEMS, text_limit: int = 180) -> list[str]:
    items: list[str] = []
    for field_name in field_names:
        raw = value.get(field_name)
        if isinstance(raw, str):
            raw_values = [raw]
        else:
            raw_values = raw or []
        for item in raw_values:
            if isinstance(item, dict):
                item = item.get("message") or item.get("text") or item.get("content") or item.get("value")
            text = compact_text(item, limit=text_limit)
            if text and text.lower() not in {x.lower() for x in items}:
                items.append(text)
            if len(items) >= limit:
                return items
    return items


def normalize_response_contract(value: Any) -> dict[str, Any]:
    """Normalize compact response/write wording contracts for runtime skill cards."""

    if not isinstance(value, dict):
        return {}
    applies_to_raw = value.get("applies_to") or value.get("kind") or value.get("write_family") or ""
    applies_to = str(applies_to_raw or "").strip()
    if applies_to not in VALID_RESPONSE_CONTRACT_APPLIES_TO:
        lowered = applies_to.lower()
        if "clarif" in lowered or "ambiguous" in lowered:
            applies_to = "clarification"
        elif "outbound" in lowered or "message" in lowered or "email" in lowered:
            applies_to = "outbound_message"
        elif "final" in lowered or "user" in lowered or "reply" in lowered:
            applies_to = "final_user_update"
        else:
            applies_to = ""

    out: dict[str, Any] = {}
    if applies_to:
        out["applies_to"] = applies_to
    applies_when = compact_text(value.get("applies_when") or value.get("when") or "", limit=180)
    if applies_when:
        out["applies_when"] = applies_when
    good = _contract_list_from_fields(
        value,
        "good_shape_examples",
        "good_examples",
        "passed",
        "passed_agent_final_messages",
        limit=MAX_RESPONSE_EXAMPLES,
        text_limit=360,
    )
    bad = _contract_list_from_fields(
        value,
        "bad_shape_examples",
        "bad_examples",
        "failed",
        "failed_agent_final_messages",
        limit=MAX_RESPONSE_EXAMPLES,
        text_limit=360,
    )
    required = _contract_list_from_fields(
        value,
        "required_content",
        "required_shape",
        "required_shapes",
        "required_slots",
        "required_semantic_slots",
        "must_include",
        "preserve",
        "matched_write_summary",
        "required",
        limit=MAX_RESPONSE_CONTRACT_ITEMS,
        text_limit=140,
    )
    avoid = _contract_list_from_fields(
        value,
        "avoid_content",
        "forbidden_shape",
        "forbidden_shapes",
        "must_not_include",
        "must_not_claim_or_do",
        "avoid",
        "must_not_do",
        "unmatched_write_summary",
        limit=MAX_RESPONSE_CONTRACT_ITEMS,
        text_limit=140,
    )
    feedback = _contract_list_from_fields(
        value,
        "verifier_feedback_seen",
        "observed_feedback",
        "verifier_feedback",
        "feedback",
        limit=MAX_VERIFIER_FEEDBACK_ITEMS,
        text_limit=180,
    )
    if good:
        out["good_shape_examples"] = good
    if bad:
        out["bad_shape_examples"] = bad
    if required:
        out["required_content"] = required
    if avoid:
        out["avoid_content"] = avoid
    if feedback:
        out["verifier_feedback_seen"] = feedback
    return out


def merge_response_contract(base: Any, incoming: Any) -> dict[str, Any]:
    base_norm = normalize_response_contract(base)
    inc_norm = normalize_response_contract(incoming)
    out: dict[str, Any] = {}
    applies_to = base_norm.get("applies_to") or inc_norm.get("applies_to")
    if applies_to:
        out["applies_to"] = applies_to
    applies_when = inc_norm.get("applies_when") or base_norm.get("applies_when")
    if applies_when:
        out["applies_when"] = applies_when
    for field_name, limit in (
        ("good_shape_examples", MAX_RESPONSE_EXAMPLES),
        ("bad_shape_examples", MAX_RESPONSE_EXAMPLES),
        ("required_content", MAX_RESPONSE_CONTRACT_ITEMS),
        ("avoid_content", MAX_RESPONSE_CONTRACT_ITEMS),
        ("verifier_feedback_seen", MAX_VERIFIER_FEEDBACK_ITEMS),
    ):
        values = merge_unique(base_norm.get(field_name) or [], inc_norm.get(field_name) or [], limit)
        if values:
            out[field_name] = values
    return out


def response_contract_sentence(contract: Any) -> str:
    data = normalize_response_contract(contract)
    if not data:
        return ""
    parts: list[str] = []
    if data.get("applies_to"):
        parts.append(f"applies to {data['applies_to'].replace('_', ' ')}")
    if data.get("applies_when"):
        parts.append("when " + data["applies_when"])
    if data.get("required_content"):
        parts.append("include " + ", ".join(data["required_content"][:3]))
    if data.get("avoid_content"):
        parts.append("avoid " + ", ".join(data["avoid_content"][:2]))
    if data.get("good_shape_examples"):
        parts.append("good shape: " + compact_text(data["good_shape_examples"][0], limit=110))
    if data.get("bad_shape_examples"):
        parts.append("bad shape: " + compact_text(data["bad_shape_examples"][0], limit=90))
    return compact_text("; ".join(parts), limit=320)


def _raw_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple) or isinstance(value, set):
        return list(value)
    return [value]


def _compact_list(value: Any, *, limit: int = MAX_APPLICABILITY_ITEMS, text_limit: int = 80) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in _raw_list(value):
        text = compact_text(item, limit=text_limit).strip()
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
        if len(out) >= limit:
            break
    return out


def normalize_retrieval_tags(value: Any) -> dict[str, list[str]]:
    """Normalize Reflector-proposed retrieval tags.

    Tags are retrieval-only metadata. They are allowed to be more explicit than
    runtime memory, but they should stay short, non-private, and grouped so
    Python can use them for deterministic BM25/tag matching.
    """

    if isinstance(value, str) or isinstance(value, list):
        general = _compact_list(value if isinstance(value, list) else [value], limit=MAX_RETRIEVAL_TAG_ITEMS, text_limit=64)
        cleaned_general = []
        for item in general:
            tag = re.sub(r"[^a-z0-9_]+", "_", item.strip().lower()).strip("_")
            if tag:
                cleaned_general.append(tag)
        return {"general": raw_merge_unique([], cleaned_general, MAX_RETRIEVAL_TAG_ITEMS)} if cleaned_general else {}
    if not isinstance(value, dict):
        return {}
    out: dict[str, list[str]] = {}
    for field in RETRIEVAL_TAG_FIELDS:
        items = _compact_list(value.get(field), limit=MAX_RETRIEVAL_TAG_ITEMS, text_limit=64)
        cleaned = []
        for item in items:
            tag = re.sub(r"[^a-z0-9_]+", "_", item.strip().lower()).strip("_")
            if tag:
                cleaned.append(tag)
        if cleaned:
            out[field] = raw_merge_unique([], cleaned, MAX_RETRIEVAL_TAG_ITEMS)
    known = set(RETRIEVAL_TAG_FIELDS)
    extra_values = []
    for key, raw in value.items():
        if str(key) in known:
            continue
        if isinstance(raw, list):
            extra_values.extend(raw)
        elif isinstance(raw, str):
            extra_values.append(raw)
    if extra_values:
        out["general"] = raw_merge_unique(out.get("general") or [], normalize_retrieval_tags(extra_values).get("general") or [], MAX_RETRIEVAL_TAG_ITEMS)
    return out


def flatten_retrieval_tags(value: Any) -> list[str]:
    tags = normalize_retrieval_tags(value)
    out: list[str] = []
    for field in RETRIEVAL_TAG_FIELDS:
        out.extend(tags.get(field) or [])
    return raw_merge_unique([], out, MAX_RETRIEVAL_TAG_ITEMS * len(RETRIEVAL_TAG_FIELDS))


def merge_retrieval_tags(existing: Any, incoming: Any) -> dict[str, list[str]]:
    base = normalize_retrieval_tags(existing)
    inc = normalize_retrieval_tags(incoming)
    out: dict[str, list[str]] = {}
    for field in RETRIEVAL_TAG_FIELDS:
        merged = raw_merge_unique(base.get(field) or [], inc.get(field) or [], MAX_RETRIEVAL_TAG_ITEMS)
        if merged:
            out[field] = merged
    return out


def _runtime_policy_to_activation_mode(policy: Any) -> str:
    text = str(policy or "").strip()
    if text == "default_retrieval":
        return "default"
    if text == "exact_match_only":
        return "exact_trigger"
    if text == "state_triggered_only":
        return "state_triggered"
    if text == "review_only":
        return "review_only"
    if text == "disabled":
        return "disabled"
    return "exact_trigger"


def normalize_applicability(card: dict[str, Any]) -> dict[str, Any]:
    raw = card.get("applicability") if isinstance(card.get("applicability"), dict) else {}
    has_explicit_fields = bool(raw) or any(
        card.get(key)
        for key in (
            "activation_mode",
            "task_category",
            "task_categories",
            "required_apps",
            "required_operations",
            "state_triggers",
            "must_match_any",
            "must_match_all",
            "must_not_match_any",
        )
    )
    if not has_explicit_fields:
        return {}
    activation_mode = str(
        raw.get("activation_mode")
        or raw.get("mode")
        or card.get("activation_mode")
        or _runtime_policy_to_activation_mode(card.get("runtime_policy"))
    )
    if activation_mode not in VALID_ACTIVATION_MODES:
        activation_mode = _runtime_policy_to_activation_mode(card.get("runtime_policy"))
    status = str(card.get("status") or "")
    runtime_policy = str(card.get("runtime_policy") or "")
    if (
        status == "active"
        and runtime_policy not in {"review_only", "disabled"}
        and activation_mode in {"review_only", "disabled"}
    ):
        activation_mode = _runtime_policy_to_activation_mode(runtime_policy)
    lifecycle = card.get("obligation_lifecycle") if isinstance(card.get("obligation_lifecycle"), dict) else {}
    has_task_start_contract = bool(
        card.get("state_transition_rules")
        or card.get("monitoring_bounds")
        or any(lifecycle.get(field) for field in OBLIGATION_LIFECYCLE_FIELDS)
    )
    if runtime_policy == "exact_match_only" and activation_mode == "state_triggered" and has_task_start_contract:
        activation_mode = "exact_trigger"
    try:
        min_similarity = float(raw.get("min_similarity", card.get("min_similarity", 0.0)) or 0.0)
    except Exception:
        min_similarity = 0.0
    min_similarity = max(0.0, min(1.0, min_similarity))
    task_category = (
        raw.get("task_category")
        or raw.get("task_categories")
        or card.get("task_category")
        or card.get("task_categories")
        or []
    )
    state_triggers = _compact_list(
        raw.get("state_triggers") or raw.get("required_state_triggers") or card.get("state_triggers"),
        limit=MAX_APPLICABILITY_ITEMS,
    )
    state_triggers = [x for x in state_triggers if x in VALID_STATE_TRIGGERS]
    return {
        "activation_mode": activation_mode,
        "task_category": _compact_list(task_category, limit=MAX_APPLICABILITY_ITEMS),
        "required_apps": _compact_list(raw.get("required_apps") or card.get("required_apps"), limit=MAX_APPLICABILITY_ITEMS),
        "required_operations": _compact_list(raw.get("required_operations") or card.get("required_operations"), limit=MAX_APPLICABILITY_ITEMS),
        "must_match_any": _compact_list(raw.get("must_match_any"), limit=MAX_APPLICABILITY_ITEMS),
        "must_match_all": _compact_list(raw.get("must_match_all"), limit=MAX_APPLICABILITY_ITEMS),
        "must_not_match_any": _compact_list(raw.get("must_not_match_any"), limit=MAX_APPLICABILITY_ITEMS),
        "state_triggers": state_triggers,
        "min_similarity": min_similarity,
    }


def merge_applicability(existing: dict[str, Any] | None, incoming: dict[str, Any] | None) -> dict[str, Any]:
    base = normalize_applicability({"applicability": existing or {}})
    inc = normalize_applicability({"applicability": incoming or {}})
    if not base and not inc:
        return {}
    if not base:
        base = dict(inc)
    if not inc:
        return base
    if inc.get("activation_mode") and inc.get("activation_mode") != "exact_trigger":
        base["activation_mode"] = inc["activation_mode"]
    for key in (
        "task_category",
        "required_apps",
        "required_operations",
        "must_match_any",
        "must_match_all",
        "must_not_match_any",
        "state_triggers",
    ):
        base[key] = raw_merge_unique(base.get(key) or [], inc.get(key) or [], MAX_APPLICABILITY_ITEMS)
    base["min_similarity"] = max(float(base.get("min_similarity") or 0.0), float(inc.get("min_similarity") or 0.0))
    return base


def normalize_obligation_lifecycle(value: Any) -> dict[str, list[str]]:
    raw = value if isinstance(value, dict) else {}
    out: dict[str, list[str]] = {}
    for field in OBLIGATION_LIFECYCLE_FIELDS:
        out[field] = _compact_list(raw.get(field), limit=MAX_RUNTIME_LIST_ITEMS)
    return out


def merge_obligation_lifecycle(existing: Any, incoming: Any) -> dict[str, list[str]]:
    base = normalize_obligation_lifecycle(existing)
    inc = normalize_obligation_lifecycle(incoming)
    return {
        field: merge_unique(base.get(field) or [], inc.get(field) or [], MAX_RUNTIME_LIST_ITEMS)
        for field in OBLIGATION_LIFECYCLE_FIELDS
    }


FINAL_ACTION_CONTRACT_FIELDS = (
    "when",
    "blocked_action",
    "missing_information",
    "style",
)

WRITE_ACTION_CONTRACT_FIELDS = (
    "when",
    "write_family",
    "completion_rule",
    "blocked_branch_rule",
    "style",
)


def normalize_final_action_contract(value: Any) -> dict[str, Any]:
    """Normalize merge metadata for final clarification/action messages.

    This is intentionally not part of the runtime card schema. It is a compact
    internal/index field that can be projected into do/avoid/recover text.
    """

    raw = value if isinstance(value, dict) else {}
    out: dict[str, Any] = {}
    for field in FINAL_ACTION_CONTRACT_FIELDS:
        text = compact_text(raw.get(field) or "", limit=180)
        if text:
            out[field] = text
    slots = _compact_list(raw.get("required_slots"), limit=6)
    if slots:
        out["required_slots"] = slots
    return out


def merge_final_action_contract(existing: Any, incoming: Any) -> dict[str, Any]:
    base = normalize_final_action_contract(existing)
    inc = normalize_final_action_contract(incoming)
    if not base:
        return inc
    if not inc:
        return base
    merged = dict(base)
    for field in FINAL_ACTION_CONTRACT_FIELDS:
        if inc.get(field) and (not merged.get(field) or len(str(inc[field])) > len(str(merged.get(field) or ""))):
            merged[field] = inc[field]
    merged["required_slots"] = merge_unique(base.get("required_slots") or [], inc.get("required_slots") or [], 6)
    return {k: v for k, v in merged.items() if v}


def normalize_write_action_contract(value: Any) -> dict[str, Any]:
    """Normalize internal metadata for write-action semantic contracts.

    This field is used by memory construction and retrieval. It is projected
    into the compact runtime card; it is not exposed as raw JSON to the agent.
    """

    raw = value if isinstance(value, dict) else {}
    out: dict[str, Any] = {}
    for field in WRITE_ACTION_CONTRACT_FIELDS:
        text = compact_text(raw.get(field) or "", limit=220)
        if text:
            out[field] = text
    for field in ("applies_to_tools", "required_semantic_slots", "must_preserve", "must_not_do"):
        values = _compact_list(raw.get(field), limit=8)
        if values:
            out[field] = values
    return out


def merge_write_action_contract(existing: Any, incoming: Any) -> dict[str, Any]:
    base = normalize_write_action_contract(existing)
    inc = normalize_write_action_contract(incoming)
    if not base:
        return inc
    if not inc:
        return base
    merged = dict(base)
    for field in WRITE_ACTION_CONTRACT_FIELDS:
        if inc.get(field) and (not merged.get(field) or len(str(inc[field])) > len(str(merged.get(field) or ""))):
            merged[field] = inc[field]
    for field in ("applies_to_tools", "required_semantic_slots", "must_preserve", "must_not_do"):
        merged[field] = merge_unique(base.get(field) or [], inc.get(field) or [], 8)
    return {k: v for k, v in merged.items() if v}


def write_action_contract_sentence(contract: Any) -> str:
    data = normalize_write_action_contract(contract)
    if not data:
        return ""
    slots = data.get("required_semantic_slots") or ["recipient/audience", "requested action", "condition", "content/purpose"]
    write_family = data.get("write_family") or "user-facing or state-changing writes"
    return compact_text(
        f"For {write_family}, preserve {', '.join(str(x) for x in slots[:4])}.",
        limit=120,
    )


def final_action_contract_sentence(contract: Any) -> str:
    data = normalize_final_action_contract(contract)
    if not data:
        return ""
    blocked = data.get("blocked_action") or "the blocked action"
    missing = data.get("missing_information") or "the missing information"
    return compact_text(
        f"If blocked, ask the user to clarify {missing} before {blocked}; mention the evidence gap and downstream purpose.",
        limit=220,
    )


def function_family(function_name: str) -> str:
    return str(function_name).split(".", 1)[0] if "." in str(function_name) else str(function_name)


def is_write_function(function_name: str) -> bool:
    name = str(function_name).split(".", 1)[-1].lower()
    return any(hint in name for hint in WRITE_FUNCTION_HINTS)


def all_card_functions(card: dict[str, Any]) -> set[str]:
    fields = (
        "related_functions",
        "functions_used",
        "example_functions",
        "direct_write_functions",
        "observed_functions",
        *SKILL_FUNCTION_ROLE_FIELDS,
    )
    out: set[str] = set()
    for field in fields:
        value = card.get(field)
        if isinstance(value, str):
            value = [value]
        out.update(str(x) for x in (value or []) if "." in str(x))
    plan = card.get("function_role_plan")
    if isinstance(plan, dict):
        for field in SKILL_FUNCTION_ROLE_FIELDS:
            value = plan.get(field)
            if isinstance(value, str):
                value = [value]
            out.update(str(x) for x in (value or []) if "." in str(x))
    role_rows = card.get("function_roles")
    if isinstance(role_rows, list):
        for row in role_rows:
            if isinstance(row, dict):
                tool = row.get("tool") or row.get("function")
                if "." in str(tool):
                    out.add(str(tool))
    role_rows = card.get("function_use")
    if isinstance(role_rows, list):
        for row in role_rows:
            if isinstance(row, dict):
                tool = row.get("tool") or row.get("function")
                if "." in str(tool):
                    out.add(str(tool))
    return out


def split_function_roles(card: dict[str, Any]) -> dict[str, list[str]]:
    plan = card.get("function_role_plan") if isinstance(card.get("function_role_plan"), dict) else {}
    role_rows = card.get("function_roles") if isinstance(card.get("function_roles"), list) else []
    if not role_rows and isinstance(card.get("function_use"), list):
        role_rows = card.get("function_use") or []
    normalized_rows: dict[str, list[str]] = {field: [] for field in SKILL_FUNCTION_ROLE_FIELDS}
    for row in role_rows:
        if not isinstance(row, dict):
            continue
        tool = str(row.get("tool") or row.get("function") or "")
        if "." not in tool:
            continue
        role = str(row.get("role") or "").strip().lower().replace("-", "_").replace(" ", "_")
        field = FUNCTION_ROLE_ALIASES.get(role)
        if field:
            normalized_rows[field].append(tool)

    def role_values(field: str) -> list[str]:
        values: list[str] = []
        for source in (card.get(field), plan.get(field), normalized_rows.get(field)):
            if isinstance(source, str):
                source = [source]
            values.extend(str(x) for x in (source or []) if "." in str(x))
        return raw_merge_unique([], values, MAX_EXAMPLE_FUNCTIONS)

    verification_reads = role_values("verification_reads")
    candidate_reads = role_values("candidate_building_reads")
    monitoring_reads = role_values("state_monitoring_reads")
    required_writes = role_values("required_downstream_writes")
    suspicious_writes = role_values("suspicious_or_failed_writes")
    finalization_tools = role_values("finalization_tools")

    raw_functions = all_card_functions(card)
    explicit_examples = [str(x) for x in (card.get("example_functions") or []) if "." in str(x)]
    explicit_direct = [str(x) for x in (card.get("direct_write_functions") or []) if "." in str(x)]
    explicit_families = [str(x) for x in (card.get("prerequisite_function_families") or []) if str(x).strip()]
    explicit_patterns = [str(x) for x in (card.get("related_function_patterns") or []) if str(x).strip()]

    # Backward compatibility: old cards used direct_write_functions for every write-ish tool.
    # New cards should only treat required/finalization writes as direct side-effect targets.
    if not (required_writes or finalization_tools or suspicious_writes):
        required_writes = raw_merge_unique([], explicit_direct, MAX_DIRECT_WRITE_FUNCTIONS)

    direct = raw_merge_unique([], required_writes + finalization_tools, MAX_DIRECT_WRITE_FUNCTIONS)
    read_functions = raw_merge_unique([], verification_reads + candidate_reads + monitoring_reads, MAX_EXAMPLE_FUNCTIONS)
    read_functions = raw_merge_unique(read_functions, [fn for fn in sorted(raw_functions) if fn not in set(direct + suspicious_writes)], MAX_EXAMPLE_FUNCTIONS)
    families = sorted(set(explicit_families) | {function_family(fn) for fn in read_functions})[:MAX_PREREQUISITE_FAMILIES]
    examples = raw_merge_unique(explicit_examples, read_functions + direct + suspicious_writes + sorted(raw_functions), MAX_EXAMPLE_FUNCTIONS)
    domains = sorted({function_family(fn) for fn in raw_functions})
    patterns = list(explicit_patterns)
    if len(raw_functions) > MAX_EXAMPLE_FUNCTIONS or len(domains) > 3:
        patterns = raw_merge_unique(patterns, [f"{domain}.*" for domain in domains], 8)
    runtime_related = [] if len(raw_functions) > MAX_EXAMPLE_FUNCTIONS or len(domains) > 3 else examples[:MAX_EXAMPLE_FUNCTIONS]
    return {
        "related_functions": runtime_related,
        "example_functions": examples[:MAX_EXAMPLE_FUNCTIONS],
        "direct_write_functions": direct,
        "prerequisite_function_families": families,
        "related_function_patterns": patterns[:8],
        "verification_reads": verification_reads,
        "candidate_building_reads": candidate_reads,
        "state_monitoring_reads": monitoring_reads,
        "required_downstream_writes": required_writes,
        "suspicious_or_failed_writes": suspicious_writes,
        "finalization_tools": finalization_tools,
    }


def card_domains(card: dict[str, Any]) -> set[str]:
    domains: set[str] = set()
    for fn in all_card_functions(card):
        text = str(fn)
        if "." in text:
            domains.add(text.split(".", 1)[0])
    for family in card.get("prerequisite_function_families") or []:
        if str(family).strip():
            domains.add(str(family).strip())
    return domains


def support_level_for(meta_row: dict[str, Any], card: dict[str, Any] | None = None) -> str:
    source_count = len({str(x) for x in (meta_row.get("source_hashes") or []) if str(x).strip()})
    domains = card_domains(card or {}) | card_domains(meta_row or {})
    if source_count >= 5 or (source_count >= 3 and len(domains) >= 2):
        return "broad"
    if source_count >= 2:
        return "repeated"
    return "single"


def all_failed_case_only(meta_row: dict[str, Any] | None) -> bool:
    support = meta_row.get("case_support") if isinstance(meta_row, dict) else {}
    if not isinstance(support, dict):
        return False
    total = sum(int(support.get(key) or 0) for key in CASE_SUPPORT_KEYS)
    return total > 0 and int(support.get("all_failed") or 0) == total


def infer_contrast_signal(meta_row: dict[str, Any] | None, task_case_type_value: str | None = None) -> str:
    case = normalized_case_type(task_case_type_value)
    if case == "all_failed":
        return "all_failed_diagnostic"
    if case in VALID_CONTRAST_SIGNALS:
        return case
    support = meta_row.get("case_support") if isinstance(meta_row, dict) else {}
    if not isinstance(support, dict):
        return "unknown"
    ranked = sorted(((int(support.get(k) or 0), k) for k in CASE_SUPPORT_KEYS), reverse=True)
    if not ranked or ranked[0][0] <= 0:
        return "unknown"
    return "all_failed_diagnostic" if ranked[0][1] == "all_failed" else ranked[0][1]


def all_failed_safe_wording(card: dict[str, Any]) -> bool:
    """All-failed memories can be active only as avoid/recovery/diagnostic lessons."""
    errors = card.get("common_logic_errors") or []
    recovery = card.get("recovery_actions") or []
    prompt = str(card.get("runtime_prompt_view") or "").lower()
    diagnostic_terms = ("avoid", "recover", "diagnos", "if stuck", "do not", "warning", "check whether")
    has_safe_list = bool(errors or recovery)
    has_safe_prompt = any(term in prompt for term in diagnostic_terms)
    success_only = bool(card.get("success_patterns")) and not has_safe_list and not has_safe_prompt
    return (has_safe_list or has_safe_prompt) and not success_only


def runtime_usable_card(card: dict[str, Any], meta_row: dict[str, Any] | None, contrast_signal: str) -> bool:
    """Whether a card is eligible for runtime retrieval.

    `active` means "may enter retrieval", not "inject by default". Retrieval
    policy and thresholds still decide whether the card is shown for a task.
    """

    if card.get("status") == "deprecated":
        return False
    if not str(card.get("trigger") or "").strip():
        return False
    if not str(card.get("runtime_prompt_view") or "").strip():
        return False
    lifecycle = card.get("obligation_lifecycle") if isinstance(card.get("obligation_lifecycle"), dict) else {}
    has_obligation_guidance = bool(card.get("state_transition_rules") or card.get("monitoring_bounds") or any(lifecycle.get(field) for field in OBLIGATION_LIFECYCLE_FIELDS))
    if not (card.get("success_patterns") or card.get("common_logic_errors") or card.get("recovery_actions") or card.get("efficiency_tips") or has_obligation_guidance):
        return False
    support = support_level_for(meta_row or {}, card)
    if support in {"repeated", "broad"}:
        if all_failed_case_only(meta_row):
            return all_failed_safe_wording(card)
        return True
    return strong_single_runtime_allowed(card, meta_row, contrast_signal)


def infer_specificity(card: dict[str, Any]) -> str:
    functions = all_card_functions(card)
    domains = card_domains(card)
    trigger = str(card.get("trigger") or "")
    if card.get("memory_type") == "principle" or len(domains) > 3 or len(functions) > 8:
        return "broad"
    if len(domains) <= 2 and len(functions) <= 5 and len(trigger) <= 320:
        return "narrow"
    return "moderate"


def infer_risk_level(card: dict[str, Any]) -> str:
    roles = split_function_roles(card)
    direct = raw_merge_unique(
        [],
        roles.get("required_downstream_writes", []) + roles.get("finalization_tools", []) + roles.get("direct_write_functions", []),
        MAX_DIRECT_WRITE_FUNCTIONS,
    )
    if not direct:
        return "low"
    high_hints = ("delete", "remove", "cancel", "purchase", "checkout", "pay", "order", "book", "move", "mv")
    if len(direct) >= 3 or any(any(hint in fn.lower() for hint in high_hints) for fn in direct):
        return "high"
    return "medium"


def strong_single_runtime_allowed(card: dict[str, Any], meta_row: dict[str, Any] | None, contrast_signal: str) -> bool:
    if support_level_for(meta_row or {}, card) != "single":
        return False
    if contrast_signal not in {"mixed_success_failure", "self_recovery", "all_success_efficiency_gap", "all_success_similar", "all_failed_diagnostic"}:
        return False
    specificity = card.get("specificity") if card.get("specificity") in VALID_SPECIFICITY else infer_specificity(card)
    if specificity == "broad":
        return False
    if not str(card.get("trigger") or "").strip():
        return False
    lifecycle = card.get("obligation_lifecycle") if isinstance(card.get("obligation_lifecycle"), dict) else {}
    has_obligation_guidance = bool(card.get("state_transition_rules") or card.get("monitoring_bounds") or any(lifecycle.get(field) for field in OBLIGATION_LIFECYCLE_FIELDS))
    if not (card.get("success_patterns") or card.get("common_logic_errors") or card.get("recovery_actions") or card.get("efficiency_tips") or has_obligation_guidance):
        return False
    if contrast_signal == "all_failed_diagnostic" and not all_failed_safe_wording(card):
        return False
    return True


def choose_runtime_policy(card: dict[str, Any], meta_row: dict[str, Any] | None, *, contrast_signal: str) -> str:
    status = card.get("status")
    if status == "deprecated":
        return "disabled"
    if status == "needs_review":
        return "review_only"
    support = support_level_for(meta_row or {}, card)
    risk = card.get("risk_level") if card.get("risk_level") in VALID_RISK_LEVELS else infer_risk_level(card)
    lifecycle = card.get("obligation_lifecycle") if isinstance(card.get("obligation_lifecycle"), dict) else {}
    has_task_start_contract = bool(
        card.get("state_transition_rules")
        or card.get("monitoring_bounds")
        or any(lifecycle.get(field) for field in OBLIGATION_LIFECYCLE_FIELDS)
    )
    if all_failed_case_only(meta_row):
        if all_failed_safe_wording(card):
            if has_task_start_contract and not card.get("recovery_actions"):
                return "exact_match_only"
            return "state_triggered_only" if risk == "high" else "exact_match_only"
        return "review_only"
    if support in {"repeated", "broad"}:
        if has_task_start_contract and card.get("success_patterns"):
            return "default_retrieval"
        return "state_triggered_only" if risk == "high" and (card.get("recovery_actions") or card.get("common_logic_errors")) else "default_retrieval"
    if strong_single_runtime_allowed(card, meta_row, contrast_signal):
        if has_task_start_contract and card.get("success_patterns"):
            return "exact_match_only"
        if card.get("recovery_actions") or card.get("common_logic_errors"):
            return "state_triggered_only"
        return "exact_match_only"
    return "exact_match_only" if status == "candidate" else "review_only"


def enforce_status_policy(card: dict[str, Any], meta_row: dict[str, Any] | None, *, task_case_type_value: str | None = None) -> dict[str, Any]:
    """Apply deterministic status gates after LLM patches.

    The LLM may propose active cards, but Python decides whether support and wording
    are strong enough for default runtime injection.
    """
    card = dict(card)
    support_level = support_level_for(meta_row or {}, card)
    contrast_signal = infer_contrast_signal(meta_row, task_case_type_value)
    card["support_level"] = support_level
    card["contrast_signal"] = card.get("contrast_signal") if card.get("contrast_signal") in VALID_CONTRAST_SIGNALS else contrast_signal
    card["risk_level"] = card.get("risk_level") if card.get("risk_level") in VALID_RISK_LEVELS else infer_risk_level(card)
    card["specificity"] = card.get("specificity") if card.get("specificity") in VALID_SPECIFICITY else infer_specificity(card)
    if card.get("status") == "deprecated":
        card["runtime_policy"] = "disabled"
        return card
    if card.get("status") in {None, ""}:
        card["status"] = "candidate"
    if runtime_usable_card(card, meta_row, card["contrast_signal"]):
        card["status"] = "active"
    if support_level == "single" and strong_single_runtime_allowed(card, meta_row, card["contrast_signal"]):
        card["status"] = "active"
    # all_success_similar can still encode a precise efficiency/tool recipe.
    # Keep it active when retrieval is exact/state-triggered rather than
    # demoting solely because support is single.
    if card.get("status") == "active" and all_failed_case_only(meta_row) and not all_failed_safe_wording(card):
        card["status"] = "needs_review"
    if task_case_type_value == "all_failed" and support_level == "single" and not all_failed_safe_wording(card):
        card["status"] = "needs_review"
    desired_policy = choose_runtime_policy(card, meta_row, contrast_signal=card["contrast_signal"])
    current_policy = card.get("runtime_policy") if card.get("runtime_policy") in VALID_RUNTIME_POLICIES else None
    if not current_policy:
        card["runtime_policy"] = desired_policy
    elif card.get("status") == "active" and current_policy == "review_only":
        card["runtime_policy"] = desired_policy
    elif card.get("status") == "active" and support_level in {"repeated", "broad"} and not all_failed_case_only(meta_row) and current_policy in {"exact_match_only", "review_only"}:
        card["runtime_policy"] = "default_retrieval"
    elif card.get("status") == "active" and current_policy == "state_triggered_only" and desired_policy == "exact_match_only":
        card["runtime_policy"] = desired_policy
    elif card.get("status") == "active" and current_policy == "state_triggered_only" and desired_policy == "default_retrieval" and support_level in {"repeated", "broad"}:
        card["runtime_policy"] = desired_policy
    else:
        card["runtime_policy"] = current_policy
    positive_support = False
    support = meta_row.get("case_support") if isinstance(meta_row, dict) else {}
    if isinstance(support, dict):
        positive_support = any(int(support.get(key) or 0) > 0 for key in ("mixed_success_failure", "self_recovery", "all_success_efficiency_gap"))
    if card.get("status") == "active" and card.get("contrast_signal") == "all_failed_diagnostic" and not positive_support:
        card["runtime_policy"] = desired_policy
        if card["runtime_policy"] == "review_only":
            card["status"] = "needs_review"
    if card.get("status") == "active" and support_level == "single" and card["runtime_policy"] == "default_retrieval":
        card["runtime_policy"] = "state_triggered_only" if (card.get("recovery_actions") or card.get("common_logic_errors")) else "exact_match_only"
    if card.get("status") == "candidate" and card["runtime_policy"] == "default_retrieval":
        card["runtime_policy"] = "exact_match_only"
    if card.get("status") == "needs_review":
        card["runtime_policy"] = "review_only"
    return card


def refresh_skill_meta_support(bank: list[dict[str, Any]], meta: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {str(card.get("card_id")): card for card in bank if card.get("card_id")}
    refreshed: list[dict[str, Any]] = []
    for row in meta:
        row = dict(row)
        card_id = str(row.get("card_id") or "")
        row["source_hashes"] = raw_merge_unique([], [str(x) for x in (row.get("source_hashes") or [])], 200)
        row["support_level"] = support_level_for(row, by_id.get(card_id))
        refreshed.append(row)
    return sorted(refreshed, key=lambda c: c.get("card_id") or "")


def sync_skill_cards_with_meta(
    bank: list[dict[str, Any]],
    meta: list[dict[str, Any]],
    *,
    task_case_type_value: str | None = None,
) -> list[dict[str, Any]]:
    meta_by_id = {str(row.get("card_id")): row for row in meta if row.get("card_id")}
    synced: list[dict[str, Any]] = []
    for card in bank:
        card_id = str(card.get("card_id") or "")
        meta_row = meta_by_id.get(card_id, {})
        normalized = normalize_runtime_card(card)
        enforced = enforce_status_policy(normalized, meta_row, task_case_type_value=task_case_type_value)
        synced.append(normalize_runtime_card(enforced))
    return sorted(synced, key=lambda c: c.get("card_id") or "")


def resolve_bank_related_skills(bank: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    known = {str(card.get("card_id")) for card in bank if card.get("card_id")}
    title_map = build_title_id_map(bank)
    resolved_bank: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    for card in bank:
        card = dict(card)
        card_id = str(card.get("card_id") or "")
        resolved, unresolved = resolve_skill_refs(
            card.get("related_skills") or [],
            known_card_ids=known,
            title_to_card_id=title_map,
            self_card_id=card_id,
        )
        card["related_skills"] = sorted(resolved)[:20]
        for ref in unresolved:
            warnings.append({"card_id": card_id, "unresolved_related_skill": ref})
        resolved_bank.append(normalize_runtime_card(card))
    return sorted(resolved_bank, key=lambda c: c.get("card_id") or ""), warnings


def resolve_card_reference(
    value: Any,
    known_card_ids: set[str],
    title_to_card_id: dict[str, str],
    cards_by_id: dict[str, dict[str, Any]] | None = None,
    relation_row: dict[str, Any] | None = None,
) -> str | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    if raw in known_card_ids:
        return raw
    exact = title_to_card_id.get(normalize_title(raw))
    if exact:
        return exact
    if not cards_by_id:
        return None

    ref_norm = normalize_title(raw)
    ref_tokens = title_token_set(raw)
    if not ref_norm or len(ref_tokens) < 2:
        return None
    row_functions = function_set(relation_row or {})
    scored: list[tuple[float, str, str]] = []
    for card_id, card in cards_by_id.items():
        title = card.get("title") or ""
        title_norm = normalize_title(title)
        title_tokens = title_token_set(title)
        if not title_norm or len(title_tokens) < 2:
            continue
        overlap = ref_tokens & title_tokens
        if not overlap:
            continue
        containment = ref_norm in title_norm or title_norm in ref_norm
        coverage = len(overlap) / max(1, min(len(ref_tokens), len(title_tokens)))
        jaccard = len(overlap) / max(1, len(ref_tokens | title_tokens))
        fn_overlap = 0.0
        card_functions = function_set(card.get("related_functions") or [])
        if row_functions and card_functions:
            fn_overlap = len(row_functions & card_functions) / max(1, len(row_functions | card_functions))
        score = max(jaccard, coverage * 0.82)
        reason = "token_overlap"
        if containment:
            score = max(score, 0.78)
            reason = "substring"
        if fn_overlap:
            score += min(0.12, fn_overlap * 0.12)
            reason += "+function_overlap"
            if fn_overlap >= 0.35 and overlap:
                score = max(score, 0.80)
        if score >= 0.78 and len(overlap) >= 2:
            scored.append((score, card_id, reason))
        elif score >= 0.80 and fn_overlap >= 0.35 and overlap:
            scored.append((score, card_id, reason))
    if not scored:
        return None
    scored.sort(reverse=True)
    if len(scored) > 1 and scored[0][0] - scored[1][0] < 0.08:
        return None
    return scored[0][1]


def edge_status_from_endpoints(cards_by_id: dict[str, dict[str, Any]], from_card_id: str, to_card_id: str) -> str:
    statuses = {cards_by_id.get(from_card_id, {}).get("status"), cards_by_id.get(to_card_id, {}).get("status")}
    if "deprecated" in statuses:
        return "deprecated"
    if "needs_review" in statuses:
        return "needs_review"
    if "candidate" in statuses:
        return "candidate"
    if statuses == {"active"}:
        return "active"
    return "candidate"


def materialize_skill_graph(
    bank: list[dict[str, Any]],
    relation_rows: Iterable[dict[str, Any]],
    existing_edges: Iterable[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    known = {str(card.get("card_id")) for card in bank if card.get("card_id")}
    title_map = build_title_id_map(bank)
    cards_by_id = {str(card.get("card_id")): card for card in bank if card.get("card_id")}
    by_edge: dict[str, dict[str, Any]] = {}
    warnings: list[dict[str, Any]] = []
    for edge in existing_edges or []:
        if edge.get("from_card_id") in known and edge.get("to_card_id") in known and edge.get("relation") in VALID_GRAPH_RELATIONS:
            edge = dict(edge)
            edge["status"] = edge_status_from_endpoints(cards_by_id, str(edge.get("from_card_id")), str(edge.get("to_card_id")))
            by_edge[str(edge.get("edge_id") or stable_id("edge", edge))] = edge
    for row in relation_rows or []:
        relation = str(row.get("relation") or "").strip()
        if relation not in VALID_GRAPH_RELATIONS:
            warnings.append({"relation": relation, "warning": "invalid_relation", "row": compact_value(row)})
            continue
        from_ref = row.get("from_card_id") or row.get("from_card_title") or row.get("from_title")
        to_ref = row.get("to_card_id") or row.get("to_card_title") or row.get("to_title")
        from_card_id = resolve_card_reference(from_ref, known, title_map, cards_by_id, row)
        to_card_id = resolve_card_reference(to_ref, known, title_map, cards_by_id, row)
        if not from_card_id or not to_card_id:
            warnings.append(
                {
                    "warning": "unresolved_graph_relation",
                    "from_ref": compact_text(from_ref, limit=160),
                    "to_ref": compact_text(to_ref, limit=160),
                    "relation": relation,
                }
            )
            continue
        if from_card_id == to_card_id:
            continue
        content = compact_text(row.get("content") or row.get("reason") or "", limit=260)
        edge_id = f"edge::{stable_id('skill_edge', from_card_id, to_card_id, relation, content)}"
        status = edge_status_from_endpoints(cards_by_id, from_card_id, to_card_id)
        by_edge[edge_id] = {
            "edge_id": edge_id,
            "from_card_id": from_card_id,
            "to_card_id": to_card_id,
            "relation": relation,
            "content": content,
            "status": status,
            "confidence": row.get("confidence") if row.get("confidence") in VALID_CONFIDENCE else "medium",
        }
    return sorted(by_edge.values(), key=lambda e: e.get("edge_id") or ""), warnings


def active_skill_graph(bank: list[dict[str, Any]], graph: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return active_skill_graph_with_warnings(bank, graph)[0]


def active_skill_graph_with_warnings(
    bank: list[dict[str, Any]],
    graph: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    active_ids = {str(card.get("card_id")) for card in bank if card.get("status") == "active" and card.get("card_id")}
    cards_by_id = {str(card.get("card_id")): card for card in bank if card.get("card_id")}
    rows = []
    for edge in graph:
        if edge.get("from_card_id") in active_ids and edge.get("to_card_id") in active_ids and edge.get("status") == "active":
            rows.append(dict(edge))
    return strip_reciprocal_requires_cycles(rows, cards_by_id)


def card_specificity_score(card: dict[str, Any]) -> tuple[int, int, int]:
    functions = all_card_functions(card)
    families = {function_family(fn) for fn in functions} | {str(x) for x in (card.get("prerequisite_function_families") or [])}
    text_len = len(str(card.get("title") or "")) + len(str(card.get("trigger") or ""))
    return (len(functions), len(families), text_len)


def strip_reciprocal_requires_cycles(
    rows: list[dict[str, Any]],
    cards_by_id: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_pair = {(str(e.get("from_card_id")), str(e.get("to_card_id")), str(e.get("relation"))): e for e in rows}
    remove_ids: set[str] = set()
    warnings: list[dict[str, Any]] = []
    for edge in rows:
        if edge.get("relation") != "requires":
            continue
        a = str(edge.get("from_card_id"))
        b = str(edge.get("to_card_id"))
        if a >= b:
            continue
        reverse = by_pair.get((b, a, "requires"))
        if not reverse:
            continue
        a_score = card_specificity_score(cards_by_id.get(a, {}))
        b_score = card_specificity_score(cards_by_id.get(b, {}))
        if a_score > b_score:
            remove_ids.add(str(reverse.get("edge_id")))
            kept, removed = a, b
        elif b_score > a_score:
            remove_ids.add(str(edge.get("edge_id")))
            kept, removed = b, a
        else:
            remove_ids.add(str(edge.get("edge_id")))
            remove_ids.add(str(reverse.get("edge_id")))
            kept = removed = None
        warnings.append(
            {
                "warning": "reciprocal_requires_cycle_removed",
                "card_a": a,
                "card_b": b,
                "kept_from_card_id": kept,
                "removed_from_card_id": removed,
            }
        )
    cleaned = [e for e in rows if str(e.get("edge_id")) not in remove_ids]
    return sorted(cleaned, key=lambda e: e.get("edge_id") or ""), warnings


def reciprocal_requires_cycle_warnings(graph: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    requires = {
        (str(edge.get("from_card_id")), str(edge.get("to_card_id"))): edge
        for edge in graph
        if edge.get("relation") == "requires"
    }
    warnings = []
    for (from_card_id, to_card_id), edge in requires.items():
        if from_card_id >= to_card_id:
            continue
        reverse = requires.get((to_card_id, from_card_id))
        if reverse:
            warnings.append(
                {
                    "warning": "reciprocal_requires_cycle",
                    "from_card_id": from_card_id,
                    "to_card_id": to_card_id,
                    "edge_id": edge.get("edge_id"),
                    "reverse_edge_id": reverse.get("edge_id"),
                }
            )
    return warnings


def step_args_pattern(step: dict[str, Any]) -> dict[str, Any]:
    args = step.get("args") if isinstance(step.get("args"), dict) else {}
    args_for_llm = args.get("for_llm") or args.get("raw")
    return {
        "arg_keys": args.get("arg_keys") or sorted((args.get("grouping_canonical") or args.get("canonical") or {}).keys())
        if isinstance(args.get("grouping_canonical") or args.get("canonical"), dict)
        else [],
        "args_pattern": compact_value(args_for_llm or args.get("grouping_canonical") or args.get("canonical") or args.get("deidentified") or {}),
    }


def build_spans(record: dict[str, Any], alias: str, max_spans: int = 24) -> tuple[list[dict[str, Any]], int]:
    steps = agent_trajectory_steps(record)
    groups: list[list[dict[str, Any]]] = []
    for step in steps:
        if groups and groups[-1][-1].get("tool") == step.get("tool") and bool(groups[-1][-1].get("is_write")) == bool(step.get("is_write")):
            groups[-1].append(step)
        else:
            groups.append([step])

    if len(groups) > max_spans:
        keep_head = max_spans // 2
        keep_tail = max_spans - keep_head
        kept = groups[:keep_head] + groups[-keep_tail:]
        truncated = len(groups) - len(kept)
    else:
        kept = groups
        truncated = 0

    spans = []
    for index, group in enumerate(kept, start=1):
        tool = str(group[0].get("tool"))
        arg_patterns = []
        seen_args = set()
        summaries = []
        statuses = Counter()
        for step in group:
            args_pattern = step_args_pattern(step)
            args_key = json.dumps(args_pattern, ensure_ascii=False, sort_keys=True, default=str)
            if args_key not in seen_args and len(arg_patterns) < 4:
                seen_args.add(args_key)
                arg_patterns.append(args_pattern)
            result_summary = compact_result_summary(step)
            statuses[result_summary["status"]] += 1
            if result_summary not in summaries and len(summaries) < 3:
                summaries.append(result_summary)
        spans.append(
            {
                "span_id": f"{alias}_s{index:02d}",
                "tools": [tool],
                "tool_family": tool_family(tool),
                "call_count_bucket": call_bucket(len(group)),
                "call_count": len(group),
                "args_patterns": arg_patterns,
                "result_summaries": summaries,
                "result_status_counts": dict(statuses),
                "write_or_side_effect": bool(group[0].get("is_write")),
                "actor_scope": "agent",
            }
        )
    return spans, truncated


def structural_signals(record: dict[str, Any]) -> dict[str, Any]:
    steps = agent_trajectory_steps(record)
    tools = [str(s.get("tool")) for s in steps]
    tool_counts = Counter(tools)
    statuses = [result_status(s.get("result") or {}) if isinstance(s.get("result"), dict) else "unknown" for s in steps]
    empty_or_error = {"empty_collection", "empty_dict", "error"}
    empty_then_retry = False
    seen_empty_tools = set()
    for step, status in zip(steps, statuses):
        tool = str(step.get("tool"))
        if status in empty_or_error:
            seen_empty_tools.add(tool)
        elif tool in seen_empty_tools and status == "ok_payload":
            empty_then_retry = True
    pagination_or_iteration = any(
        isinstance((s.get("args") or {}).get("deidentified"), dict)
        and any(str(k).lower() in {"offset", "page", "page_offset", "limit"} for k in ((s.get("args") or {}).get("deidentified") or {}))
        for s in steps
    )
    first_write_index = next((i for i, s in enumerate(steps) if s.get("is_write")), None)
    return {
        "repeated_equivalent_calls": any(count >= 4 for count in tool_counts.values()),
        "empty_then_retry": empty_then_retry,
        "invalid_or_error_calls": any(status == "error" for status in statuses),
        "pagination_or_iteration": pagination_or_iteration,
        "write_before_verification": first_write_index is not None and first_write_index <= 1,
        "tool_families_seen": sorted({tool_family(t) for t in tools})[:20],
        "write_tools_seen": sorted({str(s.get("tool")) for s in steps if s.get("is_write")})[:20],
        "agent_tool_count": len(steps),
        "environment_event_count": len(environment_trajectory_steps(record)),
    }


def async_obligation_signals(record: dict[str, Any]) -> dict[str, Any]:
    """Compact, observed-only hints for dynamic/time tasks.

    This is not a solved plan. It just makes state changes easier for the
    Reflector to notice without rereading every raw event.
    """
    agent_steps = agent_trajectory_steps(record)
    env_steps = environment_trajectory_steps(record)
    task = task_text_for(record).lower()
    temporal_terms = [
        "wait",
        "minute",
        "minutes",
        "second",
        "seconds",
        "monitor",
        "as soon as",
        "after",
        "before",
        "until",
        "if",
        "when",
        "deadline",
        "exactly",
        "next",
    ]
    notifications = []
    env_writes = []
    user_sends = []
    empty_user_sends = 0
    sim_times = []
    for idx, step in enumerate(agent_steps, start=1):
        tool = str(step.get("tool") or "")
        args = step.get("args") if isinstance(step.get("args"), dict) else {}
        args_raw = args.get("for_llm") or args.get("raw") or args.get("deidentified") or args.get("canonical") or {}
        result = step.get("result") if isinstance(step.get("result"), dict) else {}
        summary = str(result.get("summary") or "")
        sim_t = step.get("sim_time") or step.get("sim_t") or step.get("simulation_time")
        if sim_t:
            sim_times.append(str(sim_t))
        content = ""
        if isinstance(args_raw, dict):
            content = str(args_raw.get("content") or args_raw.get("message") or args_raw.get("body") or "")
        if "[Notification]" in content:
            notifications.append({"step": idx, "tool": tool, "content": compact_text(content, limit=160)})
        if tool == "AgentUserInterface.send_message_to_user":
            user_sends.append({"step": idx, "content_empty": not bool(content.strip())})
            if not content.strip():
                empty_user_sends += 1
    for idx, step in enumerate(env_steps, start=1):
        tool = str(step.get("tool") or "")
        args = step.get("args") if isinstance(step.get("args"), dict) else {}
        args_raw = args.get("for_llm") or args.get("raw") or args.get("deidentified") or args.get("canonical") or {}
        content = ""
        if isinstance(args_raw, dict):
            content = str(args_raw.get("content") or args_raw.get("message") or args_raw.get("body") or "")
        env_writes.append(
            {
                "step": step.get("source_event_index") or idx,
                "tool": tool,
                "raw_event_id": step.get("raw_event_id"),
            }
        )
        if "[Notification]" in content:
            notifications.append({"step": step.get("source_event_index") or idx, "tool": tool, "content": compact_text(content, limit=160)})
    for turn in record.get("turns") or []:
        user_event = turn.get("user_event") if isinstance(turn, dict) else None
        if not isinstance(user_event, dict) or not user_event.get("is_environment_event"):
            continue
        content = str(user_event.get("content_for_llm") or user_event.get("content_raw") or user_event.get("content_deidentified") or "")
        if "[Notification]" in content or user_event.get("turn_input_kind") == "notification":
            notifications.append(
                {
                    "step": user_event.get("source_event_index"),
                    "tool": user_event.get("tool"),
                    "content": compact_text(content, limit=160),
                }
            )
    last_env_step = max((int(x["step"]) for x in env_writes), default=0)
    premature_user_send_after_env = any(int(x["step"]) <= last_env_step for x in user_sends) if last_env_step else False
    return {
        "task_has_temporal_or_conditional_language": any(term in task for term in temporal_terms),
        "notification_count": len(notifications),
        "notification_examples": notifications[:3],
        "environment_write_count": len(env_writes),
        "environment_write_tools": sorted({str(x["tool"]) for x in env_writes})[:8],
        "empty_user_send_count": empty_user_sends,
        "user_send_count": len(user_sends),
        "user_send_before_last_env_write": premature_user_send_after_env,
        "sim_time_start": sim_times[0] if sim_times else None,
        "sim_time_end": sim_times[-1] if sim_times else None,
    }


def final_response_type(record: dict[str, Any]) -> str:
    tools = [str(s.get("tool")) for s in agent_trajectory_steps(record)]
    if any("AgentUserInterface.send_message_to_user" in t for t in tools):
        return "answer"
    if any("send_" in t or "reply_" in t for t in tools):
        return "message_or_email"
    if any(t for t in tools if any(x in t for x in [".delete_", ".add_", ".order_", ".cancel_", ".mv", ".checkout"])):
        return "write_action"
    return "unknown"


WRITE_CONTENT_KEYS = (
    "content",
    "message",
    "body",
    "subject",
    "title",
    "description",
    "location",
    "recipients",
    "cc",
    "attendees",
    "user_id",
    "conversation_id",
    "item_id",
    "quantity",
    "discount_code",
    "start_datetime",
    "end_datetime",
)


def _step_args_for_learning(step: dict[str, Any]) -> dict[str, Any]:
    args = step.get("args") if isinstance(step.get("args"), dict) else {}
    value = args.get("for_llm") or args.get("raw") or args.get("grouping_canonical") or args.get("canonical") or args.get("deidentified") or {}
    return value if isinstance(value, dict) else {}


def _write_slots(args: dict[str, Any]) -> dict[str, Any]:
    slots: dict[str, Any] = {}
    for key in WRITE_CONTENT_KEYS:
        if key in args:
            slots[key] = compact_value(args.get(key), max_str=220, max_items=8)
    command = args.get("command")
    if isinstance(command, str) and not slots:
        low = command.lower()
        for marker in ("--content", "--subject", "--title", "--recipients", "--user-id", "--conversation-id", "--discount-code"):
            if marker in low:
                slots["command_pattern"] = compact_text(command, limit=360)
                break
    return slots


def write_contract_summary(record: dict[str, Any]) -> dict[str, Any]:
    steps = [s for s in agent_trajectory_steps(record) if s.get("is_write")]
    counts = Counter(str(s.get("tool")) for s in steps if s.get("tool"))
    message_like: list[dict[str, Any]] = []
    side_effects: list[dict[str, Any]] = []
    for step_index, step in enumerate(steps, start=1):
        tool = str(step.get("tool") or "")
        args = _step_args_for_learning(step)
        slots = _write_slots(args)
        item = {
            "write_index": step_index,
            "tool": tool,
            "tool_family": tool_family(tool),
            "arg_keys": sorted(args.keys())[:16],
            "semantic_slots": slots,
        }
        tool_low = tool.lower()
        if any(name in tool_low for name in ("send_message", "send_email", "send_message_to_user", "create_group_conversation")):
            message_like.append(item)
        else:
            side_effects.append(item)
    evaluation = record.get("evaluation") if isinstance(record.get("evaluation"), dict) else {}
    raw_reasons = evaluation.get("raw_failure_reasons") or []
    if not raw_reasons:
        daemon = evaluation.get("daemon_judgment") if isinstance(evaluation.get("daemon_judgment"), dict) else {}
        raw_reasons = [daemon.get("failure_reason_raw") or daemon.get("failure_reason_deidentified")] if daemon else []
    mismatch_hint = compact_text(" | ".join(str(x) for x in raw_reasons if x and "Tool count mismatch" in str(x)), limit=500)
    return {
        "write_tool_counts": dict(counts),
        "write_tool_order": [str(s.get("tool")) for s in steps if s.get("tool")][:30],
        "message_like_writes": message_like[:8],
        "side_effect_writes": side_effects[:12],
        "tool_count_mismatch_hint": mismatch_hint,
    }


def agent_final_message_for_learning(record: dict[str, Any]) -> str:
    evaluation = record.get("evaluation") if isinstance(record.get("evaluation"), dict) else {}
    response = evaluation.get("agent_response_raw") or evaluation.get("agent_response_deidentified")
    if response:
        return compact_text(response, limit=700)
    daemon = evaluation.get("daemon_status") if isinstance(evaluation.get("daemon_status"), dict) else {}
    if daemon.get("last_response"):
        return compact_text(daemon.get("last_response"), limit=700)
    return ""


def response_contract_evidence(trajectories: list[dict[str, Any]]) -> dict[str, Any]:
    passed: list[str] = []
    failed: list[dict[str, Any]] = []
    feedback: list[str] = []
    tool_count_hints: list[str] = []
    for trajectory in trajectories:
        message = compact_text(trajectory.get("agent_final_message_for_learning") or "", limit=700)
        judge = compact_text(trajectory.get("judge_feedback_for_llm") or "", limit=700)
        if judge and judge not in feedback:
            feedback.append(judge)
        hint = compact_text((trajectory.get("write_contract_summary") or {}).get("tool_count_mismatch_hint") or "", limit=700)
        if hint and hint not in tool_count_hints:
            tool_count_hints.append(hint)
        if not message:
            continue
        if trajectory.get("outcome") == "pass":
            if message not in passed:
                passed.append(message)
        else:
            row: dict[str, Any] = {"message": message}
            if judge:
                row["verifier_feedback"] = [judge]
            if row not in failed:
                failed.append(row)
    return {
        "passed_agent_final_messages": passed[:MAX_RESPONSE_EXAMPLES],
        "failed_agent_final_messages": failed[:MAX_RESPONSE_EXAMPLES],
        "verifier_feedback": feedback[:MAX_VERIFIER_FEEDBACK_ITEMS],
        "tool_count_mismatch_hints": tool_count_hints[:MAX_VERIFIER_FEEDBACK_ITEMS],
    }


def task_case_type(trajectories: list[dict[str, Any]]) -> str:
    outcomes = [str(t.get("outcome")) for t in trajectories]
    passes = outcomes.count("pass")
    fails = outcomes.count("fail")
    if passes and fails:
        return "mixed_success_failure"
    if fails == len(outcomes):
        return "all_failed"
    if passes == len(outcomes):
        counts = [int(t.get("tool_call_count") or 0) for t in trajectories]
        if counts and max(counts) >= max(8, min(counts) * 2):
            return "all_success_efficiency_gap"
        if any((t.get("structural_signals") or {}).get("empty_then_retry") for t in trajectories):
            return "self_recovery"
        return "all_success_similar"
    if any((t.get("structural_signals") or {}).get("empty_then_retry") for t in trajectories):
        return "self_recovery"
    return "unclear"


def visible_differences(trajectories: list[dict[str, Any]]) -> list[str]:
    diffs: list[str] = []
    outcomes = [t.get("outcome") for t in trajectories]
    if len(set(outcomes)) > 1:
        diffs.append(f"Outcomes differ across aliases: {', '.join(str(x) for x in outcomes)}.")
    counts = [(t.get("trajectory_id_alias"), int(t.get("tool_call_count") or 0)) for t in trajectories]
    if counts:
        shortest = min(counts, key=lambda x: x[1])
        longest = max(counts, key=lambda x: x[1])
        if longest[1] >= max(8, shortest[1] * 2):
            diffs.append(f"{longest[0]} used many more tool calls than {shortest[0]}.")
    for t in trajectories:
        sig = t.get("structural_signals") or {}
        alias = t.get("trajectory_id_alias")
        if sig.get("write_before_verification"):
            diffs.append(f"{alias} performed a write very early.")
        if sig.get("empty_then_retry"):
            diffs.append(f"{alias} retried after an empty/error result.")
        if sig.get("repeated_equivalent_calls"):
            diffs.append(f"{alias} repeated equivalent or same-tool calls many times.")
    return diffs[:8]


def build_task_contrast_packets(
    audit_records: list[dict[str, Any]],
    *,
    max_spans_per_trajectory: int = 24,
    min_trajectories: int = 2,
    max_task_groups: int | None = None,
) -> list[dict[str, Any]]:
    by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in audit_records:
        scenario_id = str(record.get("scenario_id") or "")
        if scenario_id:
            by_scenario[scenario_id].append(record)

    packets: list[dict[str, Any]] = []
    for scenario_id, records in sorted(by_scenario.items()):
        if len(records) < min_trajectories:
            continue
        records = sorted(records, key=lambda r: str(r.get("model") or r.get("trajectory_id") or ""))
        aliases = [f"traj_{chr(ord('A') + i)}" for i in range(len(records))]
        trajectories = []
        for alias, record in zip(aliases, records):
            spans, truncated = build_spans(record, alias, max_spans=max_spans_per_trajectory)
            steps = agent_trajectory_steps(record)
            env_steps = environment_trajectory_steps(record)
            evaluation = record.get("evaluation") if isinstance(record.get("evaluation"), dict) else {}
            derived = evaluation.get("derived") if isinstance(evaluation.get("derived"), dict) else {}
            trajectories.append(
                {
                    "trajectory_id_alias": alias,
                    "model_alias": f"model_{alias[-1]}",
                    "outcome": derived_outcome(record),
                    "tool_count_bucket": tool_count_bucket(len(steps)),
                    "tool_call_count": len(steps),
                    "write_action_count": sum(1 for s in steps if s.get("is_write")),
                    "final_response_type": final_response_type(record),
                    "agent_final_message_for_learning": agent_final_message_for_learning(record),
                    "judge_feedback_for_llm": failure_feedback_for_llm(record),
                    "derived_failure_mode_for_context": derived.get("failure_mode"),
                    "write_contract_summary": write_contract_summary(record),
                    "span_sequence": spans,
                    "truncated_span_count": truncated,
                    "observed_agent_functions": sorted({str(s.get("tool")) for s in steps if s.get("tool")})[:40],
                    "observed_environment_functions": sorted({str(s.get("tool")) for s in env_steps if s.get("tool")})[:40],
                    "environment_state_change_count": len(env_steps),
                    "structural_signals": structural_signals(record),
                    "async_obligation_signals": async_obligation_signals(record),
                }
            )
        packet = {
            "packet_id": f"task::{stable_id('scenario', scenario_id)}",
            "source_scenario_hash": stable_hash(scenario_id)[:16],
            "task_for_learning": task_text_for(records[0]),
            "ability": records[0].get("ability") or records[0].get("capability"),
            "trajectory_count": len(trajectories),
            "observed_agent_functions": sorted(
                {
                    fn
                    for trajectory in trajectories
                    for fn in (trajectory.get("observed_agent_functions") or [])
                    if "." in str(fn)
                }
            )[:80],
            "observed_environment_functions": sorted(
                {
                    fn
                    for trajectory in trajectories
                    for fn in (trajectory.get("observed_environment_functions") or [])
                    if "." in str(fn)
                }
            )[:80],
            "trajectories": trajectories,
            "cross_trajectory_contrast": {
                "outcomes": [t.get("outcome") for t in trajectories],
                "case_hint": task_case_type(trajectories),
                "visible_differences": visible_differences(trajectories),
                "write_contract_contrast": {
                    "write_tool_counts_by_trajectory": {
                        str(t.get("trajectory_id_alias")): (t.get("write_contract_summary") or {}).get("write_tool_counts") or {}
                        for t in trajectories
                    },
                    "message_like_write_counts_by_trajectory": {
                        str(t.get("trajectory_id_alias")): len((t.get("write_contract_summary") or {}).get("message_like_writes") or [])
                        for t in trajectories
                    },
                    "tool_count_mismatch_hints": [
                        (t.get("write_contract_summary") or {}).get("tool_count_mismatch_hint")
                        for t in trajectories
                        if (t.get("write_contract_summary") or {}).get("tool_count_mismatch_hint")
                    ][:3],
                },
                "response_contract_evidence": response_contract_evidence(trajectories),
            },
        }
        packets.append(packet)
        if max_task_groups and len(packets) >= max_task_groups:
            break
    return packets


TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_.-]{2,}")
RETRIEVAL_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "this",
    "that",
    "from",
    "into",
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
    "please",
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

PRIMARY_DOMAIN_TERMS: dict[str, tuple[str, ...]] = {
    "Calendar": (
        "calendar",
        "event",
        "events",
        "meeting",
        "meetings",
        "appointment",
        "appointments",
        "activity",
        "activities",
        "schedule",
        "scheduled",
        "reschedule",
        "attendee",
        "attendees",
        "relative_date",
        "date",
        "deadline",
    ),
    "Contacts": (
        "contact",
        "contacts",
        "recipient",
        "identity",
        "person",
        "people",
        "partial_name",
        "role_match",
        "contact_target",
        "target",
    ),
    "Email": (
        "email",
        "emails",
        "e-mail",
        "e-mails",
        "inbox",
        "subject",
        "recipient",
        "reply",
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
    "Chats": (
        "chat",
        "chats",
        "conversation",
        "conversations",
    ),
    "Shopping": (
        "shopping",
        "product",
        "products",
        "variant",
        "variants",
        "item",
        "items",
        "order",
        "cart",
        "checkout",
        "purchase",
        "buy",
        "discount",
        "mask",
        "supplies",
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
        "vehicle",
        "transport",
    ),
    "City": (
        "city",
        "zip",
        "zip_code",
        "zip_codes",
        "crime",
        "crime_rate",
        "violent",
    ),
    "Files": (
        "file",
        "files",
        "folder",
        "folders",
        "document",
        "cloud",
        "path",
    ),
}


def text_tokens(value: Any) -> set[str]:
    text = json.dumps(value, ensure_ascii=False, default=str).lower()
    return {tok for tok in TOKEN_RE.findall(text) if tok not in {"the", "and", "for", "with", "this", "that", "from"}}


def bm25_tokens(value: Any) -> list[str]:
    text = json.dumps(value, ensure_ascii=False, default=str).lower().replace("-", "_")
    return [
        tok
        for tok in TOKEN_RE.findall(text)
        if len(tok) > 2 and tok not in RETRIEVAL_STOPWORDS
    ]


def skill_retrieval_text(card: dict[str, Any]) -> str:
    rich = normalize_runtime_card(card)
    tags = [
        str(tag)
        for tag in flatten_retrieval_tags(rich.get("retrieval_tags") or card.get("tags"))
        if str(tag).strip().lower() not in {"execution", "search", "ambiguity", "adaptability", "time"}
    ]
    pieces = [
        rich.get("title"),
        rich.get("trigger") or card.get("applies_when"),
        rich.get("failure_analysis") or card.get("solves"),
        " ".join(tags),
        rich.get("core_rule"),
    ]
    return "\n".join(str(piece) for piece in pieces if str(piece or "").strip())


def delta_retrieval_text(delta: dict[str, Any]) -> str:
    skill = delta.get("skill") if isinstance(delta.get("skill"), dict) else {}
    tags = delta.get("tags") or delta.get("retrieval_tags") or []
    pieces = [
        delta.get("title") or delta.get("proposed_title"),
        delta.get("applies_when") or delta.get("trigger") or delta.get("activation_hint"),
        delta.get("solves") or skill.get("solves"),
        " ".join(str(tag) for tag in _as_list(tags)),
        skill.get("core_rule") or delta.get("core_rule"),
        " ".join(str(fn) for fn in _as_list(delta.get("functions_used")) if "." in str(fn)),
    ]
    return "\n".join(str(piece) for piece in pieces if str(piece or "").strip())


def packet_retrieval_text(packet: dict[str, Any]) -> str:
    contrast = packet.get("cross_trajectory_contrast") if isinstance(packet.get("cross_trajectory_contrast"), dict) else {}
    pieces = [
        packet.get("task_for_learning"),
        contrast.get("case_hint"),
        " ".join(str(x) for x in _as_list(contrast.get("visible_differences"))),
        json.dumps(contrast.get("write_contract_contrast") or {}, ensure_ascii=False, default=str),
    ]
    return "\n".join(str(piece) for piece in pieces if str(piece or "").strip())


def query_retrieval_text(query: Any) -> str:
    if isinstance(query, dict):
        delta = query.get("delta") if isinstance(query.get("delta"), dict) else None
        packet = query.get("packet") if isinstance(query.get("packet"), dict) else query
        pieces = []
        if delta:
            pieces.append(delta_retrieval_text(delta))
        if isinstance(packet, dict):
            pieces.append(packet_retrieval_text(packet))
        return "\n".join(piece for piece in pieces if piece.strip())
    return str(query or "")


def primary_domains_from_text(text: str, *, weighted: bool = False) -> set[str]:
    low = str(text or "").lower().replace("-", "_")
    scores: dict[str, int] = {}
    for domain, terms in PRIMARY_DOMAIN_TERMS.items():
        score = 0
        for term in terms:
            term_low = term.lower().replace("-", "_")
            if " " in term_low or "_" in term_low:
                if term_low in low:
                    score += 2
            else:
                score += len(re.findall(rf"\b{re.escape(term_low)}s?\b", low))
        if score:
            scores[domain] = score
    if not scores:
        return set()
    max_score = max(scores.values())
    floor = max(2, math.ceil(max_score * (0.7 if weighted else 0.5)))
    return {domain for domain, score in scores.items() if score >= floor}


def bm25_scores(query: str, docs: list[str]) -> list[float]:
    query_terms = bm25_tokens(query)
    doc_terms = [bm25_tokens(doc) for doc in docs]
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


def lexical_score(query: Any, card: dict[str, Any]) -> float:
    q = text_tokens(query)
    c = text_tokens(
        {
            "title": card.get("title"),
            "applies_when": card.get("applies_when"),
            "trigger": card.get("trigger"),
            "tags": card.get("tags"),
            "retrieval_tags": card.get("retrieval_tags"),
            "solves": card.get("solves"),
            "skill": card.get("skill"),
            "evidence": card.get("evidence"),
            "functions_used": card.get("functions_used"),
            # Compatibility aliases from older memory banks. These fields are
            # no longer the primary schema, but keeping them here lets older
            # cards remain retrievable until the next rebuild.
            "task_pattern": card.get("task_pattern"),
            "task_category": card.get("task_category"),
            "applicability": card.get("applicability"),
            "failure_analysis": card.get("failure_analysis"),
            "verifier_feedback": card.get("verifier_feedback"),
            "response_examples": card.get("response_examples"),
            "response_contract": card.get("response_contract"),
            "correct_reasoning_flow": card.get("correct_reasoning_flow"),
            "success_patterns": card.get("success_patterns") or card.get("guidance"),
            "common_logic_errors": card.get("common_logic_errors") or card.get("avoid"),
            "recovery_actions": card.get("recovery_actions") or card.get("recovery"),
            "efficiency_tips": card.get("efficiency_tips") or card.get("efficiency"),
            "preconditions_before_write": card.get("preconditions_before_write"),
            "finalization_conditions": card.get("finalization_conditions"),
            "state_transition_rules": card.get("state_transition_rules"),
            "obligation_lifecycle": card.get("obligation_lifecycle"),
            "function_role_plan": card.get("function_role_plan"),
            "related_functions": card.get("related_functions"),
            "example_functions": card.get("example_functions"),
            "direct_write_functions": card.get("direct_write_functions"),
            "verification_reads": card.get("verification_reads"),
            "candidate_building_reads": card.get("candidate_building_reads"),
            "state_monitoring_reads": card.get("state_monitoring_reads"),
            "required_downstream_writes": card.get("required_downstream_writes"),
            "suspicious_or_failed_writes": card.get("suspicious_or_failed_writes"),
            "finalization_tools": card.get("finalization_tools"),
            "prerequisite_function_families": card.get("prerequisite_function_families"),
            "related_function_patterns": card.get("related_function_patterns"),
            "runtime_prompt_view": card.get("runtime_prompt_view"),
        }
    )
    if not q or not c:
        return 0.0
    return len(q & c) / max(1, len(q | c))


def related_functions_from_packet(packet: dict[str, Any]) -> set[str]:
    tools: set[str] = set()
    for traj in packet.get("trajectories") or []:
        for span in traj.get("span_sequence") or []:
            tools.update(str(t) for t in span.get("tools") or [] if "." in str(t))
    return tools


def query_has_state_trigger(query: Any) -> bool:
    if not isinstance(query, dict):
        return False
    packets = [query]
    if isinstance(query.get("packet"), dict):
        packets.append(query["packet"])
    for packet in packets:
        for traj in packet.get("trajectories") or []:
            signals = traj.get("structural_signals") if isinstance(traj.get("structural_signals"), dict) else {}
            if any(
                signals.get(key)
                for key in (
                    "empty_then_retry",
                    "invalid_or_error_calls",
                    "pagination_or_iteration",
                    "write_before_verification",
                    "repeated_equivalent_calls",
                )
            ):
                return True
    return False


def retrieve_relevant_skill_cards(query: Any, bank: list[dict[str, Any]], *, top_k: int = 5, active_only: bool = False) -> list[dict[str, Any]]:
    query_tools = related_functions_from_packet(query) if isinstance(query, dict) else set()
    if not query_tools and isinstance(query, dict) and isinstance(query.get("packet"), dict):
        query_tools = related_functions_from_packet(query["packet"])
    query_families = {function_family(fn) for fn in query_tools}
    has_state_trigger = query_has_state_trigger(query)
    query_text = query_retrieval_text(query)
    query_domains = primary_domains_from_text(query_text)
    docs = [skill_retrieval_text(card) for card in bank]
    bm25_by_index = bm25_scores(query_text, docs)
    scored = []
    for index, card in enumerate(bank):
        if card.get("status") == "deprecated":
            continue
        if active_only and card.get("status") != "active":
            continue
        runtime_policy = str(card.get("runtime_policy") or "exact_match_only")
        if active_only and runtime_policy in {"review_only", "disabled"}:
            continue
        score = bm25_by_index[index] if index < len(bm25_by_index) else 0.0
        card_domains = primary_domains_from_text(skill_retrieval_text(card), weighted=True)
        if query_domains and card_domains:
            score += min(1.6, 0.8 * len(query_domains & card_domains))
        related = all_card_functions(card)
        if query_tools and related:
            # Curator-only tie-break: functions help identify duplicate cards,
            # but stay small so broad multi-tool cards cannot dominate.
            score += 0.12 * (len(query_tools & related) / max(1, len(query_tools | related)))
        card_families = set(str(x) for x in (card.get("prerequisite_function_families") or [])) | {function_family(fn) for fn in related}
        if query_families and card_families:
            score += 0.06 * (len(query_families & card_families) / max(1, len(query_families | card_families)))
        if card.get("status") == "active":
            score += 0.05
        if active_only:
            if runtime_policy == "exact_match_only" and score < 0.24:
                continue
            if runtime_policy == "state_triggered_only" and (not has_state_trigger or score < 0.10):
                continue
        scored.append((score, card))
    return [card for score, card in sorted(scored, key=lambda item: item[0], reverse=True)[:top_k] if score > 0]


def normalize_runtime_card(card: dict[str, Any], *, default_status: str = "candidate") -> dict[str, Any]:
    card = dict(card or {})
    skill_block = card.get("skill") if isinstance(card.get("skill"), dict) else {}
    if card.get("applies_when") and not card.get("trigger"):
        card["trigger"] = card.get("applies_when")
    if card.get("solves") and not card.get("failure_analysis"):
        card["failure_analysis"] = card.get("solves")
    if card.get("tags") and not card.get("retrieval_tags"):
        card["retrieval_tags"] = card.get("tags")
    if skill_block:
        if skill_block.get("core_rule") and not card.get("core_rule"):
            card["core_rule"] = skill_block.get("core_rule")
        completion_condition = (
            skill_block.get("completion_condition")
            or skill_block.get("completion_conditions")
        )
        if completion_condition and not card.get("completion_condition"):
            card["completion_condition"] = completion_condition
        if completion_condition and not card.get("finalization_conditions"):
            card["finalization_conditions"] = completion_condition
        if skill_block.get("success_contrast") and not card.get("success_patterns"):
            card["success_patterns"] = skill_block.get("success_contrast")
        if skill_block.get("failure_contrast") and not card.get("common_logic_errors"):
            card["common_logic_errors"] = skill_block.get("failure_contrast")
        if skill_block.get("recovery") and not card.get("recovery_actions"):
            card["recovery_actions"] = skill_block.get("recovery")
        if skill_block.get("efficiency") and not card.get("efficiency_tips"):
            card["efficiency_tips"] = skill_block.get("efficiency")
    if card.get("functions_used") and not card.get("related_functions"):
        card["related_functions"] = card.get("functions_used")
    if isinstance(card.get("evidence"), dict) and not isinstance(card.get("contract"), dict):
        card["contract"] = card["evidence"]
    if isinstance(card.get("contract"), dict) or isinstance(card.get("action_contract"), dict):
        action_contract = card["contract"] if isinstance(card.get("contract"), dict) else card["action_contract"]
        if not isinstance(card.get("write_action_contract"), dict):
            contract_required = (
                action_contract.get("required_shape")
                or action_contract.get("required_shapes")
                or action_contract.get("must_include")
                or action_contract.get("preserve")
                or action_contract.get("required_semantic_slots")
                or []
            )
            contract_forbidden = (
                action_contract.get("forbidden_shape")
                or action_contract.get("forbidden_shapes")
                or action_contract.get("must_not_claim_or_do")
                or action_contract.get("avoid")
                or action_contract.get("must_not_do")
                or []
            )
            card["write_action_contract"] = {
                "when": action_contract.get("when") or action_contract.get("applies_when") or "",
                "applies_to_tools": action_contract.get("applies_to_tools") or action_contract.get("tools") or [],
                "required_semantic_slots": contract_required,
                "must_preserve": contract_required,
                "must_not_do": contract_forbidden,
                "write_family": action_contract.get("applies_to") or action_contract.get("write_family") or "",
            }
        if not isinstance(card.get("response_contract"), dict):
            card["response_contract"] = {
                "applies_to": action_contract.get("applies_to"),
                "applies_when": action_contract.get("when") or action_contract.get("applies_when"),
                "good_shape_examples": action_contract.get("good_examples") or action_contract.get("good_shape_examples") or [],
                "bad_shape_examples": action_contract.get("bad_examples") or action_contract.get("bad_shape_examples") or [],
                "matched_write_summary": action_contract.get("matched_write_summary") or [],
                "unmatched_write_summary": action_contract.get("unmatched_write_summary") or [],
                "required_content": action_contract.get("required_content") or action_contract.get("required_shape") or action_contract.get("must_include") or action_contract.get("preserve") or action_contract.get("required_semantic_slots") or [],
                "avoid_content": action_contract.get("avoid_content") or action_contract.get("forbidden_shape") or action_contract.get("must_not_claim_or_do") or action_contract.get("avoid") or action_contract.get("must_not_do") or [],
                "verifier_feedback_seen": action_contract.get("observed_feedback") or action_contract.get("verifier_feedback") or action_contract.get("verifier_feedback_seen") or [],
            }
        if action_contract.get("state_transition") and not card.get("state_transition_rules"):
            card["state_transition_rules"] = list(action_contract.get("state_transition") or [])
    if isinstance(card.get("write_contract"), dict) and not isinstance(card.get("write_action_contract"), dict):
        card["write_action_contract"] = card["write_contract"]
    if isinstance(card.get("finalization_rule"), dict) and not isinstance(card.get("final_action_contract"), dict):
        rule = card["finalization_rule"]
        card["final_action_contract"] = {
            "when": rule.get("when") or "",
            "required_slots": list(rule.get("must_include") or []),
            "blocked_action": rule.get("blocked_action") or "",
            "missing_information": rule.get("missing_information") or "",
            "style": rule.get("blocked_branch_reporting") or "",
        }
        if rule.get("must_not_claim") and not card.get("common_logic_errors"):
            card["common_logic_errors"] = list(rule.get("must_not_claim") or [])
        if rule.get("must_include") and not card.get("finalization_conditions"):
            card["finalization_conditions"] = list(rule.get("must_include") or [])
    if isinstance(card.get("state_obligation"), dict) and not isinstance(card.get("obligation_lifecycle"), dict):
        obligation = card["state_obligation"]
        card["obligation_lifecycle"] = {
            "open_when": obligation.get("open_when") or [],
            "update_when": obligation.get("update_when") or [],
            "close_when": obligation.get("close_when") or [],
            "do_not_finalize_until": obligation.get("do_not_finalize_until") or [],
        }
    real_related_skills = {
        str(x)
        for x in (card.get("related_skills") or [])
        if re.match(r"^skill::skill_[a-f0-9]{12}$", str(x or ""))
    }
    function_roles = split_function_roles(card)
    function_role_plan = {field: function_roles[field] for field in SKILL_FUNCTION_ROLE_FIELDS}
    source_evidence = card.get("evidence") if isinstance(card.get("evidence"), dict) else {}
    evidence_payload = {
        "observed_feedback": _compact_list(
            source_evidence.get("observed_feedback") or source_evidence.get("verifier_feedback") or [],
            limit=MAX_VERIFIER_FEEDBACK_ITEMS,
            text_limit=260,
        ),
        "state_transition": _compact_list(
            source_evidence.get("state_transition") or source_evidence.get("state_transitions") or [],
            limit=MAX_RUNTIME_LIST_ITEMS,
            text_limit=260,
        ),
        "good_examples": _compact_list(
            source_evidence.get("good_examples") or source_evidence.get("passed_response_shapes") or [],
            limit=MAX_RESPONSE_EXAMPLES,
            text_limit=320,
        ),
        "bad_examples": _compact_list(
            source_evidence.get("bad_examples") or source_evidence.get("failed_response_shapes") or [],
            limit=MAX_RESPONSE_EXAMPLES,
            text_limit=320,
        ),
    }
    out = {
        "card_id": str(card.get("card_id") or ""),
        "title": compact_text(card.get("title") or "Untitled skill", limit=120),
        "memory_type": card.get("memory_type") if card.get("memory_type") in VALID_MEMORY_TYPES else "skill",
        "runtime_policy": card.get("runtime_policy") if card.get("runtime_policy") in VALID_RUNTIME_POLICIES else "exact_match_only",
        "support_level": card.get("support_level") if card.get("support_level") in {"single", "repeated", "broad"} else "single",
        "risk_level": card.get("risk_level") if card.get("risk_level") in VALID_RISK_LEVELS else None,
        "specificity": card.get("specificity") if card.get("specificity") in VALID_SPECIFICITY else None,
        "contrast_signal": card.get("contrast_signal") if card.get("contrast_signal") in VALID_CONTRAST_SIGNALS else "unknown",
        "task_category": _compact_list(card.get("task_category") or card.get("task_categories"), limit=MAX_APPLICABILITY_ITEMS),
        "task_pattern": compact_text(card.get("task_pattern") or "", limit=220),
        "retrieval_tags": normalize_retrieval_tags(card.get("retrieval_tags") or card.get("tags")),
        "applicability": normalize_applicability(card),
        "trigger": compact_text(card.get("trigger") or "", limit=520),
        "core_rule": compact_text(card.get("core_rule") or "", limit=520),
        "completion_condition": list_from_fields(
            card,
            "completion_condition",
            "completion_conditions",
            limit=MAX_RUNTIME_LIST_ITEMS,
        ),
        "failure_analysis": compact_text(card.get("failure_analysis") or "", limit=520),
        "verifier_feedback": list_from_fields(card, "verifier_feedback", limit=MAX_VERIFIER_FEEDBACK_ITEMS),
        "correct_reasoning_flow": list_from_fields(card, "correct_reasoning_flow", limit=MAX_RUNTIME_LIST_ITEMS),
        "success_patterns": list_from_fields(card, "success_patterns", "guidance", "do", limit=MAX_RUNTIME_LIST_ITEMS),
        "common_logic_errors": list_from_fields(card, "common_logic_errors", "avoid", limit=MAX_RUNTIME_LIST_ITEMS),
        "efficiency_tips": list_from_fields(card, "efficiency_tips", "efficiency", limit=MAX_RUNTIME_LIST_ITEMS),
        "recovery_actions": list_from_fields(card, "recovery_actions", "recovery", "recover", limit=MAX_RUNTIME_LIST_ITEMS),
        "preconditions_before_write": list_from_fields(card, "preconditions_before_write", limit=MAX_RUNTIME_LIST_ITEMS),
        "finalization_conditions": list_from_fields(card, "finalization_conditions", limit=MAX_RUNTIME_LIST_ITEMS),
        "final_action_contract": normalize_final_action_contract(card.get("final_action_contract")),
        "write_action_contract": normalize_write_action_contract(card.get("write_action_contract")),
        "response_examples": normalize_response_examples(card.get("response_examples")),
        "response_contract": normalize_response_contract(card.get("response_contract")),
        "evidence": evidence_payload,
        "state_transition_rules": list_from_fields(card, "state_transition_rules", limit=MAX_RUNTIME_LIST_ITEMS),
        "monitoring_bounds": list_from_fields(card, "monitoring_bounds", limit=MAX_RUNTIME_LIST_ITEMS),
        "obligation_lifecycle": normalize_obligation_lifecycle(card.get("obligation_lifecycle")),
        "function_role_plan": function_role_plan,
        "verification_reads": function_roles["verification_reads"],
        "candidate_building_reads": function_roles["candidate_building_reads"],
        "state_monitoring_reads": function_roles["state_monitoring_reads"],
        "required_downstream_writes": function_roles["required_downstream_writes"],
        "suspicious_or_failed_writes": function_roles["suspicious_or_failed_writes"],
        "finalization_tools": function_roles["finalization_tools"],
        "related_functions": function_roles["related_functions"],
        "direct_write_functions": function_roles["direct_write_functions"],
        "prerequisite_function_families": function_roles["prerequisite_function_families"],
        "example_functions": function_roles["example_functions"],
        "related_function_patterns": function_roles["related_function_patterns"],
        "related_skills": sorted(real_related_skills)[:20],
        "runtime_prompt_view": compact_text(card.get("runtime_prompt_view") or "", limit=600),
        "status": card.get("status") if card.get("status") in VALID_STATUSES else default_status,
        "confidence": card.get("confidence") if card.get("confidence") in VALID_CONFIDENCE else "low",
    }
    scope = str(card.get("scope") or "").strip()
    if scope in {"ability_universal", "scenario_family"}:
        out["scope"] = scope
    out["risk_level"] = out["risk_level"] or infer_risk_level(out)
    out["specificity"] = out["specificity"] or infer_specificity(out)
    if not out["task_category"]:
        out["task_category"] = out["applicability"].get("task_category") or []
    if out["task_category"] and not out["applicability"].get("task_category"):
        out["applicability"]["task_category"] = out["task_category"]
    if not out["runtime_prompt_view"]:
        pieces = []
        if out["trigger"]:
            pieces.append(f"When: {out['trigger']}")
        if out["failure_analysis"]:
            pieces.append("Failure mode: " + out["failure_analysis"])
        if out["core_rule"]:
            pieces.append("Core rule: " + out["core_rule"])
        if out["verifier_feedback"]:
            pieces.append("Verifier feedback: " + " ".join(out["verifier_feedback"][:1]))
        if out["correct_reasoning_flow"]:
            pieces.append("Flow: " + " ".join(out["correct_reasoning_flow"][:2]))
        if out["success_patterns"]:
            pieces.append("Do: " + " ".join(out["success_patterns"][:2]))
        if out["common_logic_errors"]:
            pieces.append("Avoid: " + " ".join(out["common_logic_errors"][:1]))
        if out["finalization_conditions"]:
            pieces.append("Finalize only after: " + " ".join(out["finalization_conditions"][:1]))
        if out["completion_condition"]:
            pieces.append("Complete when: " + " ".join(out["completion_condition"][:1]))
        contract_sentence = final_action_contract_sentence(out.get("final_action_contract"))
        if contract_sentence:
            pieces.append("Final response: " + contract_sentence)
        write_contract_sentence = write_action_contract_sentence(out.get("write_action_contract"))
        if write_contract_sentence:
            pieces.append("Write contract: " + write_contract_sentence)
        response_contract = response_contract_sentence(out.get("response_contract"))
        if response_contract:
            pieces.append("Response contract: " + response_contract)
        lifecycle = out.get("obligation_lifecycle") or {}
        if lifecycle.get("do_not_finalize_until"):
            pieces.append("Keep open: " + " ".join(lifecycle["do_not_finalize_until"][:1]))
        if out["state_transition_rules"]:
            pieces.append("On state change: " + " ".join(out["state_transition_rules"][:1]))
        if out["monitoring_bounds"]:
            pieces.append("Bound monitoring: " + " ".join(out["monitoring_bounds"][:1]))
        if out["recovery_actions"]:
            pieces.append("Recover: " + " ".join(out["recovery_actions"][:1]))
        out["runtime_prompt_view"] = compact_text(" ".join(pieces), limit=600)
    return out


def compact_runtime_skill_card(card: dict[str, Any]) -> dict[str, Any]:
    """Return the stable skill-card schema.

    Internal cards can stay rich while they are merged. The persisted bank keeps
    only fields with an active consumer: retrieval uses title/applies_when/tags,
    and runtime rendering turns the skill/evidence/functions fields into compact
    prompt text.
    """

    rich = normalize_runtime_card(card)
    source_evidence = card.get("evidence") if isinstance(card.get("evidence"), dict) else {}
    response_examples = normalize_response_examples(rich.get("response_examples"))
    skill_payload = {
        "core_rule": rich.get("core_rule") or "",
        "completion_condition": rich.get("completion_condition") or [],
        "success_contrast": rich.get("success_patterns") or [],
        "failure_contrast": rich.get("common_logic_errors") or [],
        "recovery": rich.get("recovery_actions") or [],
        "efficiency": rich.get("efficiency_tips") or [],
    }
    evidence_payload = {
        "observed_feedback": _compact_list(
            source_evidence.get("observed_feedback") or rich.get("verifier_feedback") or [],
            limit=MAX_VERIFIER_FEEDBACK_ITEMS,
            text_limit=260,
        ),
        "state_transition": _compact_list(
            source_evidence.get("state_transition") or rich.get("state_transition_rules") or [],
            limit=MAX_RUNTIME_LIST_ITEMS,
            text_limit=260,
        ),
        "good_examples": _compact_list(
            source_evidence.get("good_examples") or (response_examples or {}).get("passed") or [],
            limit=MAX_RESPONSE_EXAMPLES,
            text_limit=320,
        ),
        "bad_examples": _compact_list(
            source_evidence.get("bad_examples") or (response_examples or {}).get("failed") or [],
            limit=MAX_RESPONSE_EXAMPLES,
            text_limit=320,
        ),
    }
    tags = flatten_retrieval_tags(rich.get("retrieval_tags"))
    if not tags:
        tags = flatten_retrieval_tags(card.get("tags"))
    out = {
        "card_id": rich.get("card_id"),
        "title": rich.get("title"),
        "applies_when": rich.get("trigger"),
        "solves": rich.get("failure_analysis"),
        "tags": tags,
        "skill": skill_payload,
        "evidence": evidence_payload,
        "functions_used": sorted(all_card_functions(rich))[:MAX_EXAMPLE_FUNCTIONS],
    }
    scope = str(card.get("scope") or rich.get("scope") or "").strip()
    if scope in {"ability_universal", "scenario_family"}:
        out["scope"] = scope
    return out


def compact_skill_memory_bank(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [compact_runtime_skill_card(card) for card in cards if card.get("status") != "deprecated"]


def compact_skill_memory_meta(cards: list[dict[str, Any]], meta: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cards_by_id = {str(card.get("card_id")): normalize_runtime_card(card) for card in cards if card.get("card_id")}
    rows: list[dict[str, Any]] = []
    for row in meta:
        card_id = str(row.get("card_id") or "")
        card = cards_by_id.get(card_id, {})
        roles = split_function_roles(card)
        row_roles = row.get("function_roles") if isinstance(row.get("function_roles"), dict) else {}
        if not any(roles.get(field) for field in SKILL_FUNCTION_ROLE_FIELDS) and row_roles:
            roles = {field: list(row_roles.get(field) or []) for field in SKILL_FUNCTION_ROLE_FIELDS}
        observed = raw_merge_unique(row.get("observed_functions") or [], sorted(all_card_functions(card)), 500)
        rows.append(
            {
                "card_id": card_id,
                "support_level": support_level_for(row, card),
                "source_hashes": [str(x) for x in (row.get("source_hashes") or [])],
                "update_count": int(row.get("update_count") or 0),
                "case_support": row.get("case_support") or {},
                "status_history": row.get("status_history") or [],
                "helpful_count": int(row.get("helpful_count") or 0),
                "harmful_count": int(row.get("harmful_count") or 0),
                "status": card.get("status") or row.get("status"),
                "runtime_policy": card.get("runtime_policy") or row.get("runtime_policy"),
                "risk_level": card.get("risk_level") or row.get("risk_level"),
                "specificity": card.get("specificity") or row.get("specificity"),
                "contrast_signal": card.get("contrast_signal") or row.get("contrast_signal"),
                "confidence": card.get("confidence") or row.get("confidence"),
                "retrieval_tags": merge_retrieval_tags(card.get("retrieval_tags"), row.get("retrieval_tags")),
                "applicability": card.get("applicability") or row.get("applicability") or {},
                "function_roles": {field: roles.get(field) or [] for field in SKILL_FUNCTION_ROLE_FIELDS},
                "observed_functions": observed,
                "related_function_patterns": card.get("related_function_patterns") or row.get("related_function_patterns") or [],
                "example_functions": card.get("example_functions") or row.get("example_functions") or [],
                "prerequisite_function_families": card.get("prerequisite_function_families") or row.get("prerequisite_function_families") or [],
                "direct_write_functions": card.get("direct_write_functions") or row.get("direct_write_functions") or [],
                "final_action_contract": card.get("final_action_contract") or row.get("final_action_contract") or {},
                "write_action_contract": card.get("write_action_contract") or row.get("write_action_contract") or {},
                "response_contract": card.get("response_contract") or row.get("response_contract") or {},
                "verifier_feedback": card.get("verifier_feedback") or row.get("verifier_feedback") or [],
                "related_skills": card.get("related_skills") or row.get("related_skills") or [],
            }
        )
    return sorted(rows, key=lambda item: item.get("card_id") or "")


INDEX_TAG_ALIASES: dict[str, tuple[str, ...]] = {
    "messaging": ("message", "messaging", "chat", "conversation", "reply", "recipient"),
    "email": ("email", "mail", "inbox", "sender", "recipient", "reply"),
    "recipient": ("recipient", "roster", "contact list", "derived contact", "person", "people"),
    "identity_resolution": ("resolve", "lookup", "ambiguous", "null", "channel id", "user id", "contact id"),
    "write_verification": ("before messaging", "before sending", "before write", "side effect", "write", "send", "delete", "cancel", "order", "book"),
    "calendar": ("calendar", "event", "attendee", "meeting", "class", "deadline"),
    "time": ("wait", "deadline", "minute", "monitor", "poll", "notification", "due"),
    "shopping": ("shopping", "cart", "product", "discount", "coupon", "code", "checkout"),
    "cab": ("cab", "ride", "taxi", "pickup", "dropoff"),
    "availability": ("available", "availability", "becomes available", "newly available"),
    "pagination": ("pagination", "offset", "limit", "page", "scan"),
    "empty_recovery": ("empty", "no result", "no matching", "null lookup"),
    "finalization": ("finalize", "final answer", "notify user", "do not finalize"),
    "aggregation": ("count", "aggregate", "sum", "average", "rank", "most", "least"),
    "candidate_set": ("candidate set", "candidate", "eligible", "eligibility", "filtered candidates", "among"),
}

INDEX_APP_ALIASES: dict[str, tuple[str, ...]] = {
    "Calendar": ("calendar", "event", "meeting", "attendee", "class", "deadline"),
    "Contacts": ("contact", "contacts", "person", "people", "recipient", "roster"),
    "EmailClientV2": ("email", "mail", "inbox", "sender", "recipient"),
    "MessagingAppV2": ("message", "messaging", "chat", "conversation", "reply"),
    "Shopping": ("shopping", "cart", "product", "discount", "coupon", "checkout"),
    "CabApp": ("cab", "ride", "taxi"),
    "RentAFlat": ("rent", "property", "apartment", "listing"),
    "CityApp": ("city", "crime", "zip"),
    "SandboxLocalFileSystem": ("file", "folder", "document"),
    "AgentUserInterface": ("user", "final answer", "notify user"),
}

INDEX_STATE_ALIASES: dict[str, tuple[str, ...]] = {
    "write_intent_detected": ("before write", "before sending", "side effect", "send", "delete", "cancel", "order", "book", "checkout"),
    "ambiguous_lookup": ("ambiguous", "disambiguate", "multiple matches"),
    "null_lookup": ("null lookup", "lookup fails", "not found"),
    "empty_result": ("empty result", "no result", "no matching"),
    "pagination_incomplete": ("pagination", "offset", "page", "limit"),
    "date_window_ambiguous": ("date", "time window", "relative", "today", "tomorrow", "deadline"),
    "notification_received": ("notification", "reply", "incoming", "available"),
    "finalization_ready": ("finalize", "final answer", "notify user"),
    "write_target_unresolved": ("target unresolved", "recipient unresolved", "channel id", "identity"),
    "repeated_equivalent_call": ("repeated", "loop", "same query", "poll"),
}


def _index_contains(text: str, terms: Iterable[str]) -> bool:
    low = text.lower()
    for term in terms:
        needle = str(term or "").strip().lower()
        if not needle:
            continue
        # Avoid short alias leakage such as "cab" matching "applicability".
        if re.search(r"[a-z0-9_]", needle):
            pattern = r"(?<![a-z0-9_])" + re.escape(needle) + r"(?![a-z0-9_])"
            if re.search(pattern, low):
                return True
        elif needle in low:
            return True
    return False


def _index_value_text(value: Any) -> str:
    """Return value-only text for retrieval alias extraction.

    We intentionally ignore JSON field names here. Otherwise empty structural
    keys such as `candidate_building_reads` can falsely trigger semantic tags
    like `candidate_set`.
    """

    if isinstance(value, dict):
        return " ".join(_index_value_text(v) for v in value.values())
    if isinstance(value, list):
        return " ".join(_index_value_text(v) for v in value)
    return str(value or "")


def build_skill_retrieval_index(cards: list[dict[str, Any]], meta: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build retrieval-only projections for compact skill cards.

    The index is consumed by Python retrieval but is never injected into the
    agent prompt. It can therefore keep tags/apps/state triggers that would make
    runtime cards too noisy.
    """

    rich_by_id = {
        str(row.get("card_id")): row
        for row in (normalize_runtime_card(card) for card in cards)
        if row.get("card_id")
    }
    compact_cards = compact_skill_memory_bank(cards)
    meta_by_id = {str(row.get("card_id")): row for row in compact_skill_memory_meta(cards, meta) if row.get("card_id")}
    rows: list[dict[str, Any]] = []
    for card in compact_cards:
        card_id = str(card.get("card_id") or "")
        rich = rich_by_id.get(card_id, {})
        meta_row = meta_by_id.get(card_id, {})
        evidence_payload = {
            "observed_feedback": meta_row.get("verifier_feedback") or rich.get("verifier_feedback") or [],
            "state_transition": rich.get("state_transition_rules") or [],
            "good_examples": (rich.get("response_examples") or {}).get("passed") or [],
            "bad_examples": (rich.get("response_examples") or {}).get("failed") or [],
        }
        skill_payload = {
            "core_rule": rich.get("core_rule"),
            "completion_condition": rich.get("completion_condition"),
            "success_contrast": rich.get("success_patterns"),
            "failure_contrast": rich.get("common_logic_errors"),
            "recovery": rich.get("recovery_actions"),
            "efficiency": rich.get("efficiency_tips"),
        }
        text_payload = {
            "title": card.get("title"),
            "trigger": card.get("trigger"),
            "applies_when": card.get("trigger"),
            "solves": rich.get("failure_analysis"),
            "tags": meta_row.get("retrieval_tags") or rich.get("retrieval_tags"),
            "skill": skill_payload,
            "evidence": evidence_payload,
            "functions_used": rich.get("related_functions"),
            "do": card.get("do"),
            "avoid": card.get("avoid"),
            "recover": card.get("recover"),
            "runtime_prompt_view": card.get("runtime_prompt_view"),
            "response_examples": card.get("response_examples"),
            "response_contract": card.get("response_contract"),
            "retrieval_tags": meta_row.get("retrieval_tags"),
            "applicability": meta_row.get("applicability"),
            "observed_functions": meta_row.get("observed_functions"),
            "example_functions": meta_row.get("example_functions"),
            "meta_response_contract": meta_row.get("response_contract"),
        }
        text = _index_value_text(text_payload)
        functions = set(str(x) for x in (rich.get("related_functions") or []) if "." in str(x))
        functions.update(str(x) for x in (meta_row.get("observed_functions") or []) if "." in str(x))
        roles = meta_row.get("function_roles") if isinstance(meta_row.get("function_roles"), dict) else {}
        for values in roles.values():
            functions.update(str(x) for x in (values or []) if "." in str(x))
        functions.update(str(x) for x in (meta_row.get("example_functions") or []) if "." in str(x))
        functions.update(str(x) for x in (meta_row.get("direct_write_functions") or []) if "." in str(x))
        apps = {function_family(fn) for fn in functions}
        apps.update(str(x) for x in (meta_row.get("prerequisite_function_families") or []) if str(x))
        # Keep app/family scope grounded in observed role functions. Textual
        # aliases are useful tags, but using them to expand app scope makes
        # retrieval too broad after schema diet moved role metadata out of the
        # runtime card.
        if not apps:
            for app, aliases in INDEX_APP_ALIASES.items():
                if _index_contains(text, aliases):
                    apps.add(app)
        retrieval_tags = normalize_retrieval_tags(meta_row.get("retrieval_tags") or card.get("retrieval_tags"))
        explicit_tags = set(flatten_retrieval_tags(retrieval_tags))
        tags = {tag for tag, aliases in INDEX_TAG_ALIASES.items() if _index_contains(text, aliases)}
        tags.update(explicit_tags)
        state_triggers = {trigger for trigger, aliases in INDEX_STATE_ALIASES.items() if _index_contains(text, aliases)}
        applicability = meta_row.get("applicability") if isinstance(meta_row.get("applicability"), dict) else {}
        state_triggers.update(str(x) for x in (applicability.get("state_triggers") or []) if str(x))
        state_triggers.update(x for x in retrieval_tags.get("state", []) if x in VALID_STATE_TRIGGERS)
        negative_tags: set[str] = set()
        if apps and apps <= {"Calendar", "AgentUserInterface"}:
            negative_tags.update({"shopping_only", "cab_only"})
        if apps and apps <= {"Shopping", "AgentUserInterface"}:
            negative_tags.update({"calendar_only", "cab_only"})
        if apps and apps <= {"CabApp", "AgentUserInterface"}:
            negative_tags.update({"calendar_only", "shopping_only"})
        index_terms = [
            card.get("title"),
            card.get("trigger"),
            rich.get("failure_analysis"),
            json.dumps(skill_payload, ensure_ascii=False, sort_keys=True),
            json.dumps(evidence_payload, ensure_ascii=False, sort_keys=True),
            " ".join(card.get("do") or []),
            " ".join(card.get("avoid") or []),
            " ".join(card.get("recover") or []),
            card.get("runtime_prompt_view"),
            json.dumps(card.get("response_examples") or {}, ensure_ascii=False, sort_keys=True),
            json.dumps(card.get("response_contract") or {}, ensure_ascii=False, sort_keys=True),
            " ".join(sorted(tags)),
            json.dumps(retrieval_tags, ensure_ascii=False, sort_keys=True),
            " ".join(sorted(apps)),
            " ".join(sorted(functions)),
            " ".join(sorted(state_triggers)),
            write_action_contract_sentence(meta_row.get("write_action_contract")),
            final_action_contract_sentence(meta_row.get("final_action_contract")),
            response_contract_sentence(meta_row.get("response_contract")),
        ]
        rows.append(
            {
                "card_id": card_id,
                "index_text": compact_text(" ".join(str(x or "") for x in index_terms), limit=2200),
                "tags": sorted(tags),
                "retrieval_tags": retrieval_tags,
                "apps": sorted(apps),
                "function_families": sorted({function_family(fn) for fn in functions} | apps),
                "state_triggers": sorted(state_triggers),
                "negative_tags": sorted(negative_tags),
                "applicability": applicability,
                "task_category": applicability.get("task_category") or [],
                "runtime_policy": card.get("runtime_policy"),
                "status": card.get("status"),
                "memory_type": card.get("memory_type"),
            }
        )
    return sorted(rows, key=lambda item: item.get("card_id") or "")


def merge_unique(existing: Iterable[str], incoming: Iterable[str], limit: int) -> list[str]:
    out = []
    seen = set()
    for item in list(existing or []) + list(incoming or []):
        text = compact_text(item, limit=220)
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            out.append(text)
        if len(out) >= limit:
            break
    return out


def apply_skill_patches(
    bank: list[dict[str, Any]],
    meta: list[dict[str, Any]],
    patches: list[dict[str, Any]],
    *,
    task_index: int,
    task_case_type_value: str | None = None,
    source_hash_value: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    by_id = {str(card.get("card_id")): normalize_runtime_card(card) for card in bank if card.get("card_id")}
    meta_by_id = {str(row.get("card_id")): dict(row) for row in meta if row.get("card_id")}
    applied = []
    source_hash = source_hash_value if source_hash_value and re.fullmatch(r"[a-f0-9]{64}", source_hash_value) else stable_hash(["task_source", task_index, task_case_type_value or "unknown"])
    for patch_index, patch in enumerate(patches, start=1):
        op = str(patch.get("operation") or "NOOP")
        if op not in VALID_PATCH_OPS or op == "NOOP":
            applied.append({"operation": "NOOP", "reason": patch.get("reason") or "noop"})
            continue
        incoming = patch.get("new_or_updated_card") if isinstance(patch.get("new_or_updated_card"), dict) else {}
        target_id = str(patch.get("target_card_id") or incoming.get("card_id") or "")
        title_map = build_title_id_map(by_id.values())
        if target_id and target_id not in by_id:
            target_id = title_map.get(normalize_title(target_id)) or target_id
        raw_related_skills = list(incoming.get("related_skills") or [])
        unresolved: list[str] = []
        incoming = dict(incoming)
        incoming["related_skills"] = []
        incoming_functions = sorted(all_card_functions(incoming))
        if op == "ADD_RELATION" and not incoming and (not target_id or target_id not in by_id):
            applied.append({"operation": "ADD_RELATION", "reason": patch.get("reason"), "status": "graph_only"})
            continue
        if op == "ADD_CARD" or not target_id or target_id not in by_id:
            raw_new_id = str(incoming.get("card_id") or "")
            new_id = raw_new_id if re.match(r"^skill::skill_[a-f0-9]{12}$", raw_new_id) else new_skill_card_id(patch, task_index, patch_index, set(by_id))
            incoming["card_id"] = new_id
            status = incoming.get("status") or "candidate"
            if task_case_type_value == "all_failed":
                status = "needs_review"
            elif status == "active":
                status = "candidate"
            incoming["status"] = status
            card = normalize_runtime_card(incoming)
            by_id[new_id] = card
            title_map = build_title_id_map(by_id.values())
            resolved, unresolved = resolve_skill_refs(raw_related_skills, known_card_ids=set(by_id), title_to_card_id=title_map, self_card_id=new_id)
            if resolved:
                card["related_skills"] = resolved
                by_id[new_id] = normalize_runtime_card(card)
            meta_by_id[new_id] = {
                "card_id": new_id,
                "support_level": "single",
                "update_count": 1,
                "helpful_count": 0,
                "harmful_count": 0,
                "last_updated_task_index": task_index,
                "created_from_case_types": [task_case_type_value or "unknown"],
                "case_support": merge_case_support(None, task_case_type_value),
                "source_hashes": [source_hash],
                "observed_functions": incoming_functions,
                "retrieval_tags": card.get("retrieval_tags") or {},
                "write_action_contract": card.get("write_action_contract") or {},
                "final_action_contract": card.get("final_action_contract") or {},
                "response_contract": card.get("response_contract") or {},
                "status_history": [{"task_index": task_index, "status": card.get("status"), "operation": op}],
            }
            enforced = enforce_status_policy(card, meta_by_id[new_id], task_case_type_value=task_case_type_value)
            if enforced.get("status") != card.get("status"):
                meta_by_id[new_id]["status_history"] = (
                    meta_by_id[new_id]["status_history"]
                    + [{"task_index": task_index, "status": enforced.get("status"), "operation": "PYTHON_STATUS_POLICY"}]
                )[-50:]
            card = normalize_runtime_card(enforced)
            by_id[new_id] = card
            applied.append(
                {
                    "operation": "ADD_CARD",
                    "target_card_id": new_id,
                    "status_before": None,
                    "status_after": card.get("status"),
                    "reason": patch.get("reason"),
                    "unresolved_related_skills": unresolved,
                }
            )
            continue
        card = by_id[target_id]
        status_before = card.get("status")
        if op == "DEPRECATE":
            card["status"] = "deprecated"
        elif op == "MARK_NEEDS_REVIEW":
            card["status"] = "needs_review"
        else:
            inc = normalize_runtime_card({**card, **incoming}, default_status=card.get("status") or "candidate")
            card["title"] = inc["title"] or card["title"]
            card["memory_type"] = inc["memory_type"] or card["memory_type"]
            card["task_category"] = raw_merge_unique(card.get("task_category") or [], inc.get("task_category") or [], MAX_APPLICABILITY_ITEMS)
            card["task_pattern"] = inc.get("task_pattern") or card.get("task_pattern") or ""
            card["retrieval_tags"] = merge_retrieval_tags(card.get("retrieval_tags"), inc.get("retrieval_tags"))
            card["applicability"] = merge_applicability(card.get("applicability"), inc.get("applicability"))
            if op == "NARROW_TRIGGER" and inc["trigger"]:
                card["trigger"] = inc["trigger"]
            elif inc["trigger"] and len(inc["trigger"]) > len(card.get("trigger") or ""):
                card["trigger"] = inc["trigger"]
            if inc.get("core_rule"):
                card["core_rule"] = inc["core_rule"]
            card["completion_condition"] = merge_unique(
                card.get("completion_condition") or [],
                inc.get("completion_condition") or [],
                MAX_RUNTIME_LIST_ITEMS,
            )
            if inc.get("failure_analysis"):
                card["failure_analysis"] = inc["failure_analysis"]
            card["verifier_feedback"] = merge_unique(card.get("verifier_feedback") or [], inc.get("verifier_feedback") or [], MAX_VERIFIER_FEEDBACK_ITEMS)
            card["correct_reasoning_flow"] = merge_unique(card.get("correct_reasoning_flow") or [], inc.get("correct_reasoning_flow") or [], MAX_RUNTIME_LIST_ITEMS)
            card["success_patterns"] = merge_unique(card.get("success_patterns") or [], inc.get("success_patterns") or [], MAX_RUNTIME_LIST_ITEMS)
            card["common_logic_errors"] = merge_unique(card.get("common_logic_errors") or [], inc.get("common_logic_errors") or [], MAX_RUNTIME_LIST_ITEMS)
            card["recovery_actions"] = merge_unique(card.get("recovery_actions") or [], inc.get("recovery_actions") or [], MAX_RUNTIME_LIST_ITEMS)
            card["efficiency_tips"] = merge_unique(card.get("efficiency_tips") or [], inc.get("efficiency_tips") or [], MAX_RUNTIME_LIST_ITEMS)
            card["preconditions_before_write"] = merge_unique(card.get("preconditions_before_write") or [], inc.get("preconditions_before_write") or [], MAX_RUNTIME_LIST_ITEMS)
            card["finalization_conditions"] = merge_unique(card.get("finalization_conditions") or [], inc.get("finalization_conditions") or [], MAX_RUNTIME_LIST_ITEMS)
            card["final_action_contract"] = merge_final_action_contract(card.get("final_action_contract"), inc.get("final_action_contract"))
            card["write_action_contract"] = merge_write_action_contract(card.get("write_action_contract"), inc.get("write_action_contract"))
            card["response_examples"] = merge_response_examples(card.get("response_examples"), inc.get("response_examples"))
            card["response_contract"] = merge_response_contract(card.get("response_contract"), inc.get("response_contract"))
            card["state_transition_rules"] = merge_unique(card.get("state_transition_rules") or [], inc.get("state_transition_rules") or [], MAX_RUNTIME_LIST_ITEMS)
            card["monitoring_bounds"] = merge_unique(card.get("monitoring_bounds") or [], inc.get("monitoring_bounds") or [], MAX_RUNTIME_LIST_ITEMS)
            card["obligation_lifecycle"] = merge_obligation_lifecycle(card.get("obligation_lifecycle"), inc.get("obligation_lifecycle"))
            for field in SKILL_FUNCTION_ROLE_FIELDS:
                card[field] = raw_merge_unique(card.get(field) or [], inc.get(field) or [], MAX_EXAMPLE_FUNCTIONS)
            roles = split_function_roles(card)
            card.update(roles)
            card["function_role_plan"] = {field: card.get(field) or [] for field in SKILL_FUNCTION_ROLE_FIELDS}
            title_map = build_title_id_map(by_id.values())
            resolved, unresolved = resolve_skill_refs(
                list(card.get("related_skills") or []) + raw_related_skills,
                known_card_ids=set(by_id),
                title_to_card_id=title_map,
                self_card_id=target_id,
            )
            card["related_skills"] = sorted(resolved)[:25]
            if inc.get("runtime_prompt_view"):
                card["runtime_prompt_view"] = inc["runtime_prompt_view"]
            if inc.get("confidence") in VALID_CONFIDENCE:
                card["confidence"] = inc["confidence"]
            if inc.get("status") in VALID_STATUSES:
                card["status"] = inc["status"]
            if task_case_type_value == "all_failed" and card["status"] == "active":
                card["status"] = "needs_review"
        by_id[target_id] = normalize_runtime_card(card)
        meta_row = meta_by_id.setdefault(target_id, {"card_id": target_id, "update_count": 0})
        meta_row["update_count"] = int(meta_row.get("update_count") or 0) + 1
        meta_row["last_updated_task_index"] = task_index
        meta_row.setdefault("created_from_case_types", [])
        if task_case_type_value and task_case_type_value not in meta_row["created_from_case_types"]:
            meta_row["created_from_case_types"].append(task_case_type_value)
        meta_row["case_support"] = merge_case_support(meta_row.get("case_support"), task_case_type_value)
        meta_row.setdefault("source_hashes", [])
        meta_row["source_hashes"] = raw_merge_unique(meta_row["source_hashes"], [source_hash], 200)
        meta_row["observed_functions"] = raw_merge_unique(meta_row.get("observed_functions") or [], incoming_functions, 300)
        meta_row["retrieval_tags"] = merge_retrieval_tags(meta_row.get("retrieval_tags"), by_id[target_id].get("retrieval_tags"))
        meta_row["write_action_contract"] = merge_write_action_contract(meta_row.get("write_action_contract"), by_id[target_id].get("write_action_contract"))
        meta_row["final_action_contract"] = merge_final_action_contract(meta_row.get("final_action_contract"), by_id[target_id].get("final_action_contract"))
        meta_row["response_contract"] = merge_response_contract(meta_row.get("response_contract"), by_id[target_id].get("response_contract"))
        meta_row.setdefault("status_history", [])
        meta_row["status_history"] = (meta_row["status_history"] + [{"task_index": task_index, "status": by_id[target_id].get("status"), "operation": op}])[-50:]
        meta_row["support_level"] = support_level_for(meta_row, by_id[target_id])
        enforced = enforce_status_policy(by_id[target_id], meta_row, task_case_type_value=task_case_type_value)
        if enforced.get("status") != by_id[target_id].get("status"):
            by_id[target_id] = normalize_runtime_card(enforced)
            meta_row["status_history"] = (
                meta_row["status_history"]
                + [
                    {
                        "task_index": task_index,
                        "status": by_id[target_id].get("status"),
                        "operation": "PYTHON_STATUS_POLICY",
                    }
                ]
            )[-50:]
        applied_row = {
            "operation": op,
            "target_card_id": target_id,
            "status_before": status_before,
            "status_after": by_id[target_id].get("status"),
            "reason": patch.get("reason"),
        }
        if unresolved:
            applied_row["unresolved_related_skills"] = unresolved
        applied.append(applied_row)
    resolved_bank, related_warnings = resolve_bank_related_skills(sorted(by_id.values(), key=lambda c: c.get("card_id") or ""))
    for warning in related_warnings:
        applied.append({"operation": "RELATED_SKILL_RESOLUTION_WARNING", **warning})
    refreshed_meta = refresh_skill_meta_support(resolved_bank, sorted(meta_by_id.values(), key=lambda c: c.get("card_id") or ""))
    resolved_bank = sync_skill_cards_with_meta(resolved_bank, refreshed_meta, task_case_type_value=task_case_type_value)
    return (resolved_bank, refreshed_meta, applied)


def render_runtime_view(cards: list[dict[str, Any]], *, include_candidate: bool = False) -> list[dict[str, Any]]:
    rows = []
    for card in cards:
        status = card.get("status")
        if status == "deprecated":
            continue
        if status == "needs_review":
            continue
        if status == "candidate" and not include_candidate:
            continue
        rows.append(compact_runtime_skill_card(card))
    return rows


def find_forbidden_keys(obj: Any, path: str = "$") -> list[str]:
    hits = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key) in FORBIDDEN_RUNTIME_KEYS:
                hits.append(f"{path}.{key}")
            hits.extend(find_forbidden_keys(value, f"{path}.{key}"))
    elif isinstance(obj, list):
        for idx, value in enumerate(obj):
            hits.extend(find_forbidden_keys(value, f"{path}[{idx}]"))
    return hits


def runtime_card_validation_errors(
    card: dict[str, Any],
    valid_functions: set[str] | None = None,
    valid_skill_ids: set[str] | None = None,
) -> list[str]:
    errors: list[str] = []
    extra_fields = set(card) - RUNTIME_SKILL_ALLOWED_KEYS
    if extra_fields:
        errors.append("fields outside runtime skill-card schema: " + ", ".join(sorted(extra_fields)[:12]))
    if not str(card.get("card_id") or "").startswith("skill::"):
        errors.append("card_id must start with skill::")
    if not str(card.get("title") or "").strip():
        errors.append("missing title")
    if not str(card.get("applies_when") or "").strip():
        errors.append("missing applies_when")
    if not str(card.get("solves") or "").strip():
        errors.append("missing solves")
    if not isinstance(card.get("tags"), list):
        errors.append("tags must be a list")
    if not isinstance(card.get("functions_used"), list):
        errors.append("functions_used must be a list")
    if valid_functions is not None:
        for tool in card.get("functions_used") or []:
            if str(tool) not in valid_functions:
                errors.append(f"functions_used references unknown function: {tool}")
    skill = card.get("skill")
    if not isinstance(skill, dict):
        errors.append("skill must be a dict")
    else:
        list_fields = ("completion_condition", "success_contrast", "failure_contrast", "recovery", "efficiency")
        for field_name in list_fields:
            if not isinstance(skill.get(field_name), list):
                errors.append(f"skill.{field_name} must be a list")
            elif len(skill.get(field_name) or []) > MAX_RUNTIME_LIST_ITEMS:
                errors.append(f"skill.{field_name} has more than {MAX_RUNTIME_LIST_ITEMS} items")
        if not str(skill.get("core_rule") or "").strip() and not any(skill.get(field_name) for field_name in list_fields):
            errors.append("skill has no actionable content")
    evidence = card.get("evidence")
    if not isinstance(evidence, dict):
        errors.append("evidence must be a dict")
    else:
        for field_name in ("observed_feedback", "state_transition", "good_examples", "bad_examples"):
            if not isinstance(evidence.get(field_name), list):
                errors.append(f"evidence.{field_name} must be a list")
    forbidden = find_forbidden_keys(card)
    if forbidden:
        errors.append("forbidden runtime keys: " + ", ".join(forbidden[:5]))
    text = json.dumps(card, ensure_ascii=False)
    if re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text):
        errors.append("raw email-like value")
    if re.search(r"\b[a-f0-9]{8}-[a-f0-9-]{8,}\b", text, re.IGNORECASE):
        errors.append("raw uuid-like value")
    return errors


def runtime_card_validation_warnings(
    card: dict[str, Any],
    meta_row: dict[str, Any] | None = None,
    valid_functions: set[str] | None = None,
) -> list[str]:
    warnings: list[str] = []
    if len(json.dumps(card, ensure_ascii=False)) > 2400:
        warnings.append("skill card is large for runtime memory")
    if len(card.get("tags") or []) < 2:
        warnings.append("few retrieval tags")
    support = (meta_row or {}).get("support_level")
    runtime_policy = card.get("runtime_policy")
    if card.get("status") == "active" and support == "single" and runtime_policy == "default_retrieval":
        warnings.append("single-source active card uses default_retrieval")
    if (
        card.get("status") == "active"
        and support == "single"
        and (meta_row or {}).get("risk_level") == "high"
        and runtime_policy == "default_retrieval"
    ):
        warnings.append("single-source high-risk write guidance uses default_retrieval")
    if (
        card.get("status") == "active"
        and support == "single"
        and card.get("memory_type") == "principle"
        and (meta_row or {}).get("specificity") == "broad"
        and runtime_policy == "default_retrieval"
    ):
        warnings.append("broad principle has single support and default_retrieval")
    if card.get("status") == "active" and meta_row and all_failed_case_only(meta_row) and not (card.get("avoid") or card.get("recover")):
        warnings.append("active all_failed-derived card is not phrased as avoid/recovery/diagnostic")
    if meta_row and meta_row.get("support_level") == "broad":
        source_count = len({str(x) for x in (meta_row.get("source_hashes") or []) if str(x).strip()})
        if source_count < 5 and not (source_count >= 3 and len(card_domains(card)) >= 2):
            warnings.append("support_level broad with insufficient source or cross-context support")
    case_support = meta_row.get("case_support") if isinstance(meta_row, dict) else {}
    if isinstance(case_support, dict):
        if int(case_support.get("mixed_success_failure") or 0) > 0 and not card.get("avoid"):
            warnings.append("mixed_success_failure card lacks avoid guidance")
        if int(case_support.get("all_success_efficiency_gap") or 0) > 0 and not card.get("do"):
            warnings.append("all_success_efficiency_gap card lacks do guidance")
        if int(case_support.get("self_recovery") or 0) > 0 and not card.get("recover"):
            warnings.append("self_recovery card lacks recover guidance")
    return warnings


def meta_validation_errors(row: dict[str, Any], card: dict[str, Any] | None = None) -> list[str]:
    errors: list[str] = []
    source_hashes = [str(x) for x in (row.get("source_hashes") or [])]
    for source_hash in source_hashes:
        if PLACEHOLDER_RE.search(source_hash):
            errors.append("source_hash contains placeholder")
        if not re.fullmatch(r"[a-f0-9]{64}", source_hash):
            errors.append("source_hash is not a raw 64-char sha256")
    expected = support_level_for(row, card)
    if row.get("support_level") != expected:
        errors.append(f"support_level should be {expected}")
    if len(set(source_hashes)) > 1 and row.get("support_level") == "single":
        errors.append("support_level single with multiple source_hashes")
    case_support = row.get("case_support")
    if case_support is not None:
        if not isinstance(case_support, dict):
            errors.append("case_support must be an object")
        else:
            for key in CASE_SUPPORT_KEYS:
                try:
                    int(case_support.get(key) or 0)
                except Exception:
                    errors.append(f"case_support.{key} must be an integer")
    return errors


def graph_validation_errors(
    edge: dict[str, Any],
    valid_skill_ids: set[str],
    bank_by_id: dict[str, dict[str, Any]] | None = None,
    *,
    active_only: bool = False,
) -> list[str]:
    errors: list[str] = []
    if not str(edge.get("edge_id") or "").startswith("edge::"):
        errors.append("edge_id must start with edge::")
    if edge.get("from_card_id") not in valid_skill_ids:
        errors.append("unknown from_card_id")
    if edge.get("to_card_id") not in valid_skill_ids:
        errors.append("unknown to_card_id")
    if edge.get("relation") not in VALID_GRAPH_RELATIONS:
        errors.append("invalid relation")
    if edge.get("status") not in VALID_STATUSES:
        errors.append("invalid status")
    if edge.get("confidence") not in VALID_CONFIDENCE:
        errors.append("invalid confidence")
    if bank_by_id:
        from_status = bank_by_id.get(str(edge.get("from_card_id")), {}).get("status")
        to_status = bank_by_id.get(str(edge.get("to_card_id")), {}).get("status")
        expected = edge_status_from_endpoints(bank_by_id, str(edge.get("from_card_id")), str(edge.get("to_card_id")))
        if edge.get("status") != expected:
            errors.append(f"edge.status should be {expected} for endpoint statuses {from_status}/{to_status}")
        if edge.get("status") == "active" and (from_status != "active" or to_status != "active"):
            errors.append("edge.status active but endpoint is not active")
        if active_only and (from_status != "active" or to_status != "active" or edge.get("status") != "active"):
            errors.append("active graph contains non-active edge or endpoint")
    return errors
