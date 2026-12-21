#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from function_memory_utils import read_jsonl, write_json, write_jsonl


ENVIRONMENT_ONLY_TOOLS = {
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

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"\+?\d[\d\s().-]{6,}\d")
CONTEXTUAL_NAME_RE = re.compile(
    r"\b(?:to|from|by|with|for|sender|recipient|contact|attendee|friend|colleague|reply to|sent by)\s+"
    r"([A-Z][A-Za-zÀ-ÖØ-öø-ÿ'-]+(?:\s+[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'-]+){0,3})"
)
DYNAMIC_KEY_RE = re.compile(r"^(?:[a-f0-9]{16,64}|[A-Za-z0-9_-]{24,}|<RECORD_ID>|<DYNAMIC_KEY>)$", re.IGNORECASE)
DATETIME_RE = re.compile(r"\b20\d{2}-\d{1,2}-\d{1,2}[ T]\d{1,2}:\d{2}(?::\d{2})?\b")
DATE_ONLY_RE = re.compile(r"\b20\d{2}-\d{1,2}-\d{1,2}\b")
TIME_ONLY_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AP]M)?\b", re.IGNORECASE)
DATE_TIME_KEY_RE = re.compile(
    r"(?:^|[_\-.])(?:date|time|datetime|timestamp|start|end|start_date|end_date|start_time|end_time|start_datetime|end_datetime)(?:$|[_\-.])",
    re.IGNORECASE,
)
PHONE_CORRUPTION_RE = re.compile(r"<PHONE>(?::|-|T)")


def add(rows: list[dict[str, Any]], severity: str, code: str, message: str, where: str, **extra: Any) -> None:
    rows.append({"severity": severity, "code": code, "message": message, "where": where, **extra})


def iter_steps(record: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for turn in record.get("turns") or []:
        if not isinstance(turn, dict):
            continue
        for step in turn.get("steps") or []:
            if isinstance(step, dict):
                out.append(step)
    return out


def mask_datetime_like(text: str) -> str:
    text = DATETIME_RE.sub("<DATE_OR_TIME>", text)
    text = DATE_ONLY_RE.sub("<DATE_OR_TIME>", text)
    text = TIME_ONLY_RE.sub("<DATE_OR_TIME>", text)
    text = re.sub(r"\b[a-f0-9]{8}-[a-f0-9-]{8,}\b", "<ID>", text, flags=re.IGNORECASE)
    text = re.sub(r"\b[a-f0-9]{16,64}\b", "<ID>", text, flags=re.IGNORECASE)
    return text


def has_raw_phone_pattern(text: str) -> bool:
    scrubbed = mask_datetime_like(text)
    return bool(PHONE_RE.search(scrubbed))


def iter_corruption_paths(value: Any, path: str = "$"):
    if isinstance(value, dict):
        for key, item in value.items():
            key_s = str(key)
            yield from iter_corruption_paths(item, f"{path}.{key_s}")
            if DATE_TIME_KEY_RE.search(key_s) and "<PHONE>" in str(item):
                yield f"{path}.{key_s}", str(item)[:300], "date_time_key_contains_phone_placeholder"
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            yield from iter_corruption_paths(item, f"{path}[{idx}]")
    else:
        text = str(value)
        if PHONE_CORRUPTION_RE.search(text):
            yield path, text[:300], "phone_placeholder_corrupts_datetime_or_id"


def validate_audit(records: list[dict[str, Any]], errors: list[dict[str, Any]], warnings: list[dict[str, Any]]) -> dict[str, Any]:
    actor_counts: Counter[str] = Counter()
    actor_source_counts: Counter[str] = Counter()
    env_tool_counts: Counter[str] = Counter()
    agent_tool_counts: Counter[str] = Counter()
    env_event_count = 0
    agent_step_count = 0
    task_name_warnings = 0

    for idx, record in enumerate(records, start=1):
        where_record = f"audit[{idx}]/{record.get('trajectory_id') or record.get('scenario_id')}"
        agent_seq = set(str(x) for x in record.get("agent_tool_sequence") or [])
        env_seq = set(str(x) for x in record.get("environment_event_sequence") or [])
        qualified_agent = set(str(x) for x in record.get("qualified_agent_functions") or [])
        qualified_env = set(str(x) for x in record.get("qualified_environment_functions") or [])

        for tool in sorted(agent_seq & set(ENVIRONMENT_ONLY_TOOLS)):
            add(errors, "error", "ENV_TOOL_IN_AGENT_SEQUENCE", "Environment-only tool appears in agent_tool_sequence.", where_record, tool=tool)
        for tool in sorted(qualified_agent & set(ENVIRONMENT_ONLY_TOOLS)):
            add(errors, "error", "ENV_TOOL_IN_QUALIFIED_AGENT_FUNCTIONS", "Environment-only tool appears in qualified_agent_functions.", where_record, tool=tool)
        for tool in sorted(qualified_agent & qualified_env):
            add(warnings, "warning", "AGENT_ENV_FUNCTION_INTERSECTION", "Same function appears in both agent and environment qualified sets.", where_record, tool=tool)

        task = record.get("task") if isinstance(record.get("task"), dict) else {}
        task_learning = str(task.get("task_for_learning_text") or task.get("task_for_learning_deidentified") or "")
        if EMAIL_RE.search(task_learning) or has_raw_phone_pattern(task_learning):
            add(errors, "error", "TASK_LEARNING_PRIVATE_VALUE", "task_for_learning_text contains raw email or phone pattern.", where_record)
        for path, excerpt, reason in iter_corruption_paths(record, where_record):
            add(errors, "error", "DATETIME_PHONE_CORRUPTION", "LLM-facing normalized audit contains datetime/ID corrupted by PHONE placeholder.", path, reason=reason, excerpt=excerpt)
        name_match = CONTEXTUAL_NAME_RE.search(task_learning)
        if name_match:
            task_name_warnings += 1
            add(
                warnings,
                "warning",
                "TASK_LEARNING_POSSIBLE_NAME_LEAK",
                "task_for_learning_text contains a contextual capitalized name-like phrase. This is allowed for prompt input but final memory must generalize it.",
                where_record,
                excerpt=name_match.group(0),
            )
        if re.search(r"\b(?:product|item|variant|purchase|buy|order)\b", task_learning, re.I) and "<PERSON" in task_learning:
            add(
                warnings,
                "warning",
                "TASK_PRODUCT_AS_PERSON_POSSIBLE",
                "Product/item context still contains PERSON placeholder; consider PRODUCT_TEXT/TITLE_TEXT/JOB_TITLE role placeholders.",
                where_record,
            )

        for step in iter_steps(record):
            tool = str(step.get("tool") or "")
            actor = str(step.get("actor") or "")
            actor_counts[actor or "missing"] += 1
            actor_source_counts[str(step.get("actor_source") or "missing")] += 1
            where = f"{where_record}/gstep_{step.get('global_step_id')}"
            if not actor:
                add(errors, "error", "MISSING_ACTOR", "Normalized step is missing actor.", where, tool=tool)
            raw_event_id = str(step.get("raw_event_id") or "")
            if raw_event_id.startswith("Event-ENV") and actor != "environment":
                add(errors, "error", "ENV_EVENT_NOT_ENVIRONMENT", "Event-ENV step is not marked as environment.", where, tool=tool, raw_event_id=raw_event_id, actor=actor)
            if raw_event_id.startswith("Event-ENV") and step.get("is_agent_observed_action") is True:
                add(errors, "error", "ENV_EVENT_AGENT_OBSERVED", "Event-ENV step is marked as agent observed.", where, tool=tool, raw_event_id=raw_event_id)
            if tool in ENVIRONMENT_ONLY_TOOLS and step.get("is_agent_observed_action") is True:
                add(errors, "error", "ENV_ONLY_TOOL_AGENT_OBSERVED", "Environment-only tool is marked as agent observed.", where, tool=tool)
            if step.get("is_environment_event") is True:
                env_event_count += 1
                env_tool_counts[tool] += 1
            if step.get("is_agent_observed_action") is True:
                agent_step_count += 1
                agent_tool_counts[tool] += 1
            if actor not in {"agent", "environment", "user_interface"}:
                add(warnings, "warning", "UNKNOWN_ACTOR", "Actor is not one of agent/environment/user_interface.", where, tool=tool, actor=actor)

        if not env_seq <= set(str(s.get("tool")) for s in iter_steps(record) if s.get("is_environment_event")):
            add(warnings, "warning", "ENV_SEQUENCE_NOT_EXPLAINED_BY_STEPS", "environment_event_sequence has entries not found on environment steps.", where_record)
        if not agent_seq <= set(str(s.get("tool")) for s in iter_steps(record) if s.get("is_agent_observed_action")):
            add(warnings, "warning", "AGENT_SEQUENCE_NOT_EXPLAINED_BY_STEPS", "agent_tool_sequence has entries not found on agent steps.", where_record)

    return {
        "trajectory_count": len(records),
        "agent_step_count": agent_step_count,
        "environment_event_count": env_event_count,
        "actor_counts": dict(actor_counts),
        "actor_source_counts": dict(actor_source_counts),
        "top_agent_tools": dict(agent_tool_counts.most_common(20)),
        "top_environment_tools": dict(env_tool_counts.most_common(20)),
        "task_possible_name_leak_warning_count": task_name_warnings,
    }


def validate_function_observations(rows: list[dict[str, Any]], errors: list[dict[str, Any]], warnings: list[dict[str, Any]]) -> dict[str, Any]:
    env_leaks = 0
    suspicious_tools = 0
    missing_actor_fields = 0
    tool_counts: Counter[str] = Counter()
    for idx, row in enumerate(rows, start=1):
        tool = str(row.get("tool") or "")
        where = f"function_observations[{idx}]/{row.get('observation_id') or tool}"
        tool_counts[tool] += 1
        if row.get("is_environment_event") is True or row.get("actor") == "environment":
            env_leaks += 1
            add(errors, "error", "FUNCTION_OBSERVATION_ENV_LEAK", "Function observation contains environment event.", where, tool=tool)
        if row.get("is_agent_observed_action") is False:
            env_leaks += 1
            add(errors, "error", "FUNCTION_OBSERVATION_NOT_AGENT", "Function observation is not agent-observed.", where, tool=tool)
        if tool in ENVIRONMENT_ONLY_TOOLS:
            suspicious_tools += 1
            add(errors, "error", "FUNCTION_OBSERVATION_ENV_ONLY_TOOL", "Function observation includes environment-only tool.", where, tool=tool)
        if "actor" not in row or "is_agent_observed_action" not in row:
            missing_actor_fields += 1
            add(warnings, "warning", "FUNCTION_OBSERVATION_MISSING_ACTOR_FIELDS", "Function observation lacks explicit actor fields.", where, tool=tool)
        for path, excerpt, reason in iter_corruption_paths(row, where):
            add(errors, "error", "DATETIME_PHONE_CORRUPTION", "Function observation contains datetime/ID corrupted by PHONE placeholder.", path, tool=tool, reason=reason, excerpt=excerpt)
    return {
        "function_observation_count": len(rows),
        "environment_leak_count": env_leaks,
        "environment_only_tool_count": suspicious_tools,
        "missing_actor_field_count": missing_actor_fields,
        "top_function_observation_tools": dict(tool_counts.most_common(20)),
    }


def validate_task_packets(packets: list[dict[str, Any]], errors: list[dict[str, Any]], warnings: list[dict[str, Any]]) -> dict[str, Any]:
    dynamic_object_field_warnings = 0
    env_span_errors = 0
    old_empty_collection_warnings = 0
    for idx, packet in enumerate(packets, start=1):
        where_packet = f"task_packets[{idx}]/{packet.get('packet_id')}"
        for path, excerpt, reason in iter_corruption_paths(packet, where_packet):
            add(errors, "error", "DATETIME_PHONE_CORRUPTION", "Task contrast packet contains datetime/ID corrupted by PHONE placeholder.", path, reason=reason, excerpt=excerpt)
        observed_env = set(str(x) for x in packet.get("observed_environment_functions") or [])
        observed_agent = set(str(x) for x in packet.get("observed_agent_functions") or [])
        for tool in sorted(observed_agent & set(ENVIRONMENT_ONLY_TOOLS)):
            add(errors, "error", "PACKET_ENV_TOOL_IN_OBSERVED_AGENT", "Task packet observed_agent_functions contains environment-only tool.", where_packet, tool=tool)
        for tool in sorted(observed_agent & observed_env):
            add(warnings, "warning", "PACKET_AGENT_ENV_FUNCTION_INTERSECTION", "Task packet has function in both observed_agent_functions and observed_environment_functions.", where_packet, tool=tool)
        for traj_index, traj in enumerate(packet.get("trajectories") or [], start=1):
            traj_env = set(str(x) for x in traj.get("observed_environment_functions") or [])
            for span_index, span in enumerate(traj.get("span_sequence") or [], start=1):
                if span.get("actor_scope") != "agent":
                    env_span_errors += 1
                    add(errors, "error", "PACKET_SPAN_NOT_AGENT_SCOPED", "Task contrast span is not actor_scope=agent.", f"{where_packet}/traj_{traj_index}/span_{span_index}")
                for tool in span.get("tools") or []:
                    tool = str(tool)
                    if tool in ENVIRONMENT_ONLY_TOOLS or tool in traj_env:
                        env_span_errors += 1
                        add(errors, "error", "PACKET_SPAN_ENV_TOOL", "Task contrast span includes environment-only/environment-observed tool.", f"{where_packet}/traj_{traj_index}/span_{span_index}", tool=tool)
                for summary_index, summary in enumerate(span.get("result_summaries") or [], start=1):
                    schema = summary.get("result_schema") if isinstance(summary, dict) else {}
                    if not isinstance(schema, dict):
                        continue
                    for field in schema.get("object_fields") or []:
                        if DYNAMIC_KEY_RE.fullmatch(str(field).strip("$.[]")):
                            dynamic_object_field_warnings += 1
                            add(
                                warnings,
                                "warning",
                                "PACKET_DYNAMIC_OBJECT_FIELD",
                                "Task packet result_schema.object_fields contains dynamic/hash-like key.",
                                f"{where_packet}/traj_{traj_index}/span_{span_index}/summary_{summary_index}",
                                field=field,
                            )
                    for coll in schema.get("record_collections") or []:
                        if isinstance(coll, dict) and not coll.get("fields"):
                            old_empty_collection_warnings += 1
                            add(
                                warnings,
                                "warning",
                                "PACKET_EMPTY_FIELD_COLLECTION",
                                "Task packet record_collections contains empty fields; prefer metadata/nested_lists/key hints.",
                                f"{where_packet}/traj_{traj_index}/span_{span_index}/summary_{summary_index}",
                            )
    return {
        "task_packet_count": len(packets),
        "dynamic_object_field_warning_count": dynamic_object_field_warnings,
        "env_span_error_count": env_span_errors,
        "old_empty_collection_warning_count": old_empty_collection_warnings,
    }


def write_report(path: Path, summary: dict[str, Any], errors: list[dict[str, Any]], warnings: list[dict[str, Any]]) -> None:
    lines = [
        "# Normalized Architecture Validation Report",
        "",
        "## Summary",
        "",
        f"- validation: {'pass' if not errors else 'fail'}",
        f"- errors: {len(errors)}",
        f"- warnings: {len(warnings)}",
        "",
        "## Counts",
        "",
    ]
    for key, value in summary.items():
        lines.append(f"- {key}: `{json.dumps(value, ensure_ascii=False, sort_keys=True)}`")
    lines.extend(["", "## Error Samples", ""])
    for row in errors[:20]:
        lines.append(f"- `{row.get('code')}` at `{row.get('where')}`: {row.get('message')}")
    if not errors:
        lines.append("- none")
    lines.extend(["", "## Warning Samples", ""])
    for row in warnings[:30]:
        lines.append(f"- `{row.get('code')}` at `{row.get('where')}`: {row.get('message')}")
    if not warnings:
        lines.append("- none")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate actor/source split, deidentification, and task-packet schema cleanliness.")
    parser.add_argument("--audit", required=True)
    parser.add_argument("--function-observations")
    parser.add_argument("--task-packets")
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--report-md", required=True)
    parser.add_argument("--errors-jsonl")
    parser.add_argument("--warnings-jsonl")
    args = parser.parse_args()

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"schema_version": "normalized_architecture_validation_v1"}

    audit_records = read_jsonl(Path(args.audit))
    summary["audit"] = validate_audit(audit_records, errors, warnings)
    if args.function_observations:
        summary["function_observations"] = validate_function_observations(read_jsonl(Path(args.function_observations)), errors, warnings)
    if args.task_packets:
        summary["task_packets"] = validate_task_packets(read_jsonl(Path(args.task_packets)), errors, warnings)

    summary["validation"] = "pass" if not errors else "fail"
    summary["error_count"] = len(errors)
    summary["warning_count"] = len(warnings)
    summary["error_counts_by_code"] = dict(Counter(str(row.get("code")) for row in errors))
    summary["warning_counts_by_code"] = dict(Counter(str(row.get("code")) for row in warnings))

    write_json(Path(args.summary_json), summary)
    write_report(Path(args.report_md), summary, errors, warnings)
    if args.errors_jsonl:
        write_jsonl(Path(args.errors_jsonl), errors)
    if args.warnings_jsonl:
        write_jsonl(Path(args.warnings_jsonl), warnings)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
