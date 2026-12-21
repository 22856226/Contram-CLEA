#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha1, sha256
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


ABILITIES = {"execution", "search", "ambiguity", "adaptability", "time"}
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"\+?\d[\d\s().-]{6,}\d")
UUID_RE = re.compile(r"\b[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}\b", re.IGNORECASE)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_hash(obj: Any) -> str:
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":"))
    return sha256(text.encode("utf-8")).hexdigest()


def stable_id(prefix: str, *parts: Any, length: int = 12) -> str:
    raw = "||".join(json.dumps(p, ensure_ascii=False, sort_keys=True, default=str) for p in parts)
    return f"{prefix}_{sha1(raw.encode('utf-8')).hexdigest()[:length]}"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8", errors="ignore"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def estimated_tokens(obj: Any) -> int:
    import math

    return math.ceil(len(json.dumps(obj, ensure_ascii=False, default=str)) / 4)


def discover_scenario_dirs(root: Path) -> list[Path]:
    return sorted({p.parent for p in root.rglob("result.json") if (p.parent / "events.jsonl").exists() and (p.parent / "trace.jsonl").exists()})


def infer_ability(path: Path, record: dict[str, Any] | None = None) -> str | None:
    for key in ("ability", "capability"):
        if record and record.get(key):
            return str(record[key])
    for part in path.parts:
        if part in ABILITIES:
            return part
    condition = str(record.get("condition") if record else "")
    for ability in ABILITIES:
        if f":{ability}:" in condition or condition.endswith(f":{ability}") or condition.startswith(f"{ability}:"):
            return ability
    return None


def infer_model_from_dir(path: Path) -> str:
    low = str(path).lower()
    if "gpt55" in low or "gpt-5.5" in low:
        return "GPT55"
    if "deepseek" in low:
        return "deepseek"
    if "claude" in low or "sonnet" in low:
        return "claude_sonnet"
    return "unknown"


def trajectory_steps(record: dict[str, Any]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for turn in record.get("turns") or []:
        if isinstance(turn, dict):
            steps.extend(step for step in turn.get("steps") or [] if isinstance(step, dict))
    return steps


def compact_result_collections(result: dict[str, Any]) -> list[dict[str, Any]]:
    compact = []
    signature_collections = {
        item.get("path_template"): item
        for item in ((result.get("schema_signature") or {}).get("collections") or [])
        if isinstance(item, dict)
    }
    for item in result.get("collections") or []:
        if not isinstance(item, dict):
            continue
        path = item.get("path") or "$"
        path_template = item.get("path_template") or None
        if path_template is None:
            for sig_path in signature_collections:
                if sig_path == path or sig_path.replace("[]", "") == str(path).replace("[]", ""):
                    path_template = sig_path
                    break
        path_template = path_template or str(path)
        compact.append(
            {
                "path_template": path_template,
                "returned_count": item.get("returned_count"),
                "fields": item.get("fields") or [],
                "sample_records_deidentified": item.get("records_compact_deidentified") or [],
            }
        )
    return compact


def compact_result_scalars(result: dict[str, Any]) -> list[dict[str, Any]]:
    compact = []
    for item in result.get("scalars") or []:
        if not isinstance(item, dict):
            continue
        compact.append(
            {
                "path_template": item.get("path_template") or item.get("path") or "$",
                "kind": item.get("kind") or "unknown",
                "value": item.get("value"),
            }
        )
    return compact


def result_status(result: dict[str, Any]) -> str:
    status = str(result.get("status") or "unknown")
    kind = str(result.get("kind") or "unknown")
    if status == "error":
        return "error"
    if kind == "null":
        return "ok_null"
    if kind == "dict" and not (result.get("top_level_keys") or []):
        return "empty_dict"
    if kind == "list" and "0 items" in str(result.get("summary") or ""):
        return "empty_collection"
    for coll in result.get("collections") or []:
        try:
            if int(coll.get("returned_count") or 0) > 0:
                return "ok_payload"
        except Exception:
            pass
    if status == "empty":
        if kind == "dict":
            return "empty_dict"
        if kind == "list":
            return "empty_collection"
        return "ok_null" if kind == "null" else "unknown"
    if status == "ok":
        return "ok_payload"
    return "unknown"


def build_audit_record(scenario_dir: Path, condition: str | None = None, ability: str | None = None) -> dict[str, Any]:
    from rtm_gaia2.hierarchical_memory import normalize_scenario_dir_hierarchical, task_for_learning_deidentified, task_for_learning_text

    condition = condition or "audit_reference"
    record = normalize_scenario_dir_hierarchical(scenario_dir, condition=condition, include_legacy_inferred=False)
    record.pop("llm_learning_view", None)
    record["schema_version"] = "audit_normalized_trajectory_observed_v2"
    record["ability"] = ability or infer_ability(scenario_dir, record)
    record["capability"] = record["ability"]
    record["model"] = record.get("model") or infer_model_from_dir(scenario_dir)
    task = record.setdefault("task", {})
    raw_task = task.get("resolved_user_request_raw") or task.get("initial_user_message") or record.get("task_text") or ""
    task_learning = task_for_learning_text(raw_task)
    task["task_for_learning_text"] = task_learning
    task["task_for_learning_deidentified"] = task_for_learning_deidentified(raw_task)
    task["sanitization_policy"] = "raw_or_lightly_sanitized_for_llm"
    # Keep the user-event projection aligned with the same light sanitization policy.
    for turn in record.get("turns") or []:
        user_event = turn.get("user_event") if isinstance(turn, dict) else None
        if isinstance(user_event, dict) and user_event.get("content_raw"):
            user_event["content_for_llm"] = task_for_learning_text(str(user_event.get("content_raw") or ""))
    evaluation = record.get("evaluation") if isinstance(record.get("evaluation"), dict) else {}
    derived = evaluation.get("derived") if isinstance(evaluation.get("derived"), dict) else {}
    if evaluation.get("success") is True:
        derived["outcome"] = "pass"
        derived["failure_mode"] = None
        evaluation["derived"] = derived
    for step in trajectory_steps(record):
        args = step.get("args") if isinstance(step.get("args"), dict) else {}
        args.setdefault("grouping_canonical", args.get("canonical"))
        result = step.get("result") if isinstance(step.get("result"), dict) else {}
        if "schema_signature" not in result:
            from rtm_gaia2.hierarchical_memory import result_schema_signature

            result["schema_signature"] = result_schema_signature(result)
    record["normalization_policy"] = {
        **(record.get("normalization_policy") or {}),
        "audit_file_embeds_llm_learning_view": False,
        "audit_schema_version": "audit_normalized_trajectory_observed_v2",
    }
    return record


def build_audit_jsonl(input_roots: list[Path], output: Path, condition: str = "audit_reference") -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for root in input_roots:
        for scenario_dir in discover_scenario_dirs(root):
            ability = infer_ability(scenario_dir)
            cond = f"{condition}:{ability or 'unknown'}:{infer_model_from_dir(scenario_dir)}"
            records.append(build_audit_record(scenario_dir, condition=cond, ability=ability))
    write_jsonl(output, records)
    return records


def extract_function_observations(audit_records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    for tr in audit_records:
        steps = trajectory_steps(tr)
        by_gstep = {step.get("global_step_id"): step for step in steps}
        task = tr.get("task") if isinstance(tr.get("task"), dict) else {}
        evaluation = tr.get("evaluation") if isinstance(tr.get("evaluation"), dict) else {}
        derived = evaluation.get("derived") if isinstance(evaluation.get("derived"), dict) else {}
        for step in steps:
            if step.get("is_agent_observed_action") is False:
                continue
            tool = step.get("tool")
            if not tool or "." not in str(tool):
                continue
            app, function = str(tool).split(".", 1)
            args = step.get("args") if isinstance(step.get("args"), dict) else {}
            result = step.get("result") if isinstance(step.get("result"), dict) else {}
            gstep = int(step.get("global_step_id") or 0)
            prev_steps = [by_gstep.get(i) for i in range(max(1, gstep - 3), gstep)]
            next_steps = [by_gstep.get(i) for i in range(gstep + 1, gstep + 4)]
            window = [s for s in prev_steps + [step] + next_steps if isinstance(s, dict)]
            observation = {
                "observation_id": f"{tr.get('trajectory_id')}::gstep_{gstep}",
                "trajectory_id": tr.get("trajectory_id"),
                "scenario_id": tr.get("scenario_id"),
                "ability": tr.get("ability") or tr.get("capability"),
                "model": tr.get("model"),
                "condition": tr.get("condition"),
                "task_for_learning_deidentified": task.get("task_for_learning_deidentified")
                or task.get("resolved_user_request_deidentified")
                or "",
                "task_for_learning_text": task.get("task_for_learning_text")
                or task.get("task_for_learning_deidentified")
                or task.get("resolved_user_request_deidentified")
                or "",
                "sanitization_policy": task.get("sanitization_policy") or "raw_or_lightly_sanitized_for_llm",
                "time_context": tr.get("time_context") or {},
                "trajectory_success": evaluation.get("success"),
                "reward": evaluation.get("reward"),
                "failure_reasons_deidentified": evaluation.get("failure_reasons_deidentified") or [],
                "derived_failure_mode": derived.get("failure_mode"),
                "parsed_failure_signals": evaluation.get("parsed_failure_signals") or {},
                "tool": str(tool),
                "app": app,
                "function": function,
                "event_kind": step.get("event_kind") or "OTHER",
                "actor": step.get("actor"),
                "actor_source": step.get("actor_source"),
                "is_agent_observed_action": step.get("is_agent_observed_action"),
                "is_environment_event": step.get("is_environment_event"),
                "is_write": bool(step.get("is_write")),
                "turn_id": step.get("turn_id"),
                "global_step_id": gstep,
                "source_event_index": step.get("source_event_index"),
                "args_deidentified": args.get("deidentified"),
                "args_for_llm": args.get("for_llm") or args.get("deidentified"),
                "args_canonical": args.get("canonical"),
                "args_grouping_canonical": args.get("grouping_canonical") or args.get("canonical"),
                "arg_keys": args.get("arg_keys") or [],
                "enum_values_observed": enum_values_observed(args.get("grouping_canonical") or args.get("canonical")),
                "result_status": result_status(result),
                "result_kind": result.get("kind") or "unknown",
                "result_schema_signature": result.get("schema_signature") or {},
                "result_summary": result.get("summary") or "",
                "result_summary_for_llm": result.get("summary") or "",
                "result_collections_compact": compact_result_collections(result),
                "result_scalars_compact": compact_result_scalars(result),
                "local_context": {
                    "previous_tools": [str(s.get("tool")) for s in prev_steps if isinstance(s, dict) and s.get("tool")],
                    "next_tools": [str(s.get("tool")) for s in next_steps if isinstance(s, dict) and s.get("tool")],
                    "window_steps": [
                        {
                            "global_step_id": s.get("global_step_id"),
                            "tool": s.get("tool"),
                            "args_grouping_canonical": ((s.get("args") or {}).get("grouping_canonical") if isinstance(s.get("args"), dict) else None),
                            "result_status": result_status(s.get("result") or {}) if isinstance(s.get("result"), dict) else "unknown",
                        }
                        for s in window
                    ],
                },
                "evidence_ref": {
                    "trajectory_id": tr.get("trajectory_id"),
                    "global_step_id": gstep,
                    "source_event_index": step.get("source_event_index"),
                },
            }
            observations.append(observation)
    return observations


def enum_values_observed(args_grouping_canonical: Any) -> dict[str, list[Any]]:
    if not isinstance(args_grouping_canonical, dict):
        return {}
    blocked_exact = {
        "path",
        "path1",
        "path2",
        "file",
        "filename",
        "file_path",
        "local_path",
        "directory",
        "dir",
        "folder_path",
        "email_id",
        "event_id",
        "contact_id",
        "product_id",
        "item_id",
        "apartment_id",
        "ride_id",
        "user_id",
        "id",
        "query",
        "title",
        "subject",
        "body",
        "content",
        "description",
        "message",
    }
    blocked_suffixes = ("_id", "_ids", "_path")
    enums: dict[str, list[Any]] = {}
    for key, value in args_grouping_canonical.items():
        key_lower = str(key).lower()
        if key_lower in blocked_exact or any(key_lower.endswith(suffix) for suffix in blocked_suffixes):
            continue
        if key_lower in {"address", "location"} and isinstance(value, str) and ("," in value or any(ch.isdigit() for ch in value)):
            continue
        if isinstance(value, str) and ("/" in value or "\\" in value or value.startswith("~")):
            continue
        if isinstance(value, (str, bool)) and not (isinstance(value, str) and value.startswith("<")):
            enums[str(key)] = [value]
    return enums


def tool_dir_name(tool: str) -> str:
    if "." in tool:
        app, function = tool.split(".", 1)
        return f"{re.sub(r'[^A-Za-z0-9_]+', '_', app).strip('_')}__{re.sub(r'[^A-Za-z0-9_]+', '_', function).strip('_')}"
    return re.sub(r"[^A-Za-z0-9_]+", "_", tool).strip("_")


def strip_pagination(args: Any) -> Any:
    if not isinstance(args, dict):
        return args
    return {k: v for k, v in args.items() if str(k).lower() not in {"offset", "page", "page_offset"}}


def call_group_key(obs: dict[str, Any]) -> tuple[str, str, str, str]:
    args = obs.get("args_grouping_canonical")
    if isinstance(args, dict) and any(str(k).lower() in {"offset", "page", "page_offset"} for k in args):
        args = strip_pagination(args)
    schema_hash = ((obs.get("result_schema_signature") or {}).get("hash")) or stable_hash(obs.get("result_schema_signature") or {})
    return (
        str(obs.get("tool")),
        json.dumps(args, ensure_ascii=False, sort_keys=True, default=str),
        str(obs.get("result_status") or "unknown"),
        str(schema_hash),
    )


def pattern_type_for(group: list[dict[str, Any]]) -> str:
    first = group[0]
    if first.get("result_status") == "error":
        return "error"
    if first.get("result_status") == "ok_null" and first.get("is_write"):
        return "ok_null_side_effect"
    if first.get("result_status") == "empty_collection":
        return "empty_collection_probe"
    if first.get("result_status") == "empty_dict":
        return "empty_dict"
    if first.get("is_write") and len(group) > 1:
        return "batch_write"
    args_seen = [obs.get("args_grouping_canonical") for obs in group]
    if any(isinstance(args, dict) and any(str(k).lower() in {"offset", "page", "page_offset"} for k in args) for args in args_seen):
        return "pagination"
    args0 = args_seen[0] if isinstance(args_seen[0], dict) else {}
    repeated_lookup_placeholders = {"<ID>", "<ZIP_CODE>", "<PERSON_OR_CONTACT>"}
    if len(group) > 1 and isinstance(args0, dict) and any(
        isinstance(v, str) and v in repeated_lookup_placeholders for v in args0.values()
    ):
        return "repeated_lookup"
    return "single_call"


def summarize_call_group(group: list[dict[str, Any]]) -> dict[str, Any]:
    first = group[0]
    tool = str(first.get("tool"))
    args_examples = []
    for obs in group[:5]:
        example = obs.get("args_for_llm") or obs.get("args_deidentified")
        if example not in args_examples:
            args_examples.append(example)
    arg_keys = sorted({str(k) for obs in group for k in (obs.get("arg_keys") or [])})
    enum_values: dict[str, set[str]] = defaultdict(set)
    for obs in group:
        for key, values in (obs.get("enum_values_observed") or {}).items():
            for value in values:
                enum_values[str(key)].add(str(value))
    offsets_seen = []
    page_sizes_seen = []
    returned_count_total = 0
    total_count_values_seen = set()
    target_examples = []
    target_arg_keys = []
    for obs in group:
        args = obs.get("args_for_llm") if isinstance(obs.get("args_for_llm"), dict) else obs.get("args_deidentified") if isinstance(obs.get("args_deidentified"), dict) else {}
        grouping_args = obs.get("args_grouping_canonical") if isinstance(obs.get("args_grouping_canonical"), dict) else {}
        if "offset" in grouping_args:
            offsets_seen.append(grouping_args.get("offset"))
        if "limit" in grouping_args:
            page_sizes_seen.append(grouping_args.get("limit"))
        for coll in obs.get("result_collections_compact") or []:
            try:
                returned_count_total += int(coll.get("returned_count") or 0)
            except Exception:
                pass
        for scalar in obs.get("result_scalars_compact") or []:
            if str(scalar.get("path_template")).lower().endswith("total") or "total" in str(scalar.get("path_template")).lower():
                total_count_values_seen.add(str(scalar.get("value")))
        if obs.get("is_write"):
            for key, value in args.items():
                if str(key).endswith("_id") or str(key) in {"id", "email_id", "event_id", "apartment_id", "product_id"}:
                    target_arg_keys.append(str(key))
                    if value not in target_examples:
                        target_examples.append(value)
    result_status_counts = Counter(str(obs.get("result_status") or "unknown") for obs in group)
    success_counts = Counter(str(obs.get("trajectory_success")) for obs in group)
    result_schema = first.get("result_schema_signature") or {}
    refs = [obs.get("evidence_ref") for obs in group if obs.get("evidence_ref")]
    call_group = {
        "call_group_id": stable_id("cg", tool, call_group_key(first)),
        "pattern_type": pattern_type_for(group),
        "tool": tool,
        "args_grouping_canonical": strip_pagination(first.get("args_grouping_canonical"))
        if pattern_type_for(group) == "pagination"
        else first.get("args_grouping_canonical"),
        "args_for_llm_examples": args_examples,
        "arg_keys_seen": arg_keys,
        "enum_values_seen": {k: sorted(v) for k, v in sorted(enum_values.items())},
        "call_count": len(group),
        "trajectory_count": len({obs.get("trajectory_id") for obs in group}),
        "success_counts": dict(success_counts),
        "result_status_counts": dict(result_status_counts),
        "pagination": {
            "is_pagination": pattern_type_for(group) == "pagination",
            "offsets_seen": sorted(set(str(x) for x in offsets_seen)),
            "page_sizes_seen": sorted(set(str(x) for x in page_sizes_seen)),
            "returned_count_total": returned_count_total,
            "total_count_values_seen": sorted(total_count_values_seen),
        },
        "write_side_effects": {
            "is_write": bool(first.get("is_write")),
            "distinct_target_count": len({json.dumps(x, ensure_ascii=False, sort_keys=True, default=str) for x in target_examples}),
            "target_arg_keys": sorted(set(target_arg_keys)),
            "target_examples_deidentified": target_examples[:20],
        },
        "result_schema_signature": result_schema,
        "result_collections_summary": first.get("result_collections_compact") or [],
        "result_scalars_summary": first.get("result_scalars_compact") or [],
        "task_context_examples": [
            {
                "trajectory_id": obs.get("trajectory_id"),
                "ability": obs.get("ability"),
                "success": obs.get("trajectory_success"),
                "task_for_learning_text": obs.get("task_for_learning_text") or obs.get("task_for_learning_deidentified"),
                "failure_reasons_deidentified": obs.get("failure_reasons_deidentified") or [],
                "local_context": obs.get("local_context"),
                "evidence_ref": obs.get("evidence_ref"),
            }
            for obs in group[:5]
        ],
        "evidence_refs": refs[:200],
    }
    return call_group


def build_delta_evidence(
    observations: list[dict[str, Any]],
    evidence_batch_id: str,
    task_count: int | None = None,
) -> list[dict[str, Any]]:
    by_tool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for obs in observations:
        if obs.get("tool"):
            by_tool[str(obs["tool"])].append(obs)
    deltas: list[dict[str, Any]] = []
    for tool, tool_obs in sorted(by_tool.items()):
        app, function = tool.split(".", 1) if "." in tool else (tool, "")
        by_group: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for obs in tool_obs:
            by_group[call_group_key(obs)].append(obs)
        call_groups = [summarize_call_group(group) for _, group in sorted(by_group.items(), key=lambda item: json.dumps(item[0]))]
        trajectories = sorted({str(obs.get("trajectory_id")) for obs in tool_obs})
        success_trajectories = {str(obs.get("trajectory_id")) for obs in tool_obs if obs.get("trajectory_success") is True}
        failure_trajectories = {str(obs.get("trajectory_id")) for obs in tool_obs if obs.get("trajectory_success") is False}
        result_schemas = {(obs.get("result_schema_signature") or {}).get("hash"): obs.get("result_schema_signature") for obs in tool_obs}
        failure_contexts = [
            {
                "trajectory_id": obs.get("trajectory_id"),
                "failure_reasons_deidentified": obs.get("failure_reasons_deidentified") or [],
                "derived_failure_mode": obs.get("derived_failure_mode"),
                "parsed_failure_signals": obs.get("parsed_failure_signals") or {},
                "evidence_ref": obs.get("evidence_ref"),
            }
            for obs in tool_obs
            if obs.get("trajectory_success") is False or obs.get("derived_failure_mode")
        ]
        delta = {
            "evidence_batch_id": evidence_batch_id,
            "target_tool": tool,
            "app": app,
            "function": function,
            "batch_scope": {
                "task_count": task_count or len({obs.get("scenario_id") for obs in tool_obs}),
                "trajectory_count": len(trajectories),
                "trajectory_ids": trajectories,
                "abilities_seen": sorted({str(obs.get("ability")) for obs in tool_obs if obs.get("ability")}),
                "models_seen": sorted({str(obs.get("model")) for obs in tool_obs if obs.get("model")}),
            },
            "aggregate_stats_delta": {
                "call_count": len(tool_obs),
                "trajectory_count": len(trajectories),
                "success_trajectory_count": len(success_trajectories),
                "failure_trajectory_count": len(failure_trajectories),
                "write_call_count": sum(1 for obs in tool_obs if obs.get("is_write")),
                "read_call_count": sum(1 for obs in tool_obs if not obs.get("is_write")),
                "distinct_arg_signature_count": len(by_group),
                "distinct_result_schema_count": len([k for k in result_schemas if k]),
            },
            "call_groups_delta": call_groups,
            "failure_contexts_delta": failure_contexts[:200],
            "nearby_tool_patterns_delta": nearby_patterns(tool_obs),
            "result_contracts_seen_delta": [schema for schema in result_schemas.values() if schema],
            "evidence_refs_sample": [obs.get("evidence_ref") for obs in tool_obs[:50] if obs.get("evidence_ref")],
            "observations_delta": tool_obs,
        }
        deltas.append(delta)
    return deltas


def nearby_patterns(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counter: Counter[str] = Counter()
    examples: dict[str, dict[str, Any]] = {}
    for obs in observations:
        ctx = obs.get("local_context") or {}
        pattern = {
            "previous_tools": ctx.get("previous_tools") or [],
            "tool": obs.get("tool"),
            "next_tools": ctx.get("next_tools") or [],
        }
        key = json.dumps(pattern, ensure_ascii=False, sort_keys=True)
        counter[key] += 1
        examples[key] = pattern
    return [{**examples[key], "count": count} for key, count in counter.most_common(20)]


def merge_deltas_into_store(deltas: list[dict[str, Any]], store: Path) -> None:
    store.mkdir(parents=True, exist_ok=True)
    for delta in deltas:
        tool = str(delta.get("target_tool"))
        tool_dir = store / tool_dir_name(tool)
        tool_dir.mkdir(parents=True, exist_ok=True)
        batch_id = str(delta.get("evidence_batch_id") or stable_id("batch", delta))
        write_json(tool_dir / "batch_deltas" / f"{batch_id}.delta.json", delta)
        append_jsonl(tool_dir / "observations.jsonl", delta.get("observations_delta") or [])
        append_jsonl(tool_dir / "grouped_call_patterns.jsonl", delta.get("call_groups_delta") or [])
        append_jsonl(tool_dir / "failure_contexts.jsonl", delta.get("failure_contexts_delta") or [])
        write_json(tool_dir / "result_contracts_seen.json", {"schemas": delta.get("result_contracts_seen_delta") or []})
        refresh_aggregate_stats(tool_dir, tool)


def refresh_aggregate_stats(tool_dir: Path, tool: str) -> None:
    observations = read_jsonl(tool_dir / "observations.jsonl")
    trajectories = {obs.get("trajectory_id") for obs in observations}
    success = {obs.get("trajectory_id") for obs in observations if obs.get("trajectory_success") is True}
    failure = {obs.get("trajectory_id") for obs in observations if obs.get("trajectory_success") is False}
    stats = {
        "target_tool": tool,
        "call_count": len(observations),
        "trajectory_count": len(trajectories),
        "success_trajectory_count": len(success),
        "failure_trajectory_count": len(failure),
        "write_call_count": sum(1 for obs in observations if obs.get("is_write")),
        "read_call_count": sum(1 for obs in observations if not obs.get("is_write")),
        "abilities_seen": sorted({str(obs.get("ability")) for obs in observations if obs.get("ability")}),
        "models_seen": sorted({str(obs.get("model")) for obs in observations if obs.get("model")}),
        "evidence_store_hash": stable_hash([obs.get("observation_id") for obs in observations]),
        "last_updated": utc_now(),
    }
    write_json(tool_dir / "aggregate_stats.json", stats)


def load_store_tool_dirs(store: Path) -> list[Path]:
    return sorted([p for p in store.iterdir() if p.is_dir()]) if store.exists() else []


def build_final_evidence_package(tool_dir: Path, max_groups: int = 80, max_observations: int = 40) -> dict[str, Any]:
    stats = read_json(tool_dir / "aggregate_stats.json") if (tool_dir / "aggregate_stats.json").exists() else {}
    groups = read_jsonl(tool_dir / "grouped_call_patterns.jsonl")
    observations = read_jsonl(tool_dir / "observations.jsonl")
    failures = read_jsonl(tool_dir / "failure_contexts.jsonl")
    contracts = read_json(tool_dir / "result_contracts_seen.json") if (tool_dir / "result_contracts_seen.json").exists() else {"schemas": []}
    groups_sorted = sorted(groups, key=lambda g: int(g.get("call_count") or 0), reverse=True)
    package = {
        "target_tool": stats.get("target_tool") or tool_dir.name.replace("__", "."),
        "aggregate_stats": stats,
        "grouped_call_patterns": groups_sorted[:max_groups],
        "result_contracts_seen": contracts,
        "failure_contexts": failures[:80],
        "representative_observations": observations[:max_observations],
        "evidence_refs": [
            obs.get("evidence_ref") for obs in observations[:200] if obs.get("evidence_ref")
        ],
        "packaging": {
            "estimated_tokens": None,
            "groups_total": len(groups),
            "observations_total": len(observations),
            "truncated_groups": len(groups) > max_groups,
            "truncated_observations": len(observations) > max_observations,
        },
    }
    package["packaging"]["estimated_tokens"] = estimated_tokens(package)
    return package


def contains_raw_private_values(text: str) -> bool:
    if EMAIL_RE.search(text) or UUID_RE.search(text):
        return True
    scrubbed = re.sub(r"\b[a-f0-9]{32,128}\b", "<HASH>", text, flags=re.IGNORECASE)
    scrubbed = re.sub(r"\b20\d{2}-\d{1,2}-\d{1,2}[ T]\d{1,2}:\d{2}(?::\d{2})?\b", "<DATE_OR_TIME>", scrubbed)
    scrubbed = re.sub(r"\b20\d{2}-\d{1,2}-\d{1,2}\b", "<DATE_OR_TIME>", scrubbed)
    scrubbed = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AP]M)?\b", "<DATE_OR_TIME>", scrubbed, flags=re.IGNORECASE)
    for match in PHONE_RE.finditer(scrubbed):
        value = match.group(0)
        if re.fullmatch(r"20\d{2}-\d{2}-\d{2}", value):
            continue
        if re.fullmatch(r"\d+\.\d+", value):
            continue
        digits = re.findall(r"\d", value)
        if len(digits) >= 8:
            return True
    return False


def normalize_result_field_name_for_validation(value: Any) -> str:
    text = str(value).strip()
    if ":" in text:
        head, tail = text.split(":", 1)
        if head.strip() and len(head.strip().split()) == 1 and tail.strip():
            return head.strip()
    return text


def result_field_is_allowed(field: str, allowed_fields: set[str], collection_path: str | None = None) -> bool:
    if not field or field.startswith("<"):
        return True
    if field in allowed_fields:
        return True
    if collection_path:
        full_path = f"{collection_path}.{field}"
        if full_path in allowed_fields:
            return True
    if ".<DYNAMIC_KEY>" in field:
        prefix = field.split(".<DYNAMIC_KEY>", 1)[0]
        if prefix in allowed_fields:
            return True
        if collection_path and f"{collection_path}.{field}" in allowed_fields:
            return True
    return False


def validate_card(card: dict[str, Any], evidence_refs: set[tuple[str, int]], allowed_args: set[str], allowed_fields: set[str]) -> list[str]:
    errors: list[str] = []
    tool = card.get("tool")
    allowed_top_level = {
        "card_id",
        "tool",
        "app",
        "function",
        "what_it_does",
        "arguments",
        "returns",
        "usage_rules",
        "common_mistakes",
        "side_effects",
    }
    extra_top_level = sorted(set(card) - allowed_top_level)
    if extra_top_level:
        errors.append(f"fields outside runtime function-card schema: {extra_top_level}")
    if card.get("card_id") != f"function::{tool}":
        errors.append("card_id is not exactly function::App.function")
    if not tool or "." not in str(tool):
        errors.append("unqualified tool key")
    serialized = json.dumps(card, ensure_ascii=False)
    if contains_raw_private_values(serialized):
        errors.append("card leaks raw private value pattern")
    forbidden_runtime_keys = {
        "evidence_refs",
        "evidence_ref",
        "trajectory_id",
        "trajectory_ids",
        "scenario_id",
        "scenario_ids",
        "global_step_id",
        "source_event_index",
        "raw_judge_feedback",
        "raw_llm_output",
        "prompt_rendered",
        "validation_self_check",
        "brief_evidence_assessment",
        "rejected_or_uncertain_claims",
    }
    leaked_keys = sorted(recursive_card_keys(card) & forbidden_runtime_keys)
    if leaked_keys:
        errors.append(f"runtime card contains debug/evidence keys: {leaked_keys}")
    arg_contract = card.get("argument_contract") if isinstance(card.get("argument_contract"), dict) else {}
    mentioned_args = set()
    if arg_contract:
        for section in ("required_args", "optional_args"):
            for item in arg_contract.get(section) or []:
                if isinstance(item, dict) and item.get("name"):
                    mentioned_args.add(str(item["name"]))
    else:
        for item in card.get("arguments") or []:
            if isinstance(item, dict) and item.get("name"):
                extra_arg_keys = sorted(set(item) - {"name", "meaning", "value_form"})
                if extra_arg_keys:
                    errors.append(f"argument contains fields outside runtime schema: {extra_arg_keys}")
                mentioned_args.add(str(item["name"]))
    unsupported_args = mentioned_args - allowed_args
    if unsupported_args:
        errors.append(f"unsupported argument names: {sorted(unsupported_args)}")
    result_contract = card.get("result_contract") if isinstance(card.get("result_contract"), dict) else {}
    unsupported_fields = {
        field
        for field in (normalize_result_field_name_for_validation(x) for x in result_contract.get("top_level_keys") or [])
        if not result_field_is_allowed(field, allowed_fields)
    }
    for coll in result_contract.get("collections") or []:
        if isinstance(coll, dict):
            collection_path = str(coll.get("path_template") or "")
            for raw_field in coll.get("fields") or []:
                field = normalize_result_field_name_for_validation(raw_field)
                if not result_field_is_allowed(field, allowed_fields, collection_path):
                    unsupported_fields.add(field)
    if unsupported_fields:
        errors.append(f"unsupported result fields: {sorted(unsupported_fields)[:20]}")
    refs = collect_evidence_refs(card)
    missing = [ref for ref in refs if ref not in evidence_refs]
    if missing:
        errors.append(f"missing evidence refs: {missing[:5]}")
    return errors


def recursive_card_keys(value: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            keys.add(str(key))
            keys.update(recursive_card_keys(item))
    elif isinstance(value, list):
        for item in value:
            keys.update(recursive_card_keys(item))
    return keys


def collect_evidence_refs(obj: Any) -> set[tuple[str, int]]:
    refs: set[tuple[str, int]] = set()
    if isinstance(obj, dict):
        if "trajectory_id" in obj and "global_step_id" in obj:
            try:
                refs.add((str(obj["trajectory_id"]), int(obj["global_step_id"])))
            except Exception:
                pass
        for value in obj.values():
            refs.update(collect_evidence_refs(value))
    elif isinstance(obj, list):
        for item in obj:
            refs.update(collect_evidence_refs(item))
    return refs


def evidence_sets_from_store(store: Path) -> tuple[set[tuple[str, int]], dict[str, set[str]], dict[str, set[str]]]:
    refs: set[tuple[str, int]] = set()
    args_by_tool: dict[str, set[str]] = defaultdict(set)
    fields_by_tool: dict[str, set[str]] = defaultdict(set)
    for tool_dir in load_store_tool_dirs(store):
        stats_path = tool_dir / "aggregate_stats.json"
        stats = read_json(stats_path) if stats_path.exists() else {}
        tool = str(stats.get("target_tool") or tool_dir.name.replace("__", "."))
        for obs in read_jsonl(tool_dir / "observations.jsonl"):
            ref = obs.get("evidence_ref") or {}
            if ref.get("trajectory_id") and ref.get("global_step_id") is not None:
                refs.add((str(ref.get("trajectory_id")), int(ref.get("global_step_id"))))
            args_by_tool[tool].update(str(k) for k in obs.get("arg_keys") or [])
            sig = obs.get("result_schema_signature") or {}
            fields_by_tool[tool].update(str(k) for k in sig.get("top_level_keys_template") or [])
            for scalar in sig.get("scalars") or []:
                path_template = str(scalar.get("path_template") or "")
                if path_template:
                    fields_by_tool[tool].add(path_template)
                    parts = [part for part in path_template.split(".") if part and not part.startswith("<")]
                    if parts:
                        fields_by_tool[tool].add(parts[-1])
            for coll in sig.get("collections") or []:
                if isinstance(coll, dict):
                    fields_by_tool[tool].update(str(k) for k in coll.get("fields") or [])
    return refs, args_by_tool, fields_by_tool
