#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from function_memory_utils import (
    estimated_tokens,
    pattern_type_for,
    read_jsonl,
    stable_hash,
    tool_dir_name,
    write_json,
)


PAGINATION_KEYS = {"offset", "page", "page_offset"}
PAGE_SIZE_KEYS = {"limit", "page_size"}
METADATA_COLLECTION_NAMES = {"range", "pagination", "page", "metadata"}
METADATA_FIELD_NAMES = {"total", "range", "count", "offset", "limit", "page", "status_code"}
DYNAMIC_PATH_SEGMENT_RE = re.compile(r"^[a-f0-9]{12,}$", re.IGNORECASE)
PATH_SOURCE_KEYS = {"src", "source", "source_path", "from_path"}
PATH_DEST_KEYS = {"dst", "dest", "destination", "destination_path", "to_path"}
PATH_GENERIC_KEYS = {"path", "file", "file_path", "filename", "local_path"}
DIRECTORY_KEYS = {"directory", "dir", "folder_path"}
HIGH_CARDINALITY_ENUM_KEYS = {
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


def compact_text(value: Any, limit: int = 320) -> str:
    text = " ".join(str(value or "").split())
    text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "<EMAIL>", text)
    protected: list[str] = []

    def protect(match: re.Match[str]) -> str:
        protected.append(match.group(0))
        return f"__RTM_TIME_PROTECT_{len(protected) - 1:04d}__"

    text = re.sub(r"\b20\d{2}-\d{1,2}-\d{1,2}[ T]\d{1,2}:\d{2}(?::\d{2})?\b", protect, text)
    text = re.sub(r"\b20\d{2}-\d{1,2}-\d{1,2}\b", protect, text)
    text = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AP]M)?\b", protect, text, flags=re.IGNORECASE)
    text = re.sub(r"\b[a-f0-9]{8}-[a-f0-9-]{8,}\b", "<ID>", text, flags=re.IGNORECASE)
    text = re.sub(r"\b\d{8,}\b", "<ID>", text)
    for idx, original in enumerate(protected):
        text = text.replace(f"__RTM_TIME_PROTECT_{idx:04d}__", original)
    return text[:limit]


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":"))


def generalize_result_path(path: str) -> str:
    parts = []
    for part in str(path).split("."):
        clean = part.replace("[]", "")
        if clean in {"<RECORD_ID>", "<ID>", "<DYNAMIC_KEY>"} or DYNAMIC_PATH_SEGMENT_RE.match(clean):
            parts.append("<DYNAMIC_KEY>")
        else:
            parts.append(part)
    return ".".join(parts)


def split_scalar_paths(paths: list[str], has_record_shapes: bool) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    object_fields: Counter[str] = Counter()
    metadata: Counter[str] = Counter()
    dynamic_fields: Counter[str] = Counter()
    for path in paths:
        generalized = generalize_result_path(path)
        if generalized == "$":
            continue
        if generalized.startswith("<DYNAMIC_KEY>."):
            rest = generalized.split(".", 1)[1]
            field = rest.split(".", 1)[0]
            if field:
                dynamic_fields[field] += 1
            continue
        leaf = generalized.split(".")[-1].replace("[]", "")
        if has_record_shapes and leaf.lower() in METADATA_FIELD_NAMES:
            metadata[generalized] += 1
        else:
            object_fields[generalized] += 1
    record_maps = []
    if dynamic_fields:
        record_maps.append(
            {
                "path": "<DYNAMIC_KEY>",
                "fields": sorted(dynamic_fields)[:40],
                "observed_count": max(dynamic_fields.values()),
            }
        )
    return (
        [path for path, _count in object_fields.most_common(40)],
        [path for path, _count in metadata.most_common(40)],
        record_maps,
    )


def is_path_like_value(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    if text.startswith(("/", "~/")) or re.match(r"^[A-Za-z]:\\", text):
        return True
    if "/" in text or "\\" in text:
        return True
    return bool(re.search(r"\.[A-Za-z0-9]{1,8}$", text))


def canonicalize_path_args(args: Any) -> Any:
    if not isinstance(args, dict):
        return args
    out = {}
    has_path_pair = "path1" in args and "path2" in args
    for key, value in args.items():
        key_str = str(key)
        key_lower = key_str.lower()
        if key_lower == "path1" and has_path_pair:
            out[key_str] = "<SOURCE_PATH>"
        elif key_lower == "path2" and has_path_pair:
            out[key_str] = "<DESTINATION_PATH>"
        elif key_lower in PATH_SOURCE_KEYS:
            out[key_str] = "<SOURCE_PATH>"
        elif key_lower in PATH_DEST_KEYS:
            out[key_str] = "<DESTINATION_PATH>"
        elif key_lower in DIRECTORY_KEYS:
            out[key_str] = "<DIRECTORY_PATH>"
        elif key_lower in PATH_GENERIC_KEYS:
            out[key_str] = "<PATH>"
        elif is_path_like_value(value) and ("path" in key_lower or "file" in key_lower or "dir" in key_lower or "folder" in key_lower):
            out[key_str] = "<PATH>"
        elif isinstance(value, dict):
            out[key_str] = canonicalize_path_args(value)
        elif isinstance(value, list):
            out[key_str] = [canonicalize_path_args(v) if isinstance(v, dict) else v for v in value[:20]]
        else:
            out[key_str] = value
    return out


def filter_enum_values(enum_values: dict[str, Any]) -> dict[str, list[str]]:
    filtered: dict[str, list[str]] = {}
    for key, values in (enum_values or {}).items():
        key_lower = str(key).lower()
        if key_lower in HIGH_CARDINALITY_ENUM_KEYS or key_lower.endswith(("_id", "_ids", "_path")):
            continue
        kept = []
        for value in values or []:
            if isinstance(value, str) and (value.startswith("<") or is_path_like_value(value)):
                continue
            kept.append(str(value))
        distinct = sorted(set(kept))
        if 0 < len(distinct) <= 12:
            filtered[str(key)] = distinct[:12]
    return filtered


def frequency_hint(count: int) -> str:
    if count <= 0:
        return "unknown"
    if count == 1:
        return "single_observed"
    if count < 8:
        return "few_observed"
    return "many_observed"


def compact_value(value: Any, max_len: int = 160) -> Any:
    if isinstance(value, dict):
        return {str(k): compact_value(v, max_len=max_len) for k, v in list(value.items())[:20]}
    if isinstance(value, list):
        return [compact_value(v, max_len=max_len) for v in value[:12]]
    if isinstance(value, str):
        return compact_text(value, limit=max_len)
    return value


def strip_pagination_args(args: Any) -> Any:
    if not isinstance(args, dict):
        return args
    return {
        k: v
        for k, v in args.items()
        if str(k).lower() not in PAGINATION_KEYS | PAGE_SIZE_KEYS
    }


def pagination_args(args: Any) -> dict[str, Any]:
    if not isinstance(args, dict):
        return {}
    return {
        k: v
        for k, v in args.items()
        if str(k).lower() in PAGINATION_KEYS | PAGE_SIZE_KEYS
    }


def prompt_group_key(obs: dict[str, Any]) -> tuple[str, str, str, str]:
    args = obs.get("args_grouping_canonical")
    if isinstance(args, dict) and any(str(k).lower() in PAGINATION_KEYS for k in args):
        args = strip_pagination_args(args)
    schema_hash = ((obs.get("result_schema_signature") or {}).get("hash")) or stable_hash(
        obs.get("result_schema_signature") or {}
    )
    return (
        str(obs.get("tool")),
        canonical_json(args),
        str(obs.get("result_status") or "unknown"),
        str(schema_hash),
    )


def as_record_collection_path(path: str) -> str:
    if path in {"$", "$[]"}:
        return "$[]"
    if "[]" in path:
        return path
    return f"{path}[]"


def split_return_collections(observations: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    fields_by_path: dict[str, set[str]] = defaultdict(set)
    counts: Counter[str] = Counter()
    record_paths: set[str] = set()
    record_map_fields: dict[str, set[str]] = defaultdict(set)
    record_map_counts: Counter[str] = Counter()
    metadata_paths: Counter[str] = Counter()
    nested_paths: Counter[str] = Counter()
    for obs in observations:
        for coll in obs.get("result_collections_compact") or []:
            path = generalize_result_path(str(coll.get("path_template") or coll.get("path") or "$"))
            fields = [str(f) for f in (coll.get("fields") or [])]
            path_leaf = path.split(".")[-1].replace("[]", "").lower()
            if not fields and ("[]." in path or path.startswith("$[].")):
                nested_paths[path] += 1
                continue
            if not fields and path_leaf in METADATA_COLLECTION_NAMES:
                metadata_paths[path] += 1
                continue
            if not fields:
                nested_paths[as_record_collection_path(path)] += 1
                continue
            if path.startswith("<DYNAMIC_KEY>"):
                record_map_counts["<DYNAMIC_KEY>"] += 1
                record_map_fields["<DYNAMIC_KEY>"].update(fields)
                continue
            record_path = as_record_collection_path(path)
            counts[record_path] += 1
            record_paths.add(record_path)
            fields_by_path[record_path].update(fields)
    record_collections = [
        {"path": path, "fields": sorted(fields_by_path[path])[:40], "observed_count": counts[path]}
        for path, _count in counts.most_common(12)
        if path in record_paths
    ]
    metadata = [path for path, _count in metadata_paths.most_common(20)]
    record_maps = [
        {"path": path, "fields": sorted(record_map_fields[path])[:40], "observed_count": record_map_counts[path]}
        for path, _count in record_map_counts.most_common(12)
    ]
    nested_lists = [
        {
            "path": path,
            "element_type": "<PERSON_OR_TEXT>" if "attendee" in path.lower() else "unknown",
            "observed_count": count,
        }
        for path, count in nested_paths.most_common(20)
    ]
    return record_collections, record_maps, metadata, nested_lists


def merge_scalars(observations: list[dict[str, Any]]) -> list[str]:
    counter: Counter[str] = Counter()
    for obs in observations:
        for scalar in obs.get("result_scalars_compact") or []:
            path = str(scalar.get("path_template") or scalar.get("path") or "$")
            counter[path] += 1
    return [path for path, _count in counter.most_common(30)]


def result_contract_key(obs: dict[str, Any]) -> str:
    collections = set()
    for coll in obs.get("result_collections_compact") or []:
        collections.add(
            canonical_json(
                {
                "path": generalize_result_path(str(coll.get("path_template") or coll.get("path") or "$")),
                "fields": sorted(str(f) for f in (coll.get("fields") or [])),
                }
            )
        )
    scalars = set()
    for scalar in obs.get("result_scalars_compact") or []:
        path = generalize_result_path(str(scalar.get("path_template") or scalar.get("path") or "$"))
        if path.startswith("<DYNAMIC_KEY>."):
            rest = path.split(".", 1)[1]
            field = rest.split(".", 1)[0]
            path = f"<DYNAMIC_KEY>.{field}" if field else "<DYNAMIC_KEY>"
        scalars.add(canonical_json({"path": path, "kind": scalar.get("kind") or "unknown"}))
    return stable_hash(
        {
            "kind": obs.get("result_kind") or "unknown",
            "result_status": obs.get("result_status") or "unknown",
            "collections": sorted(collections),
            "scalars": sorted(scalars),
        }
    )


def build_argument_patterns(groups: list[list[dict[str, Any]]], max_patterns: int = 30) -> list[dict[str, Any]]:
    patterns = []
    for group in groups[:max_patterns]:
        first = group[0]
        args_grouping = first.get("args_grouping_canonical")
        args_examples = []
        for obs in group:
            ex = compact_value(obs.get("args_for_llm") or obs.get("args_deidentified"))
            if ex not in args_examples:
                args_examples.append(ex)
            if len(args_examples) >= 3:
                break
        enum_values: dict[str, set[str]] = defaultdict(set)
        for obs in group:
            for key, values in filter_enum_values(obs.get("enum_values_observed") or {}).items():
                for value in values:
                    enum_values[str(key)].add(str(value))
        status_counts = Counter(str(obs.get("result_status") or "unknown") for obs in group)
        patterns.append(
            {
                "args_grouping_canonical": compact_value(args_grouping),
                "args_for_llm_examples": args_examples,
                "arg_keys_seen": sorted({str(k) for obs in group for k in (obs.get("arg_keys") or [])}),
                "enum_values_seen": {k: sorted(v)[:20] for k, v in sorted(enum_values.items())},
                "frequency_hint": frequency_hint(len(group)),
                "result_status_summary": sorted(status_counts),
                "result_status_counts_diagnostic": dict(status_counts),
            }
        )
    return patterns


def build_result_contracts(observations: list[dict[str, Any]], max_contracts: int = 12) -> list[dict[str, Any]]:
    by_contract: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for obs in observations:
        by_contract[result_contract_key(obs)].append(obs)
    contracts = []
    for _key, group in sorted(by_contract.items(), key=lambda item: len(item[1]), reverse=True)[:max_contracts]:
        kinds = Counter(str(obs.get("result_kind") or "unknown") for obs in group)
        record_collections, collection_record_maps, metadata_collections, nested_lists = split_return_collections(group)
        object_fields, scalar_metadata, scalar_record_maps = split_scalar_paths(
            merge_scalars(group),
            has_record_shapes=bool(record_collections or collection_record_maps),
        )
        record_maps = collection_record_maps + scalar_record_maps
        empty_examples = []
        error_examples = []
        null_seen = False
        for obs in group:
            if obs.get("result_status") in {"empty_collection", "empty_dict"} and len(empty_examples) < 3:
                empty_examples.append(compact_text(obs.get("result_summary") or "empty result"))
            if obs.get("result_status") == "ok_null":
                null_seen = True
            if obs.get("result_status") == "error" and len(error_examples) < 3:
                error_examples.append(compact_text(obs.get("result_summary") or "error result"))
        kind = kinds.most_common(1)[0][0] if kinds else "unknown"
        empty_behavior = ""
        if null_seen and kind == "null":
            empty_behavior = "Successful calls returned null/no payload."
        elif empty_examples:
            empty_behavior = " | ".join(empty_examples[:3])
        contracts.append(
            {
                "kind": kind,
                "object_fields": sorted(set(object_fields))[:40],
                "record_collections": record_collections,
                "record_maps": record_maps,
                "metadata": [] if kind in {"string", "null"} else sorted(set(scalar_metadata + metadata_collections))[:40],
                "nested_lists": nested_lists,
                "empty_result_behavior": empty_behavior,
                "error_result_behavior": " | ".join(error_examples[:3]),
                "raw_result_summary": " | ".join(
                    dict.fromkeys(
                        compact_text(obs.get("result_summary"), limit=180)
                        for obs in group
                        if compact_text(obs.get("result_summary"), limit=180)
                    )
                )[:600]
                if kind in {"mixed", "unknown"}
                else "",
            }
        )
    return contracts


def build_call_patterns(groups: list[list[dict[str, Any]]], max_patterns: int = 25) -> list[dict[str, Any]]:
    patterns = []
    for group in groups[:max_patterns]:
        first = group[0]
        grouping_args = first.get("args_grouping_canonical") if isinstance(first.get("args_grouping_canonical"), dict) else {}
        offsets = []
        page_sizes = []
        total_seen = False
        for obs in group:
            args = obs.get("args_grouping_canonical") if isinstance(obs.get("args_grouping_canonical"), dict) else {}
            for key in PAGINATION_KEYS:
                if key in args:
                    offsets.append(args[key])
            for key in PAGE_SIZE_KEYS:
                if key in args:
                    page_sizes.append(args[key])
            for scalar in obs.get("result_scalars_compact") or []:
                if "total" in str(scalar.get("path_template") or "").lower():
                    total_seen = True
        write_keys = sorted(
            {
                str(k)
                for obs in group
                if obs.get("is_write")
                for k in ((obs.get("args_grouping_canonical") or {}).keys() if isinstance(obs.get("args_grouping_canonical"), dict) else [])
                if str(k).endswith("_id") or str(k) in {"id", "email_id", "event_id", "apartment_id", "product_id"}
            }
        )
        pattern_type = pattern_type_for(group)
        patterns.append(
            {
                "pattern_type": pattern_type,
                "filter_args_pattern": compact_value(strip_pagination_args(grouping_args)),
                "pagination_args": compact_value(pagination_args(grouping_args)),
                "frequency_hint": frequency_hint(len(group)),
                "behavior_summary": f"Observed {frequency_hint(len(group))} with result statuses {dict(Counter(str(obs.get('result_status') or 'unknown') for obs in group))}.",
                "pagination": {
                    "uses_offset": bool(offsets),
                    "uses_limit": bool(page_sizes),
                    "offsets_seen_summary": ", ".join(sorted({str(x) for x in offsets})[:10]),
                    "page_sizes_seen_summary": ", ".join(sorted({str(x) for x in page_sizes})[:10]),
                    "observed_total_metadata": total_seen,
                },
                "write_side_effect": {
                    "is_write": bool(first.get("is_write")),
                    "target_arg_keys": write_keys,
                    "effect_summary": "Observed as a write/side-effect function." if first.get("is_write") else "",
                },
            }
        )
    return patterns


def build_nearby_patterns(observations: list[dict[str, Any]], target_tool: str, max_patterns: int = 15) -> list[dict[str, Any]]:
    counter: Counter[str] = Counter()
    examples: dict[str, dict[str, Any]] = {}
    for obs in observations:
        ctx = obs.get("local_context") or {}
        pattern = {
            "before": [t for t in (ctx.get("previous_tools") or []) if t],
            "target": target_tool,
            "after": [t for t in (ctx.get("next_tools") or []) if t],
        }
        key = canonical_json(pattern)
        counter[key] += 1
        examples[key] = pattern
    return [{**examples[key], "count": count} for key, count in counter.most_common(max_patterns)]


def build_representative_examples(observations: list[dict[str, Any]], max_examples: int = 5) -> list[dict[str, Any]]:
    examples = []
    seen = set()
    for obs in observations:
        situation = compact_text(obs.get("task_for_learning_text") or obs.get("task_for_learning_deidentified"), limit=260)
        key = (situation, canonical_json(obs.get("args_grouping_canonical")))
        if key in seen:
            continue
        seen.add(key)
        examples.append(
            {
                "situation": situation,
                "call_pattern": compact_value(obs.get("args_grouping_canonical")),
                "observed_result_summary": compact_text(obs.get("result_summary"), limit=260),
            }
        )
        if len(examples) >= max_examples:
            break
    return examples


def build_failure_contexts(
    observations: list[dict[str, Any]],
    max_contexts: int = 10,
    max_total_estimated_tokens: int = 8000,
) -> dict[str, Any]:
    contexts = []
    seen = set()
    omitted = 0
    token_budget_used = 0
    for obs in observations:
        if obs.get("trajectory_success") is not False and not obs.get("failure_reasons_deidentified"):
            continue
        reasons = obs.get("failure_reasons_deidentified") or []
        feedback_raw = " | ".join(str(x) for x in reasons)
        feedback = compact_text(feedback_raw, limit=4000)
        key = (feedback, canonical_json(obs.get("args_grouping_canonical")))
        if key in seen:
            continue
        seen.add(key)
        context = {
            "trajectory_outcome": "fail",
            "judge_feedback_for_llm": feedback,
            "judge_feedback_sanitization": "best_effort",
            "judge_feedback_truncated": len(" ".join(str(feedback_raw or "").split())) > len(feedback),
            "judge_feedback_full_available_in_audit": True,
            "nearby_target_function_calls": [
                {
                    "args_pattern": compact_value(obs.get("args_grouping_canonical")),
                    "result_summary": compact_text(obs.get("result_summary"), limit=220),
                }
            ],
            "nearby_tools": (obs.get("local_context") or {}).get("previous_tools", [])[-3:]
            + (obs.get("local_context") or {}).get("next_tools", [])[:3],
        }
        context_tokens = estimated_tokens(context)
        if len(contexts) >= max_contexts or token_budget_used + context_tokens > max_total_estimated_tokens:
            omitted += 1
            continue
        contexts.append(context)
        token_budget_used += context_tokens
    return {
        "failure_contexts_for_llm": contexts,
        "failure_contexts_truncated": omitted > 0,
        "omitted_failure_context_count": omitted,
    }


def build_prompt_input(tool: str, observations: list[dict[str, Any]]) -> dict[str, Any]:
    app, function = tool.split(".", 1) if "." in tool else (tool, "")
    by_args_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dedup_seen = set()
    deduped_observations = []
    prepared_observations = []
    for obs in observations:
        obs = dict(obs)
        obs["args_grouping_canonical"] = canonicalize_path_args(obs.get("args_grouping_canonical"))
        obs["args_deidentified"] = canonicalize_path_args(obs.get("args_deidentified"))
        obs["args_for_llm"] = canonicalize_path_args(obs.get("args_for_llm") or obs.get("args_deidentified"))
        obs["enum_values_observed"] = filter_enum_values(obs.get("enum_values_observed") or {})
        prepared_observations.append(obs)
        by_args_group[canonical_json(obs.get("args_grouping_canonical"))].append(obs)
        dedup_key = (
            obs.get("tool"),
            canonical_json(obs.get("args_grouping_canonical")),
            obs.get("result_status"),
            result_contract_key(obs),
            compact_text(obs.get("result_summary"), limit=180),
        )
        if dedup_key in dedup_seen:
            continue
        dedup_seen.add(dedup_key)
        deduped_observations.append(obs)
    groups = sorted(by_args_group.values(), key=len, reverse=True)
    failure_package = build_failure_contexts(prepared_observations)
    prompt_input = {
        "target_tool": tool,
        "app": app,
        "function": function,
        "observed_argument_patterns": build_argument_patterns(groups),
        "observed_result_contracts": build_result_contracts(deduped_observations or observations),
        "call_patterns": build_call_patterns(groups),
        "nearby_tool_patterns": build_nearby_patterns(prepared_observations, tool),
        "representative_examples": build_representative_examples(prepared_observations),
        "failure_contexts_for_llm": failure_package["failure_contexts_for_llm"],
        "failure_contexts_truncated": failure_package["failure_contexts_truncated"],
        "omitted_failure_context_count": failure_package["omitted_failure_context_count"],
        "packaging": {
            "original_observation_count": len(observations),
            "deduplicated_example_count": len(deduped_observations),
            "grouped_pattern_count": len(groups),
            "sanitization_policy": "raw_or_lightly_sanitized_for_llm",
            "final_memory_output_requires_strict_generalization": True,
            "estimated_tokens": None,
        },
    }
    prompt_input["packaging"]["estimated_tokens"] = estimated_tokens(prompt_input)
    return prompt_input


def shrink_prompt_input(prompt_input: dict[str, Any], max_tokens: int) -> dict[str, Any]:
    if estimated_tokens(prompt_input) <= max_tokens:
        return prompt_input
    compact = json.loads(json.dumps(prompt_input, ensure_ascii=False))
    compact["representative_examples"] = compact.get("representative_examples", [])[:3]
    original_failure_context_count = len(compact.get("failure_contexts_for_llm", []))
    compact["failure_contexts_for_llm"] = compact.get("failure_contexts_for_llm", [])[:6]
    if original_failure_context_count > len(compact["failure_contexts_for_llm"]):
        compact["failure_contexts_truncated"] = True
        compact["omitted_failure_context_count"] = compact.get("omitted_failure_context_count", 0) + (
            original_failure_context_count - len(compact["failure_contexts_for_llm"])
        )
    compact["call_patterns"] = compact.get("call_patterns", [])[:18]
    compact["observed_argument_patterns"] = compact.get("observed_argument_patterns", [])[:20]
    compact["nearby_tool_patterns"] = compact.get("nearby_tool_patterns", [])[:8]
    compact["packaging"]["compacted_for_prompt"] = True
    compact["packaging"]["estimated_tokens"] = estimated_tokens(compact)
    if estimated_tokens(compact) <= max_tokens:
        return compact
    compact["representative_examples"] = compact.get("representative_examples", [])[:2]
    previous_failure_context_count = len(compact.get("failure_contexts_for_llm", []))
    compact["failure_contexts_for_llm"] = compact.get("failure_contexts_for_llm", [])[:3]
    if previous_failure_context_count > len(compact["failure_contexts_for_llm"]):
        compact["failure_contexts_truncated"] = True
        compact["omitted_failure_context_count"] = compact.get("omitted_failure_context_count", 0) + (
            previous_failure_context_count - len(compact["failure_contexts_for_llm"])
        )
    compact["call_patterns"] = compact.get("call_patterns", [])[:10]
    compact["observed_argument_patterns"] = compact.get("observed_argument_patterns", [])[:12]
    compact["observed_result_contracts"] = compact.get("observed_result_contracts", [])[:8]
    compact["packaging"]["minimal_compaction"] = True
    compact["packaging"]["estimated_tokens"] = estimated_tokens(compact)
    return compact


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--observations", required=True)
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--max-estimated-tokens", type=int, default=60_000)
    ap.add_argument("--limit-functions", type=int)
    ap.add_argument("--sample-functions", type=int, help="Randomly sample this many App.functions after optional --tool filtering.")
    ap.add_argument("--random-seed", type=int, default=55)
    ap.add_argument("--tool", action="append", help="Specific App.function to include; can be repeated.")
    args = ap.parse_args()

    observations = read_jsonl(Path(args.observations))
    by_tool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for obs in observations:
        tool = obs.get("tool")
        if tool:
            by_tool[str(tool)].append(obs)

    selected_tools = sorted(by_tool)
    if args.tool:
        requested = set(args.tool)
        selected_tools = [tool for tool in selected_tools if tool in requested]
    if args.sample_functions is not None:
        rng = random.Random(args.random_seed)
        selected_tools = rng.sample(selected_tools, min(args.sample_functions, len(selected_tools)))
        selected_tools = sorted(selected_tools)
    if args.limit_functions:
        selected_tools = selected_tools[: args.limit_functions]

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    oversize = []
    manifest = []
    for tool in selected_tools:
        prompt_input = build_prompt_input(tool, by_tool[tool])
        prompt_input = shrink_prompt_input(prompt_input, args.max_estimated_tokens)
        token_count = estimated_tokens(prompt_input)
        card_dir = output_root / tool_dir_name(tool)
        if token_count > 100_000:
            oversize.append({"tool": tool, "estimated_tokens": token_count})
            write_json(card_dir / "oversize_report.json", {"tool": tool, "estimated_tokens": token_count})
            continue
        write_json(card_dir / "prompt_input.json", prompt_input)
        manifest.append(
            {
                "tool": tool,
                "card_dir": str(card_dir),
                "observation_count": len(by_tool[tool]),
                "estimated_tokens": token_count,
            }
        )
    write_json(
        output_root.parent / "prompt_input_manifest.json",
        {
            "cards_root": str(output_root),
            "functions": manifest,
            "oversize": oversize,
            "selection": {
                "tool_filter": args.tool or [],
                "sample_functions": args.sample_functions,
                "random_seed": args.random_seed if args.sample_functions is not None else None,
                "limit_functions": args.limit_functions,
            },
        },
    )
    print(json.dumps({"prompt_inputs": len(manifest), "oversize": len(oversize), "cards_root": str(output_root)}, indent=2))


if __name__ == "__main__":
    main()
