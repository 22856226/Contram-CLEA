#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from function_memory_utils import contains_raw_private_values, read_json, read_jsonl, write_json, write_jsonl


FORBIDDEN_KEYS = {
    "evidence_refs",
    "evidence_summary",
    "prompt_rendered",
    "raw_llm_output",
    "raw_output",
    "llm_output",
    "debug",
    "trajectory_id",
    "trajectory_ids",
    "source_trajectory_id",
    "scenario_id",
    "scenario_ids",
    "global_step_id",
    "source_event_index",
    "claim_id",
    "models_seen",
    "abilities_seen",
    "scenario_count",
    "call_count",
}
MODEL_NAMES = {"GPT55", "gpt-5.5", "deepseek", "claude_sonnet", "claude-sonnet"}
CONFIDENCE_VALUES = {"low", "medium", "high"}
RETURN_KIND_VALUES = {"dict", "list", "string", "number", "boolean", "null", "mixed", "unknown"}
RESULT_STATUS_VALUES = {"ok_payload", "ok_null", "empty_collection", "empty_dict", "error", "unknown"}
PATH_LIKE_KEYS = {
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
}
METADATA_FIELD_NAMES = {"total", "range", "count", "offset", "limit", "page", "status_code"}
REQUIRED_TOP_LEVEL = {
    "card_id",
    "tool",
    "what_it_does",
    "arguments",
    "returns",
    "usage_rules",
    "common_mistakes",
    "side_effects",
}
ALLOWED_TOP_LEVEL = REQUIRED_TOP_LEVEL | {"app", "function"}


def recursive_keys(value: Any) -> set[str]:
    keys = set()
    if isinstance(value, dict):
        keys.update(str(k) for k in value)
        for v in value.values():
            keys.update(recursive_keys(v))
    elif isinstance(value, list):
        for item in value:
            keys.update(recursive_keys(item))
    return keys


def recursive_text(value: Any) -> str:
    if isinstance(value, dict):
        return " ".join(recursive_text(v) for v in value.values())
    if isinstance(value, list):
        return " ".join(recursive_text(v) for v in value)
    return str(value)


def is_path_like_value(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    if text.startswith(("/", "~/")) or re.match(r"^[A-Za-z]:\\", text):
        return True
    if "/" in text or "\\" in text:
        return True
    return bool(re.search(r"\.[A-Za-z0-9]{1,8}$", text))


def is_raw_file_path_value(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    return text.startswith(("/", "~/")) or bool(re.match(r"^[A-Za-z]:\\", text)) or "\\" in text


def iter_values(value: Any):
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key), item
            yield from iter_values(item)
    elif isinstance(value, list):
        for item in value:
            yield "", item


def allowed_from_prompt(prompt_input: dict[str, Any]) -> tuple[set[str], set[str], set[str], bool]:
    args = set()
    fields = set()
    enums = set()
    write_seen = False
    for pattern in prompt_input.get("observed_argument_patterns") or []:
        args.update(str(k) for k in pattern.get("arg_keys_seen") or [])
        for values in (pattern.get("enum_values_seen") or {}).values():
            enums.update(str(v) for v in values)
    for contract in prompt_input.get("observed_result_contracts") or []:
        fields.update(str(s) for s in contract.get("object_fields") or [])
        fields.update(str(s) for s in contract.get("metadata") or [])
        fields.update(str(s) for s in contract.get("scalars") or [])
        for collection in (contract.get("record_collections") or []) + (contract.get("collections") or []):
            fields.add(str(collection.get("path")))
            fields.update(str(f) for f in collection.get("fields") or [])
        for record_map in contract.get("record_maps") or []:
            if isinstance(record_map, dict):
                fields.add(str(record_map.get("path")))
                fields.update(str(f) for f in record_map.get("fields") or [])
        for nested in contract.get("nested_lists") or []:
            if isinstance(nested, dict):
                path = str(nested.get("path"))
                fields.add(path)
                fields.add(path.replace("[]", "").split(".", 1)[0])
    for pattern in prompt_input.get("call_patterns") or []:
        write_seen = write_seen or bool((pattern.get("write_side_effect") or {}).get("is_write"))
    return args, fields, enums, write_seen


def _normalize_field_path(value: Any) -> str:
    text = str(value or "").strip()
    if text.startswith("$."):
        text = text[2:]
    if text.startswith("$[]"):
        text = text[4:].lstrip(".")
    text = text.replace("[]", "")
    return text


def _field_supported_by_prompt(field: str, allowed_fields: set[str], prompt_input: dict[str, Any]) -> bool:
    """Return-field validator with nested-schema tolerance.

    Function cards may express a dynamic map as:

      record_maps: [{"path": "variants.<DYNAMIC_KEY>", "fields": ["price"]}]

    while prompt evidence may contain flattened paths such as
    `variants.<DYNAMIC_KEY>.price` or `$[].variants.<DYNAMIC_KEY>.price`.
    That is valid grounding, so validation should compose path+field rather
    than requiring every leaf field to appear as a standalone top-level field.
    """

    if not field or field == "None":
        return True
    if field in allowed_fields:
        return True
    normalized = _normalize_field_path(field)
    normalized_allowed = {_normalize_field_path(f) for f in allowed_fields}
    if normalized in normalized_allowed:
        return True
    if "." not in normalized:
        for allowed in normalized_allowed:
            parts = [p for p in allowed.split(".") if p]
            if parts and parts[-1] == normalized:
                return True
            if normalized in parts:
                return True
    else:
        for allowed in normalized_allowed:
            if allowed.startswith(normalized + ".") or normalized.startswith(allowed + "."):
                return True
            if "<PRODUCT_TEXT>" in normalized:
                prefix = normalized.split("<PRODUCT_TEXT>", 1)[0]
                if prefix and allowed.startswith(prefix):
                    return True
            if "<DYNAMIC_KEY>" in normalized:
                prefix = normalized.split("<DYNAMIC_KEY>", 1)[0]
                suffix = normalized.split("<DYNAMIC_KEY>", 1)[1].lstrip(".")
                if prefix and allowed.startswith(prefix):
                    return True
                if suffix and (allowed.endswith("." + suffix) or allowed == suffix):
                    return True
            allowed_parts = [p for p in allowed.split(".") if p]
            normalized_parts = [p for p in normalized.split(".") if p]
            if normalized_parts and all(part in allowed_parts for part in normalized_parts):
                return True

    # Scalar-return functions may use a short descriptive metadata phrase.
    kinds = {str(c.get("kind") or "") for c in prompt_input.get("observed_result_contracts") or [] if isinstance(c, dict)}
    low = normalized.lower()
    if kinds & {"number", "boolean", "string"} and any(token in low for token in ("scalar", "numeric", "number", "boolean", "string")):
        return True
    return False


def validate_prompt_input(prompt_input: dict[str, Any], strict_prompt_input_privacy: bool = False) -> tuple[list[str], list[str], list[str]]:
    errors = []
    warnings = []
    sanitization_warnings = []
    if "compact_failure_contexts" in prompt_input:
        errors.append("old compact_failure_contexts field present")
    text = recursive_text(prompt_input)
    if contains_raw_private_values(text):
        message = "prompt_input contains raw/private-looking value pattern"
        if strict_prompt_input_privacy:
            errors.append(message)
        else:
            sanitization_warnings.append(message)
    seen_arg_patterns = set()
    for pattern in prompt_input.get("observed_argument_patterns") or []:
        if "args_deidentified_examples" in pattern:
            warnings.append("legacy args_deidentified_examples present; use args_for_llm_examples")
        if "args_for_llm_examples" not in pattern:
            warnings.append("args_for_llm_examples missing; prompt input may rely on legacy deidentified examples")
        args = pattern.get("args_grouping_canonical") if isinstance(pattern, dict) else {}
        key = json.dumps(args, ensure_ascii=False, sort_keys=True, default=str)
        if key in seen_arg_patterns:
            warnings.append("duplicate args_grouping_canonical in observed_argument_patterns")
        seen_arg_patterns.add(key)
        for arg_key, value in iter_values(args):
            if isinstance(value, str) and is_path_like_value(value):
                errors.append(f"raw path-like value in args_grouping_canonical at {arg_key}: {value[:80]}")
                break
        for enum_key, values in (pattern.get("enum_values_seen") or {}).items():
            if str(enum_key).lower() in PATH_LIKE_KEYS or str(enum_key).lower().endswith(("_id", "_ids", "_path")):
                errors.append(f"path/id-like key leaked into enum_values_seen: {enum_key}")
            for value in values or []:
                if is_path_like_value(value):
                    errors.append(f"path-like enum value leaked: {str(value)[:80]}")
                    break
        statuses = set(pattern.get("result_status_summary") or [])
        statuses.update((pattern.get("result_status_counts_diagnostic") or {}).keys())
        old_statuses = statuses & {"ok", "empty"}
        if old_statuses:
            errors.append(f"old result status labels present: {sorted(old_statuses)}")
        unsupported_statuses = {s for s in statuses if s not in RESULT_STATUS_VALUES}
        if unsupported_statuses:
            errors.append(f"unsupported result status labels present: {sorted(unsupported_statuses)}")
    for pattern in prompt_input.get("call_patterns") or []:
        if pattern.get("pattern_type") == "empty":
            errors.append("old call pattern_type empty present")
    for context in prompt_input.get("failure_contexts_for_llm") or []:
        if not isinstance(context, dict):
            continue
        if "judge_feedback_deidentified" in context:
            errors.append("old judge_feedback_deidentified field present")
        if "judge_feedback_for_llm" not in context:
            errors.append("failure context missing judge_feedback_for_llm")
        feedback = str(context.get("judge_feedback_for_llm") or "")
        if contains_raw_private_values(feedback):
            message = "judge_feedback_for_llm contains raw/private-looking value pattern"
            if strict_prompt_input_privacy:
                errors.append(message)
            else:
                sanitization_warnings.append(message)
    for contract in prompt_input.get("observed_result_contracts") or []:
        if contract.get("kind") not in RETURN_KIND_VALUES:
            errors.append(f"invalid prompt_input return kind: {contract.get('kind')}")
        metadata = [str(x) for x in contract.get("metadata") or []]
        if "$" in metadata:
            warnings.append('metadata contains "$"')
        object_fields = [str(x) for x in contract.get("object_fields") or []]
        if metadata and not object_fields:
            suspicious = [m for m in metadata if m.split(".")[-1].lower() not in METADATA_FIELD_NAMES]
            if len(suspicious) >= 3:
                warnings.append("object-like top-level fields may be placed in metadata")
        if any("<DYNAMIC_KEY>" in m or re.search(r"\b[a-f0-9]{12,}\.", m, re.I) for m in metadata):
            warnings.append("dynamic-key dict records may be represented as metadata instead of record_maps")
        for collection in contract.get("record_collections") or []:
            if isinstance(collection, dict) and not collection.get("fields"):
                warnings.append("record_collections contains empty-field collection; nested_lists may be clearer")
    return errors, warnings, sanitization_warnings


def validate_card(card: dict[str, Any], prompt_input: dict[str, Any]) -> tuple[list[str], list[str]]:
    errors = []
    warnings = []
    target_tool = str(prompt_input.get("target_tool"))
    app, function = target_tool.split(".", 1) if "." in target_tool else (target_tool, "")
    if set(card) < REQUIRED_TOP_LEVEL:
        errors.append(f"missing required fields: {sorted(REQUIRED_TOP_LEVEL - set(card))}")
    extra_fields = set(card) - ALLOWED_TOP_LEVEL
    if extra_fields:
        errors.append(f"fields outside runtime function-card schema: {sorted(extra_fields)}")
    if card.get("card_id") != f"function::{target_tool}":
        errors.append("card_id mismatch")
    if card.get("tool") != target_tool:
        errors.append("tool mismatch")
    returns = card.get("returns")
    if not isinstance(returns, str) or not returns.strip():
        errors.append("returns must be a non-empty string in runtime schema")
    forbidden = recursive_keys(card) & FORBIDDEN_KEYS
    if forbidden:
        errors.append(f"forbidden keys present: {sorted(forbidden)}")
    text = recursive_text(card)
    if contains_raw_private_values(text):
        errors.append("raw private value pattern detected")
    for _key, value in iter_values(card):
        if isinstance(value, str) and is_raw_file_path_value(value) and "<" not in value:
            errors.append(f"raw file path leaked: {value[:80]}")
            break
    for context in prompt_input.get("failure_contexts_for_llm") or []:
        feedback = " ".join(str((context or {}).get("judge_feedback_for_llm") or "").lower().split())
        if len(feedback) >= 120 and feedback[:120] in " ".join(text.lower().split()):
            errors.append("card appears to copy judge feedback text")
            break
    for model_name in MODEL_NAMES:
        if model_name in text:
            errors.append(f"model name leaked: {model_name}")
    arg_names, fields, enum_values, write_seen = allowed_from_prompt(prompt_input)
    mentioned_args = {str(item.get("name")) for item in card.get("arguments") or [] if isinstance(item, dict) and item.get("name")}
    unsupported_args = mentioned_args - arg_names
    if unsupported_args:
        errors.append(f"unsupported arguments: {sorted(unsupported_args)}")
    if card.get("side_effects") and not write_seen:
        errors.append("side_effects listed for non-write evidence")
    returns_text = str(card.get("returns") or "")
    unsupported_return_mentions = [
        field
        for field in re.findall(r"\b[A-Za-z_][A-Za-z0-9_.<>-]{2,}\b", returns_text)
        if "." in field and not _field_supported_by_prompt(field, fields, prompt_input)
    ]
    if unsupported_return_mentions:
        warnings.append("returns string may mention unsupported fields: " + ", ".join(sorted(set(unsupported_return_mentions))[:8]))
    for mistake in card.get("common_mistakes") or []:
        low = str(mistake).lower()
        if "trajectory" in low or "model" in low:
            errors.append("common_mistakes contains trajectory/model-level wording")
            break
        anchors = {target_tool.lower(), app.lower(), function.lower()}
        anchors.update(part for part in re.split(r"[^a-z0-9]+", function.lower()) if len(part) >= 3)
        anchors.update(str(a).lower() for a in arg_names)
        anchors.update(str(f).lower() for f in fields)
        anchors.update({"empty", "pagination", "offset", "limit", "side effect", "write", "search", "product", "cart", "ride", "email", "folder"})
        if not any(anchor and anchor in low for anchor in anchors):
            warnings.append("common_mistake_may_be_too_generic")
            break
    return errors, warnings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards-root", required=True)
    ap.add_argument("--memory-bank", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--strict-prompt-input-privacy", action="store_true")
    args = ap.parse_args()

    cards_root = Path(args.cards_root)
    memory_bank = Path(args.memory_bank)
    output_dir = Path(args.output_dir)
    function_card_errors = []
    memory_bank_errors = []
    prompt_input_errors = []
    warnings = []
    prompt_input_sanitization_warnings = []
    cards = read_jsonl(memory_bank)
    by_tool = {str(card.get("tool")): card for card in cards}
    prompt_dirs = sorted([p for p in cards_root.iterdir() if (p / "prompt_input.json").exists()])
    if len(cards) != len(prompt_dirs):
        memory_bank_errors.append({"tool": "__run__", "error": f"memory bank has {len(cards)} cards but {len(prompt_dirs)} prompt inputs"})
    if len(by_tool) != len(cards):
        memory_bank_errors.append({"tool": "__run__", "error": "duplicate tool cards in memory bank"})
    for card in cards:
        tool = str(card.get("tool") or "__unknown__")
        forbidden = recursive_keys(card) & FORBIDDEN_KEYS
        if forbidden:
            memory_bank_errors.append({"tool": tool, "error": f"forbidden keys present in memory bank card: {sorted(forbidden)}"})
        if contains_raw_private_values(recursive_text(card)):
            memory_bank_errors.append({"tool": tool, "error": "raw private value pattern detected in memory bank card"})
    good = 0
    for card_dir in prompt_dirs:
        prompt_input = read_json(card_dir / "prompt_input.json")
        tool = str(prompt_input.get("target_tool"))
        prompt_errors, prompt_warnings, prompt_sanitization = validate_prompt_input(
            prompt_input,
            strict_prompt_input_privacy=args.strict_prompt_input_privacy,
        )
        for error in prompt_errors:
            prompt_input_errors.append({"tool": tool, "error": f"prompt_input: {error}"})
        for warning in prompt_warnings:
            warnings.append({"tool": tool, "warning": f"prompt_input: {warning}"})
        for warning in prompt_sanitization:
            prompt_input_sanitization_warnings.append({"tool": tool, "warning": warning})
        card = by_tool.get(tool)
        if not card:
            function_card_errors.append({"tool": tool, "error": "missing card in function_memory_bank.jsonl"})
            continue
        card_errors, card_warnings = validate_card(card, prompt_input)
        if card_errors:
            for error in card_errors:
                function_card_errors.append({"tool": tool, "error": error})
        if not card_errors and not prompt_errors:
            good += 1
        for warning in card_warnings:
            warnings.append({"tool": tool, "warning": warning})
    output_dir.mkdir(parents=True, exist_ok=True)
    errors = prompt_input_errors + function_card_errors + memory_bank_errors
    write_jsonl(output_dir / "validation_errors.jsonl", errors)
    write_jsonl(output_dir / "validation_warnings.jsonl", warnings)
    write_jsonl(output_dir / "prompt_input_sanitization_warnings.jsonl", prompt_input_sanitization_warnings)
    write_jsonl(output_dir / "function_card_errors.jsonl", function_card_errors)
    write_jsonl(output_dir / "memory_bank_errors.jsonl", memory_bank_errors)
    write_jsonl(output_dir / "prompt_input_errors.jsonl", prompt_input_errors)
    summary = {
        "cards": len(cards),
        "prompt_inputs": len(prompt_dirs),
        "valid_cards": good,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "prompt_input_error_count": len(prompt_input_errors),
        "prompt_input_sanitization_warning_count": len(prompt_input_sanitization_warnings),
        "function_card_error_count": len(function_card_errors),
        "memory_bank_error_count": len(memory_bank_errors),
    }
    write_json(output_dir / "validation_summary.json", summary)
    report = [
        "# Compact Function Card Validation",
        "",
        f"- Cards: {len(cards)}",
        f"- Prompt inputs: {len(prompt_dirs)}",
        f"- Valid cards: {good}",
        f"- Errors: {len(errors)}",
        f"- Warnings: {len(warnings)}",
        f"- Prompt input errors: {len(prompt_input_errors)}",
        f"- Prompt input sanitization warnings: {len(prompt_input_sanitization_warnings)}",
        f"- Function card errors: {len(function_card_errors)}",
        f"- Memory bank errors: {len(memory_bank_errors)}",
    ]
    if prompt_input_errors:
        report.extend(["", "## Prompt Input Errors", ""])
        for row in prompt_input_errors[:20]:
            report.append(f"- `{row.get('tool')}`: {row.get('error')}")
    if prompt_input_sanitization_warnings:
        report.extend(["", "## Prompt Input Sanitization Warnings", ""])
        for row in prompt_input_sanitization_warnings[:20]:
            report.append(f"- `{row.get('tool')}`: {row.get('warning')}")
    if function_card_errors:
        report.extend(["", "## Function Card Errors", ""])
        for row in function_card_errors[:20]:
            report.append(f"- `{row.get('tool')}`: {row.get('error')}")
    if memory_bank_errors:
        report.extend(["", "## Memory Bank Errors", ""])
        for row in memory_bank_errors[:20]:
            report.append(f"- `{row.get('tool')}`: {row.get('error')}")
    if errors:
        report.extend(["", "## First Errors", ""])
        for row in errors[:20]:
            report.append(f"- `{row.get('tool')}`: {row.get('error')}")
    if warnings:
        report.extend(["", "## First Warnings", ""])
        for row in warnings[:20]:
            report.append(f"- `{row.get('tool')}`: {row.get('warning')}")
    (output_dir / "validation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
