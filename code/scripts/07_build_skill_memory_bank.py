#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from function_memory_utils import estimated_tokens, read_jsonl, stable_hash, utc_now, write_json, write_jsonl
from skill_memory_utils import (
    all_card_functions,
    apply_skill_patches,
    active_skill_graph_with_warnings,
    bm25_scores,
    build_skill_retrieval_index,
    build_task_contrast_packets,
    compact_skill_memory_bank,
    compact_skill_memory_meta,
    delta_retrieval_text,
    graph_validation_errors,
    materialize_skill_graph,
    meta_validation_errors,
    normalize_title,
    normalize_runtime_card,
    related_functions_from_packet,
    retrieve_relevant_skill_cards,
    render_runtime_view,
    runtime_card_validation_errors,
    runtime_card_validation_warnings,
    skill_retrieval_text,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def write_stable_outputs(
    run_dir: Path,
    memory_dir: Path,
    packets: list[dict[str, Any]],
    bank: list[dict[str, Any]],
    meta: list[dict[str, Any]],
    valid_functions: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    compact_bank = compact_skill_memory_bank(bank)
    compact_meta = compact_skill_memory_meta(bank, meta)
    runtime_active = render_runtime_view(bank, include_candidate=False)
    if valid_functions:
        compact_bank = sanitize_card_functions(compact_bank, valid_functions)
        runtime_active = sanitize_card_functions(runtime_active, valid_functions)
    write_jsonl(run_dir / "task_contrast_packets.jsonl", packets)
    write_jsonl(memory_dir / "skill_memory_bank.jsonl", compact_bank)
    return compact_bank, compact_meta, runtime_active


def sanitize_card_functions(cards: list[dict[str, Any]], valid_functions: set[str]) -> list[dict[str, Any]]:
    """Drop LLM-invented function names from runtime-facing skill cards."""

    sanitized: list[dict[str, Any]] = []
    for card in cards:
        row = dict(card)
        if isinstance(row.get("functions_used"), list):
            row["functions_used"] = [
                str(tool)
                for tool in row.get("functions_used") or []
                if str(tool) in valid_functions
            ]
        sanitized.append(row)
    return sanitized


def write_debug_outputs(
    debug_root: Path,
    *,
    graph_rows: list[dict[str, Any]],
    graph_active_rows: list[dict[str, Any]] | None = None,
    graph_warning_rows: list[dict[str, Any]] | None = None,
    delta_rows: list[dict[str, Any]],
    applied_rows: list[dict[str, Any]],
    update_log_rows: list[dict[str, Any]],
    function_suggestion_rows: list[dict[str, Any]],
    llm_log: list[dict[str, Any]],
    selection_rows: list[dict[str, Any]],
    internal_bank: list[dict[str, Any]],
    runtime_with_candidates: list[dict[str, Any]] | None = None,
    compact_meta: list[dict[str, Any]] | None = None,
    skill_index: list[dict[str, Any]] | None = None,
    runtime_active: list[dict[str, Any]] | None = None,
) -> None:
    write_jsonl(debug_root / "graph" / "skill_graph_all.jsonl", graph_rows)
    if graph_active_rows is not None:
        write_jsonl(debug_root / "graph" / "skill_graph_active.jsonl", graph_active_rows)
    if graph_warning_rows is not None:
        write_jsonl(debug_root / "validation" / "skill_graph_warnings.jsonl", graph_warning_rows)
    write_jsonl(debug_root / "updates" / "skill_deltas.jsonl", delta_rows)
    write_jsonl(debug_root / "updates" / "applied_patches.jsonl", applied_rows)
    write_jsonl(debug_root / "updates" / "skill_update_log.jsonl", update_log_rows)
    write_jsonl(debug_root / "feedback" / "function_card_suggestions.jsonl", function_suggestion_rows)
    write_jsonl(debug_root / "logs" / "llm_call_log.jsonl", llm_log)
    write_jsonl(debug_root / "logs" / "selected_task_report.jsonl", selection_rows)
    write_jsonl(debug_root / "memory" / "internal_skill_memory_bank_full.jsonl", internal_bank)
    if compact_meta is not None:
        write_jsonl(debug_root / "memory" / "skill_memory_meta.jsonl", compact_meta)
    if skill_index is not None:
        write_jsonl(debug_root / "memory" / "skill_index.jsonl", skill_index)
    if runtime_active is not None:
        write_jsonl(debug_root / "memory" / "runtime_skill_view_active.jsonl", runtime_active)
    if runtime_with_candidates is not None:
        write_jsonl(debug_root / "memory" / "runtime_skill_view_with_candidates.jsonl", runtime_with_candidates)


def extract_json(text: str) -> dict[str, Any]:
    from rtm_gaia2.llm_clients import extract_json_object

    return extract_json_object(text)


def call_gpt55(prompt: str, model: str, reasoning_effort: str) -> dict[str, Any]:
    if model != "gpt-5.5" or reasoning_effort not in {"high", "medium"}:
        raise RuntimeError("Skill-memory builder requires GPT-5.5 with reasoning_effort=high|medium.")
    deadline = int(os.environ.get("RTM_STAGE_DEADLINE_SECONDS") or "420")
    max_stage_retries = int(os.environ.get("RTM_STAGE_MAX_RETRIES") or "1")
    retry_sleep = int(os.environ.get("RTM_STAGE_RETRY_SLEEP_SECONDS") or "300")
    helper = REPO_ROOT / "code/scripts/llm_call_helper.py"
    env = dict(os.environ)
    env.setdefault("RTM_LLM_TIMEOUT_SECONDS", str(max(30, min(400, deadline - 20))))
    env.setdefault("RTM_LLM_MAX_RETRIES", "0")

    proc: subprocess.CompletedProcess[str] | None = None
    last_error: str | None = None
    for attempt in range(max_stage_retries + 1):
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(helper),
                    "--model",
                    model,
                    "--reasoning-effort",
                    reasoning_effort,
                    "--output-json",
                ],
                input=prompt,
                text=True,
                capture_output=True,
                timeout=deadline,
                cwd=str(REPO_ROOT),
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            last_error = f"GPT55 helper timed out after {deadline}s"
            if attempt >= max_stage_retries:
                raise RuntimeError(last_error) from exc
            print(
                f"[skill-memory] {last_error}; sleeping {retry_sleep}s before retry "
                f"{attempt + 1}/{max_stage_retries}",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(retry_sleep)
            continue

        if proc.returncode == 0:
            break

        stderr = (proc.stderr or "").strip()[-1000:]
        stdout = (proc.stdout or "").strip()[-1000:]
        last_error = f"GPT55 helper failed with code {proc.returncode}; stderr={stderr}; stdout={stdout}"
        if attempt >= max_stage_retries:
            raise RuntimeError(last_error)
        print(
            f"[skill-memory] {last_error}; sleeping {retry_sleep}s before retry "
            f"{attempt + 1}/{max_stage_retries}",
            file=sys.stderr,
            flush=True,
        )
        time.sleep(retry_sleep)

    if proc is None:
        raise RuntimeError(last_error or "GPT55 helper did not run")
    try:
        payload = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"GPT55 helper returned non-JSON stdout: {(proc.stdout or '')[:500]}") from exc
    text = str(payload.get("text") or "")
    if not text.strip():
        raise RuntimeError("GPT55 helper returned empty stdout")
    return payload


def fail_on_llm_error() -> bool:
    return str(os.environ.get("RTM_SKILL_FAIL_ON_LLM_ERROR") or "").strip().lower() in {"1", "true", "yes", "on"}


def llm_token_fields(prompt: str, output_obj: Any, call_meta: dict[str, Any] | None) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "prompt_estimated_tokens": estimated_tokens(prompt),
        "output_estimated_tokens": estimated_tokens(output_obj),
    }
    usage = (call_meta or {}).get("usage") if isinstance(call_meta, dict) else {}
    if isinstance(usage, dict) and usage:
        input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
        output_tokens = usage.get("output_tokens", usage.get("completion_tokens"))
        total_tokens = usage.get("total_tokens")
        if isinstance(input_tokens, (int, float)):
            fields["input_tokens"] = int(input_tokens)
        if isinstance(output_tokens, (int, float)):
            fields["output_tokens"] = int(output_tokens)
        if isinstance(total_tokens, (int, float)):
            fields["total_tokens"] = int(total_tokens)
        elif "input_tokens" in fields or "output_tokens" in fields:
            fields["total_tokens"] = int(fields.get("input_tokens") or 0) + int(fields.get("output_tokens") or 0)
        input_details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details")
        if isinstance(input_details, dict) and isinstance(input_details.get("cached_tokens"), (int, float)):
            fields["cached_input_tokens"] = int(input_details.get("cached_tokens") or 0)
        output_details = usage.get("output_tokens_details") or usage.get("completion_tokens_details")
        if isinstance(output_details, dict) and isinstance(output_details.get("reasoning_tokens"), (int, float)):
            fields["reasoning_output_tokens"] = int(output_details.get("reasoning_tokens") or 0)
        fields["token_source"] = "provider_usage"
        fields["usage_raw"] = usage
    else:
        fields["token_source"] = "estimated"
        fields["input_tokens"] = fields["prompt_estimated_tokens"]
        fields["output_tokens"] = fields["output_estimated_tokens"]
        fields["total_tokens"] = fields["input_tokens"] + fields["output_tokens"]
    if isinstance(call_meta, dict) and call_meta.get("api"):
        fields["api"] = call_meta.get("api")
    return fields


def normalize_ability_name(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "exec": "execution",
        "executable": "execution",
        "excusable": "execution",
        "ambiguous": "ambiguity",
        "adaptive": "adaptability",
        "timed": "time",
    }
    return aliases.get(text, text or "default")


def load_reflection_focus_block(ability: Any, focus_dir: Path) -> str:
    ability_name = normalize_ability_name(ability)
    path = focus_dir / f"{ability_name}.md"
    if not path.exists():
        path = focus_dir / "default.md"
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    return "# Current ability: General GAIA2\n\nFocus on reusable cross-trajectory skill contrasts."


def render_reflector_prompt(
    template: str,
    packet: dict[str, Any],
    relevant_cards: list[dict[str, Any]],
    reflection_focus_block: str,
) -> str:
    return (
        template.replace("{{task_contrast_packet_json}}", json.dumps(packet, ensure_ascii=False, indent=2, sort_keys=True))
        .replace("{{relevant_skill_cards_json}}", json.dumps(compact_skill_cards_for_prompt(relevant_cards), ensure_ascii=False, indent=2, sort_keys=True))
        .replace("{{reflection_focus_block}}", reflection_focus_block)
    )


def render_curator_prompt(
    template: str,
    relevant_cards: list[dict[str, Any]],
    deltas: list[dict[str, Any]],
    function_cards: list[dict[str, Any]],
    bank_summary: dict[str, Any] | None = None,
) -> str:
    rendered = (
        template.replace("{{current_relevant_skill_cards_json}}", json.dumps(editable_skill_cards_for_prompt(relevant_cards), ensure_ascii=False, indent=2, sort_keys=True))
        .replace("{{skill_deltas_json}}", json.dumps(deltas, ensure_ascii=False, indent=2, sort_keys=True))
        .replace("{{related_function_cards_json}}", json.dumps(compact_function_cards_for_prompt(function_cards), ensure_ascii=False, indent=2, sort_keys=True))
    )
    if "{{bank_summary_json}}" in rendered:
        rendered = rendered.replace(
            "{{bank_summary_json}}",
            json.dumps(bank_summary or {}, ensure_ascii=False, indent=2, sort_keys=True),
        )
    return rendered


def parse_reflector(text: str) -> dict[str, Any]:
    obj = extract_json(text)
    obj.setdefault("task_case", {"case_type": "unclear", "short_assessment": ""})
    obj.setdefault("deltas", [])
    obj.setdefault("skill_relations", [])
    obj.setdefault("function_card_suggestions", [])
    if len(obj.get("deltas") or []) > 3:
        obj["deltas"] = obj["deltas"][:3]
    return obj


def parse_curator(text: str) -> dict[str, Any]:
    obj = extract_json(text)
    if "decisions" in obj and "patches" not in obj:
        obj["patches"] = obj.get("decisions") or []
    obj.setdefault("patches", [])
    obj.setdefault("relations", [])
    obj.setdefault("rejected_deltas", [])
    for patch in obj.get("patches") or []:
        if not isinstance(patch, dict):
            continue
        target_ids = patch.get("target_card_ids")
        if isinstance(target_ids, list) and target_ids and not patch.get("target_card_id"):
            patch["target_card_id"] = target_ids[0]
        if str(patch.get("operation") or "") in {"DEPRECATE", "NOOP"}:
            patch["new_or_updated_card"] = None
    return obj


def compact_error(exc: Exception) -> dict[str, Any]:
    return {
        "type": exc.__class__.__name__,
        "message": str(exc)[:500],
    }


def call_and_parse_gpt55(
    prompt: str,
    model: str,
    reasoning_effort: str,
    parser,
    *,
    stage: str,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    parse_retries = int(os.environ.get("RTM_PARSE_MAX_RETRIES") or "1")
    parse_retry_sleep = int(os.environ.get("RTM_PARSE_RETRY_SLEEP_SECONDS") or "15")
    last_error: Exception | None = None
    for attempt in range(parse_retries + 1):
        call_meta = call_gpt55(prompt, model, reasoning_effort)
        raw = str(call_meta.get("text") or "")
        try:
            return raw, parser(raw), call_meta
        except Exception as exc:
            last_error = exc
            if attempt >= parse_retries:
                raise
            print(
                f"[skill-memory] {stage} JSON parse failed ({compact_error(exc)}); "
                f"sleeping {parse_retry_sleep}s before retry {attempt + 1}/{parse_retries}",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(parse_retry_sleep)
    raise RuntimeError(f"{stage} JSON parse failed: {last_error}")


def _first_text_items(value: Any, limit: int = 2, char_limit: int = 220) -> list[str]:
    out: list[str] = []
    items = value if isinstance(value, list) else ([] if value is None else [value])
    for item in items:
        if isinstance(item, dict):
            text = item.get("content") or item.get("meaning") or item.get("description") or item.get("name")
        else:
            text = item
        text = " ".join(str(text or "").split())
        if not text:
            continue
        if len(text) > char_limit:
            text = text[: char_limit - 3].rstrip() + "..."
        if text not in out:
            out.append(text)
        if len(out) >= limit:
            break
    return out


def compact_function_cards_for_prompt(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Small function view for skill curation.

    The curator only needs enough function knowledge to link a workflow skill to
    function roles. Full function cards contain evidence, examples, result
    schemas, and open questions that make the prompt large and slow.
    """

    compact: list[dict[str, Any]] = []
    for card in cards:
        tool = str(card.get("tool") or str(card.get("card_id") or "").replace("function::", ""))
        args = []
        contract = card.get("argument_contract") if isinstance(card.get("argument_contract"), dict) else {}
        for item in contract.get("required_args") or []:
            if isinstance(item, dict) and item.get("name"):
                args.append({"name": item.get("name"), "meaning": item.get("meaning"), "type": item.get("value_type_or_placeholder")})
        compact.append(
            {
                "card_id": card.get("card_id"),
                "tool": tool,
                "app": card.get("app"),
                "what_it_does": card.get("what_it_does"),
                "required_args": args[:6],
                "when_to_use": _first_text_items(card.get("when_to_use") or card.get("usage_patterns"), limit=2),
                "when_not_to_use": _first_text_items(card.get("when_not_to_use") or card.get("common_errors"), limit=2),
                "write_side_effects": _first_text_items(card.get("write_side_effects") or card.get("side_effects"), limit=1),
                "safe_usage_notes": _first_text_items(card.get("safe_usage_notes"), limit=1),
            }
        )
    return compact


def _flat_tag_items(value: Any, *, limit: int = 8) -> list[str]:
    items: list[Any] = []
    if isinstance(value, dict):
        for values in value.values():
            if isinstance(values, list):
                items.extend(values)
            elif values:
                items.append(values)
    elif isinstance(value, list):
        items = value
    elif value:
        items = [value]
    return _first_text_items(items, limit=limit, char_limit=64)


def skill_card_prompt_view(card: dict[str, Any]) -> dict[str, Any]:
    """Reflector-shaped view for memory construction prompts.

    The skill schema is now intentionally small. Prompts should see the same
    conceptual card shape that the Reflector proposes instead of legacy
    management fields from older experiments.
    """

    rich = normalize_runtime_card(card)
    evidence = card.get("evidence") if isinstance(card.get("evidence"), dict) else {}
    if not evidence:
        evidence = {
            "observed_feedback": rich.get("verifier_feedback") or [],
            "state_transition": rich.get("state_transition_rules") or [],
            "good_examples": (rich.get("response_examples") or {}).get("passed") or [],
            "bad_examples": (rich.get("response_examples") or {}).get("failed") or [],
        }
    return {
        "card_id": rich.get("card_id"),
        "title": rich.get("title"),
        "applies_when": rich.get("trigger"),
        "solves": rich.get("failure_analysis"),
        "tags": _flat_tag_items(rich.get("retrieval_tags") or card.get("tags")),
        "skill": {
            "core_rule": rich.get("core_rule"),
            "completion_condition": rich.get("completion_condition"),
            "success_contrast": _first_text_items(rich.get("success_patterns"), limit=3),
            "failure_contrast": _first_text_items(rich.get("common_logic_errors"), limit=3),
            "recovery": _first_text_items(rich.get("recovery_actions"), limit=2),
            "efficiency": _first_text_items(rich.get("efficiency_tips"), limit=2),
        },
        "evidence": {
            "observed_feedback": _first_text_items(evidence.get("observed_feedback") or rich.get("verifier_feedback"), limit=3),
            "state_transition": _first_text_items(evidence.get("state_transition") or rich.get("state_transition_rules"), limit=2),
            "good_examples": _first_text_items(evidence.get("good_examples") or (rich.get("response_examples") or {}).get("passed"), limit=2, char_limit=260),
            "bad_examples": _first_text_items(evidence.get("bad_examples") or (rich.get("response_examples") or {}).get("failed"), limit=2, char_limit=260),
        },
        "functions_used": _first_text_items(sorted(all_card_functions(rich) or all_card_functions(card)), limit=8, char_limit=120),
        "runtime_prompt_view": rich.get("runtime_prompt_view"),
    }


def compact_skill_cards_for_prompt(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [skill_card_prompt_view(card) for card in cards]


def editable_skill_cards_for_prompt(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [skill_card_prompt_view(card) for card in cards]


def compact_delta_rows_for_prompt(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compact = []
    for row in rows:
        delta = row.get("delta") if isinstance(row.get("delta"), dict) else {}
        lesson = delta.get("lesson") if isinstance(delta.get("lesson"), dict) else {}
        skill = delta.get("skill") if isinstance(delta.get("skill"), dict) else {}
        evidence = delta.get("evidence") if isinstance(delta.get("evidence"), dict) else {}
        contract = delta.get("contract") if isinstance(delta.get("contract"), dict) else evidence
        title = delta.get("title") or delta.get("proposed_title")
        applies_when = delta.get("applies_when") or delta.get("activation_hint") or delta.get("trigger")
        compact.append(
            {
                "task_index": row.get("task_index"),
                "case_type": (row.get("task_case") or {}).get("case_type") if isinstance(row.get("task_case"), dict) else None,
                "delta": {
                    "insight_type": delta.get("insight_type") or delta.get("delta_type"),
                    "title": title,
                    "proposed_title": title,
                    "memory_type": delta.get("memory_type"),
                    "runtime_policy": delta.get("runtime_policy"),
                    "risk_level": delta.get("risk_level"),
                    "specificity": delta.get("specificity"),
                    "contrast_signal": delta.get("contrast_signal"),
                    "task_pattern": delta.get("task_pattern"),
                    "task_category": delta.get("task_category"),
                    "tags": delta.get("tags"),
                    "retrieval_tags": delta.get("retrieval_tags") or delta.get("tags"),
                    "applies_when": applies_when,
                    "activation_hint": applies_when,
                    "state_triggers": delta.get("state_triggers"),
                    "trigger": delta.get("trigger") or applies_when,
                    "skill": skill,
                    "lesson": lesson,
                    "core_rule": delta.get("core_rule") or skill.get("core_rule"),
                    "completion_condition": (
                        delta.get("completion_condition")
                        or skill.get("completion_condition")
                        or skill.get("completion_conditions")
                    ),
                    "solves": delta.get("solves") or skill.get("solves"),
                    "failure_analysis": delta.get("failure_analysis") or delta.get("solves") or skill.get("solves") or lesson.get("why_it_matters"),
                    "evidence": evidence,
                    "verifier_evidence": delta.get("verifier_evidence"),
                    "verifier_feedback": delta.get("verifier_feedback") or evidence.get("observed_feedback"),
                    "correct_reasoning_flow": _first_text_items(delta.get("correct_reasoning_flow") or skill.get("success_contrast") or lesson.get("flow"), limit=3),
                    "state_obligation": delta.get("state_obligation"),
                    "obligation_lifecycle": delta.get("obligation_lifecycle"),
                    "state_transition_rules": _first_text_items(
                        delta.get("state_transition_rules") or contract.get("state_transition"),
                        limit=3,
                    ),
                    "monitoring_bounds": _first_text_items(delta.get("monitoring_bounds"), limit=3),
                    "functions_used": delta.get("functions_used"),
                    "function_use": delta.get("function_use"),
                    "function_roles": delta.get("function_roles") or delta.get("function_use"),
                    "function_role_plan": delta.get("function_role_plan"),
                    "preconditions_before_write": _first_text_items(delta.get("preconditions_before_write"), limit=3),
                    "finalization_conditions": _first_text_items(
                        delta.get("finalization_conditions")
                        or delta.get("completion_condition")
                        or skill.get("completion_condition"),
                        limit=3,
                    ),
                    "finalization_rule": delta.get("finalization_rule"),
                    "contract": contract,
                    "action_contract": delta.get("action_contract"),
                    "write_contract": delta.get("write_contract"),
                    "final_action_contract": delta.get("final_action_contract"),
                    "write_action_contract": delta.get("write_action_contract"),
                    "response_examples": delta.get("response_examples"),
                    "response_contract": delta.get("response_contract"),
                    "success_patterns": _first_text_items(delta.get("success_patterns") or skill.get("success_contrast") or delta.get("do") or lesson.get("do"), limit=2),
                    "common_logic_errors": _first_text_items(delta.get("common_logic_errors") or skill.get("failure_contrast") or delta.get("avoid") or lesson.get("avoid"), limit=2),
                    "recovery_actions": _first_text_items(delta.get("recovery_actions") or skill.get("recovery") or delta.get("recover") or lesson.get("recover"), limit=2),
                    "efficiency_tips": _first_text_items(delta.get("efficiency_tips") or skill.get("efficiency") or delta.get("efficiency") or lesson.get("efficiency"), limit=2),
                },
            }
        )
    return compact


def related_function_cards(deltas: list[dict[str, Any]], function_bank: list[dict[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    wanted = set()
    for delta in deltas:
        wanted.update(all_card_functions(delta))
    out = []
    for card in function_bank:
        tool = str(card.get("tool") or str(card.get("card_id") or "").replace("function::", ""))
        if tool in wanted:
            out.append(card)
        if len(out) >= limit:
            break
    return out


def title_function_map_from_deltas(deltas: list[dict[str, Any]]) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = {}
    for delta in deltas or []:
        title = normalize_title(delta.get("title") or delta.get("proposed_title"))
        funcs = all_card_functions(delta)
        if title and funcs:
            mapping.setdefault(title, set()).update(funcs)
    return mapping


def title_function_map_from_patches(patches: list[dict[str, Any]]) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = {}
    for patch in patches or []:
        card = patch.get("new_or_updated_card") if isinstance(patch.get("new_or_updated_card"), dict) else {}
        title = normalize_title(card.get("title"))
        funcs = all_card_functions(card)
        if title and funcs:
            mapping.setdefault(title, set()).update(funcs)
    return mapping


def infer_state_triggers_from_hint(text: str) -> list[str]:
    lowered = str(text or "").lower()
    pairs = (
        ("empty_result", ("empty", "no result", "nothing found", "not found")),
        ("ambiguous_lookup", ("ambiguous", "multiple", "several candidates", "more than one")),
        ("null_lookup", ("null", "missing lookup", "lookup fails", "lookup failed")),
        ("repeated_equivalent_call", ("repeated", "same call", "loop", "again and again")),
        ("pagination_incomplete", ("pagination", "page", "offset", "incomplete results")),
        ("write_intent_detected", ("before write", "about to write", "write intent", "send", "create", "update", "delete")),
        ("write_target_unresolved", ("target unresolved", "recipient unresolved", "unknown target", "wrong recipient")),
        ("date_window_ambiguous", ("date ambiguous", "unclear date", "relative date", "date window")),
        ("finalization_ready", ("finalize", "final answer", "respond to user", "finish")),
        ("notification_received", ("notification", "reply received", "response received")),
        ("deadline_elapsed", ("deadline", "elapsed", "timer", "after waiting")),
        ("pending_obligation_open", ("pending obligation", "still open", "unclosed obligation", "remaining branch")),
        ("dependent_write_missing", ("missing write", "downstream write", "dependent write", "branch missing")),
        ("premature_finalization_risk", ("premature", "too early", "before finishing", "not finalize")),
    )
    out = []
    for trigger, needles in pairs:
        if any(needle in lowered for needle in needles):
            out.append(trigger)
    return out[:4]


def attach_relation_functions(rel: dict[str, Any], title_functions: dict[str, set[str]]) -> dict[str, Any]:
    out = dict(rel)
    refs = [
        rel.get("from_card_id") or rel.get("from_card_title") or rel.get("from_title"),
        rel.get("to_card_id") or rel.get("to_card_title") or rel.get("to_title"),
    ]
    funcs: set[str] = set()
    for ref in refs:
        funcs.update(title_functions.get(normalize_title(ref), set()))
    if funcs and not out.get("related_functions"):
        out["related_functions"] = sorted(funcs)
    return out


def distinctive_score(packet: dict[str, Any]) -> tuple[int, int, int]:
    case = (packet.get("cross_trajectory_contrast") or {}).get("case_hint")
    base = {
        "mixed_success_failure": 100,
        "all_failed": 80,
        "all_success_efficiency_gap": 70,
        "self_recovery": 60,
        "unclear": 20,
        "all_success_similar": 10,
    }.get(case, 0)
    trajectories = packet.get("trajectories") or []
    tool_counts = [int(t.get("tool_call_count") or 0) for t in trajectories]
    diversity = len(set(t.get("outcome") for t in trajectories)) * 10
    if tool_counts:
        diversity += min(30, max(tool_counts) - min(tool_counts))
    signal = len((packet.get("cross_trajectory_contrast") or {}).get("visible_differences") or [])
    return (base + diversity + signal, len(trajectories), sum(tool_counts))


def task_case_from_packet(packet: dict[str, Any]) -> dict[str, str]:
    contrast = packet.get("cross_trajectory_contrast") if isinstance(packet.get("cross_trajectory_contrast"), dict) else {}
    case = str(contrast.get("case_hint") or "unclear")
    valid = {
        "mixed_success_failure",
        "all_success_efficiency_gap",
        "all_failed",
        "self_recovery",
        "all_success_similar",
        "unclear",
    }
    if case not in valid:
        case = "unclear"
    assessment = contrast.get("short_assessment") or contrast.get("summary") or ""
    return {"case_type": case, "short_assessment": str(assessment or "")}


def select_distinctive_packets(
    packets: list[dict[str, Any]],
    ability: str | None,
    count: int,
    *,
    min_trajectories: int = 3,
) -> list[dict[str, Any]]:
    if ability:
        packets = [p for p in packets if p.get("ability") == ability]
    packets = [p for p in packets if int(p.get("trajectory_count") or 0) >= min_trajectories]
    ranked = sorted(packets, key=distinctive_score, reverse=True)
    selected: list[dict[str, Any]] = []
    seen_cases = set()
    for packet in ranked:
        case = (packet.get("cross_trajectory_contrast") or {}).get("case_hint")
        if case not in seen_cases:
            selected.append(packet)
            seen_cases.add(case)
        if len(selected) >= count:
            return selected
    for packet in ranked:
        if packet not in selected:
            selected.append(packet)
        if len(selected) >= count:
            break
    return selected


def packet_schema_warnings(packet: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    for traj_index, traj in enumerate(packet.get("trajectories") or []):
        for span_index, span in enumerate(traj.get("span_sequence") or []):
            for summary_index, summary in enumerate(span.get("result_summaries") or []):
                path = f"trajectory[{traj_index}].span[{span_index}].result_summary[{summary_index}]"
                schema = summary.get("result_schema") if isinstance(summary.get("result_schema"), dict) else {}
                for coll in schema.get("record_collections") or []:
                    if not isinstance(coll, dict):
                        continue
                    coll_path = str(coll.get("path") or "")
                    if (coll.get("fields") or []) == []:
                        warnings.append(f"{path} has empty-field record_collection")
                    if "$[]." in coll_path or coll_path.count("[]") > 1:
                        warnings.append(f"{path} has nested record_collection path")
                    if coll_path.strip("$.[]").lower() in {"range", "total", "count", "status"}:
                        warnings.append(f"{path} has metadata-like record_collection path")
    return warnings


def dry_reflector(packet: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_case": {
            "case_type": (packet.get("cross_trajectory_contrast") or {}).get("case_hint", "unclear"),
            "short_assessment": "dry run; no LLM call",
        },
        "deltas": [],
        "skill_relations": [],
        "function_card_suggestions": [],
    }


def dry_curator(deltas: list[dict[str, Any]], task_case: dict[str, Any]) -> dict[str, Any]:
    patches = []
    for delta in deltas[:3]:
        lesson = delta.get("lesson") if isinstance(delta.get("lesson"), dict) else {}
        skill = delta.get("skill") if isinstance(delta.get("skill"), dict) else {}
        evidence = delta.get("evidence") if isinstance(delta.get("evidence"), dict) else {}
        title = delta.get("title") or delta.get("proposed_title")
        function_roles = (
            delta.get("function_roles")
            if isinstance(delta.get("function_roles"), list)
            else delta.get("function_use")
            if isinstance(delta.get("function_use"), list)
            else []
        )
        functions_used = [
            str(x)
            for x in (delta.get("functions_used") or [])
            if "." in str(x)
        ]
        function_role_plan = delta.get("function_role_plan") if isinstance(delta.get("function_role_plan"), dict) else {}
        activation_hint = str(delta.get("applies_when") or delta.get("activation_hint") or "").strip()
        inferred_state_triggers = infer_state_triggers_from_hint(activation_hint)
        applicability = delta.get("applicability") if isinstance(delta.get("applicability"), dict) else {}
        if not applicability:
            apps = sorted(
                {
                    str((row.get("tool") or "").split(".", 1)[0])
                    for row in function_roles
                    if isinstance(row, dict) and "." in str(row.get("tool") or "")
                }
                | {str(fn).split(".", 1)[0] for fn in functions_used if "." in str(fn)}
            )
            applicability = {
                "activation_mode": "state_triggered" if (delta.get("state_triggers") or activation_hint) else "exact_trigger",
                "required_apps": delta.get("required_apps") or apps,
                "required_operations": delta.get("required_operations") or [],
                "state_triggers": delta.get("state_triggers") or inferred_state_triggers,
            }
        finalization_rule = delta.get("finalization_rule") if isinstance(delta.get("finalization_rule"), dict) else {}
        action_contract = (
            delta.get("contract")
            if isinstance(delta.get("contract"), dict)
            else evidence
            if evidence
            else delta.get("action_contract")
            if isinstance(delta.get("action_contract"), dict)
            else {}
        )
        write_contract = delta.get("write_contract") if isinstance(delta.get("write_contract"), dict) else {}
        if action_contract and not write_contract:
            contract_required = (
                action_contract.get("required_shape")
                or action_contract.get("must_include")
                or action_contract.get("preserve")
                or action_contract.get("required_semantic_slots")
                or []
            )
            contract_forbidden = (
                action_contract.get("forbidden_shape")
                or action_contract.get("must_not_claim_or_do")
                or action_contract.get("avoid")
                or action_contract.get("must_not_do")
                or []
            )
            write_contract = {
                "when": action_contract.get("when") or action_contract.get("applies_when") or "",
                "applies_to_tools": action_contract.get("applies_to_tools") or action_contract.get("tools") or [],
                "required_semantic_slots": contract_required,
                "must_preserve": contract_required,
                "must_not_do": contract_forbidden,
                "write_family": action_contract.get("applies_to") or action_contract.get("write_family") or "",
            }
        state_obligation = delta.get("state_obligation") if isinstance(delta.get("state_obligation"), dict) else {}
        verifier_evidence = delta.get("verifier_evidence") if isinstance(delta.get("verifier_evidence"), dict) else {}
        response_contract = delta.get("response_contract") if isinstance(delta.get("response_contract"), dict) else {}
        if action_contract and not response_contract:
            response_contract = {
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
        if write_contract and not response_contract:
            response_contract = {
                "applies_to": "outbound_message" if write_contract.get("write_family") in {"message", "email"} else "final_user_update",
                "good_shape_examples": verifier_evidence.get("passed_response_shapes") or write_contract.get("good_response_examples") or [],
                "bad_shape_examples": verifier_evidence.get("failed_response_shapes") or write_contract.get("bad_response_examples") or [],
                "matched_write_summary": verifier_evidence.get("matched_write_summary") or [],
                "unmatched_write_summary": verifier_evidence.get("unmatched_write_summary") or [],
                "required_content": write_contract.get("required_semantic_slots") or [],
                "avoid_content": (write_contract.get("must_not_do") or []) + (verifier_evidence.get("unmatched_write_summary") or []),
                "verifier_feedback_seen": verifier_evidence.get("feedback_labels") or write_contract.get("verifier_feedback_seen") or [],
            }
        elif verifier_evidence and not response_contract:
            response_contract = {
                "applies_to": "final_user_update",
                "good_shape_examples": verifier_evidence.get("passed_response_shapes") or [],
                "bad_shape_examples": verifier_evidence.get("failed_response_shapes") or [],
                "matched_write_summary": verifier_evidence.get("matched_write_summary") or [],
                "unmatched_write_summary": verifier_evidence.get("unmatched_write_summary") or [],
                "required_content": verifier_evidence.get("matched_write_summary") or [],
                "avoid_content": verifier_evidence.get("unmatched_write_summary") or [],
                "verifier_feedback_seen": verifier_evidence.get("feedback_labels") or [],
            }
        patches.append(
            {
                "operation": "ADD_CARD",
                "target_card_id": None,
                "new_or_updated_card": {
                    "card_id": "",
                    "title": title or "Dry run skill",
                    "memory_type": delta.get("memory_type") or "skill",
                    "runtime_policy": delta.get("runtime_policy") or "exact_match_only",
                    "risk_level": delta.get("risk_level") or "low",
                    "specificity": delta.get("specificity") or "narrow",
                    "contrast_signal": delta.get("contrast_signal") or task_case.get("case_type") or "unknown",
                    "task_pattern": delta.get("task_pattern") or "",
                    "task_category": delta.get("task_category") or [],
                    "retrieval_tags": delta.get("retrieval_tags") or delta.get("tags") or {},
                    "applicability": applicability,
                    "trigger": delta.get("trigger") or activation_hint or "",
                    "core_rule": delta.get("core_rule") or skill.get("core_rule") or "",
                    "completion_condition": (
                        delta.get("completion_condition")
                        or skill.get("completion_condition")
                        or skill.get("completion_conditions")
                        or []
                    ),
                    "failure_analysis": delta.get("failure_analysis") or delta.get("solves") or skill.get("solves") or lesson.get("why_it_matters") or "",
                    "verifier_feedback": delta.get("verifier_feedback") or action_contract.get("observed_feedback") or verifier_evidence.get("feedback_labels") or write_contract.get("verifier_feedback_seen") or [],
                    "correct_reasoning_flow": delta.get("correct_reasoning_flow") or skill.get("success_contrast") or lesson.get("flow") or [],
                    "function_use": function_roles,
                    "function_roles": function_roles,
                    "functions_used": functions_used,
                    "function_role_plan": function_role_plan,
                    "preconditions_before_write": delta.get("preconditions_before_write") or [],
                    "finalization_conditions": (
                        delta.get("finalization_conditions")
                        or delta.get("completion_condition")
                        or skill.get("completion_condition")
                        or finalization_rule.get("must_include")
                        or []
                    ),
                    "final_action_contract": delta.get("final_action_contract") or finalization_rule,
                    "write_action_contract": delta.get("write_action_contract") or write_contract,
                    "response_examples": delta.get("response_examples") or {},
                    "response_contract": response_contract,
                    "obligation_lifecycle": delta.get("obligation_lifecycle") or state_obligation,
                    "state_transition_rules": delta.get("state_transition_rules") or action_contract.get("state_transition") or [],
                    "monitoring_bounds": delta.get("monitoring_bounds") or [],
                    "success_patterns": delta.get("success_patterns") or skill.get("success_contrast") or delta.get("do") or lesson.get("do") or delta.get("guidance") or [],
                    "common_logic_errors": delta.get("common_logic_errors") or skill.get("failure_contrast") or delta.get("avoid") or lesson.get("avoid") or [],
                    "recovery_actions": delta.get("recovery_actions") or skill.get("recovery") or delta.get("recover") or lesson.get("recover") or delta.get("recovery") or [],
                    "efficiency_tips": delta.get("efficiency_tips") or skill.get("efficiency") or delta.get("efficiency") or lesson.get("efficiency") or [],
                    "related_functions": delta.get("related_functions") or functions_used,
                    "direct_write_functions": delta.get("direct_write_functions") or [],
                    "prerequisite_function_families": delta.get("prerequisite_function_families") or [],
                    "example_functions": delta.get("example_functions") or functions_used,
                    "related_function_patterns": delta.get("related_function_patterns") or [],
                    "related_skills": [],
                    "runtime_prompt_view": " ".join(
                        (
                            delta.get("success_patterns")
                            or ([skill.get("core_rule")] if skill.get("core_rule") else [])
                            or delta.get("completion_condition")
                            or skill.get("completion_condition")
                            or skill.get("success_contrast")
                            or delta.get("do")
                            or lesson.get("do")
                            or delta.get("state_transition_rules")
                            or delta.get("monitoring_bounds")
                            or (delta.get("obligation_lifecycle") or state_obligation or {}).get("do_not_finalize_until")
                            or delta.get("guidance")
                            or []
                        )[:2]
                    ),
                    "status": "needs_review" if task_case.get("case_type") == "all_failed" else "candidate",
                    "confidence": delta.get("confidence") or "low",
                },
                "reason": "dry run patch generated without LLM",
            }
        )
    return {"patches": patches, "relations": [], "rejected_deltas": []}


def _list_field(value: Any, *, limit: int = 3, char_limit: int = 260) -> list[str]:
    return _first_text_items(value, limit=limit, char_limit=char_limit)


def compact_text(value: Any, *, limit: int = 520) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "..."


def reflector_delta_to_active_card(
    *,
    delta: dict[str, Any],
    task_case: dict[str, Any],
    packet: dict[str, Any],
    task_index: int,
    delta_index: int,
) -> dict[str, Any]:
    """Convert one Reflector delta directly into a runtime skill card.

    This is intentionally less selective than the Curator path. It preserves
    the Reflector-shaped schema and marks every candidate active, which makes it
    a clean ablation for measuring the value of curation, deduplication, and
    scope narrowing.
    """

    skill = delta.get("skill") if isinstance(delta.get("skill"), dict) else {}
    evidence = delta.get("evidence") if isinstance(delta.get("evidence"), dict) else {}
    title = compact_text(delta.get("title") or delta.get("proposed_title") or "Reflector-only skill", limit=120)
    applies_when = compact_text(delta.get("applies_when") or delta.get("trigger") or "", limit=520)
    solves = compact_text(delta.get("solves") or delta.get("failure_analysis") or skill.get("solves") or "", limit=520)
    core_rule = compact_text(skill.get("core_rule") or delta.get("core_rule") or "", limit=520)
    card_id = f"skill::skill_{stable_hash(['reflector_only', packet.get('packet_id'), task_index, delta_index, title, core_rule])[:12]}"
    tags = _flat_tag_items(delta.get("tags") or delta.get("retrieval_tags"), limit=8)
    if not tags:
        tags = _flat_tag_items([title, applies_when, solves], limit=8)
    functions_used = sorted({str(x) for x in (delta.get("functions_used") or []) if "." in str(x)})
    if not functions_used:
        functions_used = sorted(all_card_functions(delta))
    return {
        "card_id": card_id,
        "title": title,
        "applies_when": applies_when,
        "solves": solves,
        "tags": tags,
        "skill": {
            "core_rule": core_rule,
            "completion_condition": _list_field(skill.get("completion_condition") or delta.get("completion_condition"), limit=3),
            "success_contrast": _list_field(skill.get("success_contrast") or delta.get("success_patterns"), limit=3),
            "failure_contrast": _list_field(skill.get("failure_contrast") or delta.get("common_logic_errors"), limit=3),
            "recovery": _list_field(skill.get("recovery") or delta.get("recovery_actions") or delta.get("recover"), limit=2),
            "efficiency": _list_field(skill.get("efficiency") or delta.get("efficiency_tips") or delta.get("efficiency"), limit=2),
        },
        "evidence": {
            "observed_feedback": _list_field(evidence.get("observed_feedback") or delta.get("verifier_feedback"), limit=3),
            "state_transition": _list_field(evidence.get("state_transition") or delta.get("state_transition_rules"), limit=2),
            "good_examples": _list_field(evidence.get("good_examples"), limit=2, char_limit=320),
            "bad_examples": _list_field(evidence.get("bad_examples"), limit=2, char_limit=320),
        },
        "functions_used": functions_used,
        "memory_type": "skill",
        "runtime_policy": "exact_match_only",
        "status": "active",
        "support_level": "single",
        "contrast_signal": task_case.get("case_type") or "unknown",
        "confidence": delta.get("confidence") if delta.get("confidence") in {"low", "medium", "high"} else "medium",
        "runtime_prompt_view": "",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--output-root", default="skill_memory_runs")
    ap.add_argument("--ability", default="execution")
    ap.add_argument("--task-count", type=int, default=10)
    ap.add_argument("--min-trajectories", type=int, default=3)
    ap.add_argument("--max-spans-per-trajectory", type=int, default=999)
    ap.add_argument("--adaptive-fallback-max-spans-per-trajectory", type=int, default=0)
    ap.add_argument("--adaptive-fallback-reflector-token-threshold", type=int, default=0)
    ap.add_argument(
        "--function-bank",
        default="",
        help="Optional JSONL Function Card bank. Omit to build Skill Cards without related Function Card context.",
    )
    ap.add_argument("--model", default="gpt-5.5")
    ap.add_argument("--reasoning-effort", default="medium")
    ap.add_argument("--reflector-prompt", default="code/prompts/skill_reflector_prompt.md")
    ap.add_argument("--curator-prompt", default="code/prompts/skill_curator_prompt.md")
    ap.add_argument("--reflection-focus-dir", default="code/prompts/reflection_focus")
    ap.add_argument("--top-k-memory", type=int, default=5)
    ap.add_argument("--curator-dry-run", action="store_true")
    ap.add_argument("--reflector-only", action="store_true", help="Ablation: store Reflector deltas directly as active Skill Cards and skip Curator calls.")
    ap.add_argument("--start-task-index", type=int, default=1, help="Resume from this 1-based selected packet index.")
    ap.add_argument("--end-task-index", type=int, default=0, help="Optional inclusive 1-based selected packet index to stop at.")
    ap.add_argument("--initial-skill-bank", default="", help="Optional JSONL skill bank to load before processing resumed packets.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--save-debug-artifacts", action="store_true")
    args = ap.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    if not args.dry_run:
        if args.model != "gpt-5.5" or args.reasoning_effort not in {"high", "medium"}:
            raise SystemExit("Refusing to run: use --model gpt-5.5 --reasoning-effort high|medium.")
        if not os.environ.get("AZURE_OPENAI_BASE_URL") or not (os.environ.get("AZURE_OPENAI_API_KEY") or os.environ.get("AZURE_OPENAI_USE_AAD")):
            raise SystemExit("Missing Azure GPT-5.5 configuration in environment.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_root) / timestamp
    ability_name = str(args.ability or "all").strip().lower() or "all"
    memory_dir = run_dir / "memory_banks" / ability_name
    graph_dir = run_dir / "graph"
    updates_dir = run_dir / "updates"
    feedback_dir = run_dir / "feedback"
    validation_dir = run_dir / "validation"
    logs_dir = run_dir / "logs"
    debug_root = run_dir / "debug"
    stable_debug_root = debug_root if args.save_debug_artifacts else None
    for directory in (memory_dir,):
        directory.mkdir(parents=True, exist_ok=True)
    if stable_debug_root:
        for directory in (graph_dir, updates_dir, feedback_dir, validation_dir, logs_dir, debug_root):
            directory.mkdir(parents=True, exist_ok=True)

    records = read_jsonl(Path(args.audit))
    all_packets = build_task_contrast_packets(
        records,
        max_spans_per_trajectory=args.max_spans_per_trajectory,
        min_trajectories=args.min_trajectories,
    )
    ability_filter = None if str(args.ability or "").lower() in {"", "all", "any", "*"} else args.ability
    packets = select_distinctive_packets(
        all_packets,
        ability_filter,
        args.task_count,
        min_trajectories=args.min_trajectories,
    )
    if len(packets) < args.task_count:
        raise SystemExit(f"Only found {len(packets)} packets for ability={ability_filter or 'all'}; requested {args.task_count}.")

    reflector_template = (REPO_ROOT / args.reflector_prompt).read_text(encoding="utf-8")
    curator_template = (REPO_ROOT / args.curator_prompt).read_text(encoding="utf-8")
    reflection_focus_dir = REPO_ROOT / args.reflection_focus_dir
    function_bank = read_jsonl(REPO_ROOT / args.function_bank) if args.function_bank else []

    fallback_packet_by_id: dict[str, dict[str, Any]] = {}
    if (
        args.adaptive_fallback_max_spans_per_trajectory
        and args.adaptive_fallback_max_spans_per_trajectory > 0
        and args.adaptive_fallback_max_spans_per_trajectory < args.max_spans_per_trajectory
    ):
        fallback_packets = build_task_contrast_packets(
            records,
            max_spans_per_trajectory=args.adaptive_fallback_max_spans_per_trajectory,
            min_trajectories=args.min_trajectories,
        )
        fallback_packet_by_id = {str(packet.get("packet_id")): packet for packet in fallback_packets if packet.get("packet_id")}

    selection_rows = []
    adapted_packets: list[dict[str, Any]] = []
    for i, packet in enumerate(packets, start=1):
        focus_block = load_reflection_focus_block(packet.get("ability") or ability_filter, reflection_focus_dir)
        prompt_tokens = estimated_tokens(render_reflector_prompt(reflector_template, packet, [], focus_block))
        fallback_reason = ""
        selected_packet = packet
        if (
            fallback_packet_by_id
            and args.adaptive_fallback_reflector_token_threshold
            and prompt_tokens > args.adaptive_fallback_reflector_token_threshold
        ):
            fallback_packet = fallback_packet_by_id.get(str(packet.get("packet_id")))
            if fallback_packet:
                selected_packet = fallback_packet
                fallback_reason = (
                    f"reflector_prompt_estimate>{args.adaptive_fallback_reflector_token_threshold}; "
                    f"using max_spans_per_trajectory={args.adaptive_fallback_max_spans_per_trajectory}"
                )
        adapted_packets.append(selected_packet)
        selection_rows.append(
            {
                "task_index": i,
                "packet_id": selected_packet.get("packet_id"),
                "ability": selected_packet.get("ability"),
                "case_hint": (selected_packet.get("cross_trajectory_contrast") or {}).get("case_hint"),
                "outcomes": (selected_packet.get("cross_trajectory_contrast") or {}).get("outcomes"),
                "score": distinctive_score(selected_packet),
                "visible_differences": (selected_packet.get("cross_trajectory_contrast") or {}).get("visible_differences"),
                "adaptive_fallback_applied": bool(fallback_reason),
                "adaptive_fallback_reason": fallback_reason,
                "full_reflector_prompt_estimated_tokens": prompt_tokens,
                "selected_max_spans_per_trajectory": (
                    args.adaptive_fallback_max_spans_per_trajectory if fallback_reason else args.max_spans_per_trajectory
                ),
            }
        )
    packets = adapted_packets
    write_jsonl(run_dir / "task_contrast_packets.jsonl", packets)
    if args.save_debug_artifacts:
        write_jsonl(logs_dir / "selected_task_report.jsonl", selection_rows)

    bank: list[dict[str, Any]] = read_jsonl(Path(args.initial_skill_bank)) if args.initial_skill_bank else []
    meta: list[dict[str, Any]] = []
    reflector_outputs = []
    delta_rows = []
    routed_rows = []
    curator_rows = []
    applied_rows = []
    update_log_rows = []
    llm_log = []
    relation_rows: list[dict[str, Any]] = []
    graph_rows: list[dict[str, Any]] = []
    graph_warning_rows: list[dict[str, Any]] = []
    function_suggestion_rows: list[dict[str, Any]] = []

    start_task_index = max(1, int(args.start_task_index or 1))
    end_task_index = int(args.end_task_index or 0)
    if end_task_index <= 0:
        end_task_index = len(packets)
    end_task_index = min(len(packets), max(start_task_index, end_task_index))
    for task_index, packet in enumerate(packets[start_task_index - 1 : end_task_index], start=start_task_index):
        relevant = retrieve_relevant_skill_cards(packet, bank, top_k=args.top_k_memory)
        focus_block = load_reflection_focus_block(packet.get("ability") or ability_filter, reflection_focus_dir)
        reflector_prompt = render_reflector_prompt(reflector_template, packet, relevant, focus_block)
        reflector_raw = ""
        reflector_call_meta: dict[str, Any] = {}
        if args.dry_run:
            reflector_obj = dry_reflector(packet)
            reflector_status = "dry_run"
        else:
            try:
                reflector_raw, reflector_obj, reflector_call_meta = call_and_parse_gpt55(
                    reflector_prompt,
                    args.model,
                    args.reasoning_effort,
                    parse_reflector,
                    stage="skill_reflector",
                )
                reflector_status = "ok"
            except Exception as exc:
                if fail_on_llm_error():
                    raise
                reflector_obj = dry_reflector(packet)
                reflector_obj["error"] = compact_error(exc)
                reflector_status = "error_fallback"
        reflector_outputs.append(
            {
                "task_index": task_index,
                "packet_id": packet.get("packet_id"),
                "status": reflector_status,
                "prompt_estimated_tokens": estimated_tokens(reflector_prompt),
                "output": reflector_obj,
            }
        )
        llm_log.append(
            {
                "timestamp": utc_now(),
                "stage": "skill_reflector",
                "task_index": task_index,
                "packet_id": packet.get("packet_id"),
                "model": args.model,
                "reasoning_effort": args.reasoning_effort,
                "status": reflector_status,
                **llm_token_fields(reflector_prompt, reflector_obj, reflector_call_meta),
            }
        )
        if args.save_debug_artifacts:
            write_jsonl(logs_dir / "llm_call_log.jsonl", llm_log)
        task_case = task_case_from_packet(packet)
        deltas = (reflector_obj.get("deltas") or [])[:3]
        reflector_title_functions = title_function_map_from_deltas(deltas)
        for rel in reflector_obj.get("skill_relations") or []:
            if isinstance(rel, dict):
                relation_rows.append({"source": "reflector", "task_index": task_index, "packet_id": packet.get("packet_id"), **attach_relation_functions(rel, reflector_title_functions)})
        for suggestion in reflector_obj.get("function_card_suggestions") or []:
            if isinstance(suggestion, dict):
                function_suggestion_rows.append({"source": "reflector", "task_index": task_index, "packet_id": packet.get("packet_id"), **suggestion})
        for delta_index, delta in enumerate(deltas, start=1):
            delta_rows.append(
                {
                    "task_index": task_index,
                    "packet_id": packet.get("packet_id"),
                    "task_case": task_case,
                    "delta_index": delta_index,
                    "delta": delta,
                }
            )
        if args.save_debug_artifacts:
            droot = debug_root / f"task_{task_index:02d}_{stable_hash(packet.get('packet_id'))[:10]}"
            droot.mkdir(parents=True, exist_ok=True)
            write_json(droot / "packet.json", packet)
            (droot / "reflector_prompt_rendered.txt").write_text(reflector_prompt, encoding="utf-8")
            if reflector_raw:
                (droot / "reflector_raw_llm_output.txt").write_text(reflector_raw, encoding="utf-8")
            write_json(droot / "reflector_output.json", reflector_obj)

        for delta_index, delta in enumerate(deltas, start=1):
            if args.reflector_only:
                card = reflector_delta_to_active_card(
                    delta=delta,
                    task_case=task_case,
                    packet=packet,
                    task_index=task_index,
                    delta_index=delta_index,
                )
                bank.append(normalize_runtime_card(card, default_status="active"))
                applied = [
                    {
                        "operation": "REFLECTOR_ONLY_ADD_CARD",
                        "target_card_id": card.get("card_id"),
                        "status_before": None,
                        "status_after": "active",
                        "reason": "Reflector-only ablation stores the delta directly without Curator filtering.",
                    }
                ]
                applied_rows.append({"task_index": task_index, "delta_index": delta_index, "packet_id": packet.get("packet_id"), "applied": applied})
                update_log_rows.append(
                    {
                        "task_index": task_index,
                        "delta_index": delta_index,
                        "scenario_id_hash": packet.get("source_scenario_hash"),
                        "case_type": task_case.get("case_type") or (packet.get("cross_trajectory_contrast") or {}).get("case_hint"),
                        "delta_count": 1,
                        "deltas_summary": [
                            {
                                "proposed_title": delta.get("title") or delta.get("proposed_title"),
                                "insight_type": delta.get("insight_type") or delta.get("delta_type"),
                                "confidence": delta.get("confidence"),
                            }
                        ],
                        "applied_patches": applied,
                        "affected_cards": [str(card.get("card_id"))],
                        "new_cards": [str(card.get("card_id"))],
                        "warnings": [],
                    }
                )
                if args.save_debug_artifacts:
                    droot = debug_root / f"task_{task_index:02d}_{stable_hash(packet.get('packet_id'))[:10]}" / f"delta_{delta_index:02d}"
                    droot.mkdir(parents=True, exist_ok=True)
                    write_json(droot / "delta.json", delta)
                    write_json(droot / "reflector_only_card.json", card)
                write_stable_outputs(run_dir, memory_dir, packets, bank, meta)
                if args.save_debug_artifacts:
                    write_debug_outputs(
                        debug_root,
                        graph_rows=graph_rows,
                        delta_rows=delta_rows,
                        applied_rows=applied_rows,
                        update_log_rows=update_log_rows,
                        function_suggestion_rows=function_suggestion_rows,
                        llm_log=llm_log,
                        selection_rows=selection_rows,
                        internal_bank=bank,
                    )
                continue

            current_relevant_cards = retrieve_relevant_skill_cards({"packet": packet, "delta": delta}, bank, top_k=args.top_k_memory)
            route = {
                "task_index": task_index,
                "packet_id": packet.get("packet_id"),
                "task_case": task_case,
                "delta_index": delta_index,
                "delta": delta,
                "current_relevant_skill_cards": current_relevant_cards,
            }
            routed_rows.append(route)

            fn_cards = related_function_cards([delta], function_bank)
            bank_summary = None
            if "{{bank_summary_json}}" in curator_template:
                delta_text = delta_retrieval_text(delta)
                documents = [skill_retrieval_text(card) for card in bank]
                scores = bm25_scores(delta_text, documents)
                ranked = sorted(zip(scores, bank), key=lambda item: item[0], reverse=True)[:3]
                bank_summary = {
                    "total_cards": len(bank),
                    "most_similar_existing": [
                        {
                            "card_id": card.get("card_id"),
                            "title": card.get("title"),
                            "similarity": round(float(score), 2),
                        }
                        for score, card in ranked
                        if score > 0
                    ],
                }
            curator_prompt = render_curator_prompt(
                curator_template,
                current_relevant_cards,
                [delta],
                fn_cards,
                bank_summary=bank_summary,
            )
            curator_raw = ""
            curator_call_meta: dict[str, Any] = {}
            if args.dry_run or args.curator_dry_run:
                curator_obj = dry_curator([delta], task_case)
                curator_status = "dry_run"
            else:
                try:
                    curator_raw, curator_obj, curator_call_meta = call_and_parse_gpt55(
                        curator_prompt,
                        args.model,
                        args.reasoning_effort,
                        parse_curator,
                        stage="skill_curator",
                    )
                    curator_status = "ok"
                except Exception as exc:
                    if fail_on_llm_error():
                        raise
                    curator_obj = dry_curator([delta], task_case)
                    curator_obj["error"] = compact_error(exc)
                    curator_status = "error_fallback"
            patches = curator_obj.get("patches") or []
            curator_title_functions = title_function_map_from_patches(patches)
            for rel in curator_obj.get("relations") or []:
                if isinstance(rel, dict):
                    relation_rows.append(
                        {
                            "source": "curator",
                            "task_index": task_index,
                            "delta_index": delta_index,
                            "packet_id": packet.get("packet_id"),
                            **attach_relation_functions(rel, curator_title_functions),
                        }
                    )
            bank, meta, applied = apply_skill_patches(
                bank,
                meta,
                patches,
                task_index=task_index,
                task_case_type_value=task_case.get("case_type"),
                source_hash_value=stable_hash(["task_source", packet.get("source_scenario_hash")]),
            )
            graph_rows, graph_warnings = materialize_skill_graph(bank, relation_rows, graph_rows)
            task_warning_rows = []
            for warning in graph_warnings:
                warning_row = {"task_index": task_index, "delta_index": delta_index, **warning}
                graph_warning_rows.append(warning_row)
                task_warning_rows.append(warning_row)
            curator_rows.append(
                {
                    "task_index": task_index,
                    "delta_index": delta_index,
                    "packet_id": packet.get("packet_id"),
                    "task_case": task_case,
                    "status": curator_status,
                    "prompt_estimated_tokens": estimated_tokens(curator_prompt),
                    "related_function_card_count": len(fn_cards),
                    "relevant_skill_card_count": len(current_relevant_cards),
                    "curator_output": curator_obj,
                }
            )
            applied_row = {"task_index": task_index, "delta_index": delta_index, "packet_id": packet.get("packet_id"), "applied": applied}
            applied_rows.append(applied_row)
            applied_patch_summaries = [
                {
                    "operation": row.get("operation"),
                    "target_card_id": row.get("target_card_id"),
                    "status_before": row.get("status_before"),
                    "status_after": row.get("status_after"),
                    "reason": row.get("reason"),
                }
                for row in applied
                if row.get("operation") != "RELATED_SKILL_RESOLUTION_WARNING"
            ]
            update_log_rows.append(
                {
                    "task_index": task_index,
                    "delta_index": delta_index,
                    "scenario_id_hash": packet.get("source_scenario_hash"),
                    "case_type": task_case.get("case_type") or (packet.get("cross_trajectory_contrast") or {}).get("case_hint"),
                    "delta_count": 1,
                    "deltas_summary": [
                        {
                            "proposed_title": delta.get("title") or delta.get("proposed_title"),
                            "insight_type": delta.get("insight_type") or delta.get("delta_type"),
                            "confidence": delta.get("confidence"),
                        }
                    ],
                    "applied_patches": applied_patch_summaries,
                    "affected_cards": sorted({str(row.get("target_card_id")) for row in applied_patch_summaries if row.get("target_card_id")}),
                    "new_cards": sorted({str(row.get("target_card_id")) for row in applied_patch_summaries if row.get("operation") == "ADD_CARD" and row.get("target_card_id")}),
                    "warnings": task_warning_rows
                    + [
                        {"warning": "unresolved_related_skill", **row}
                        for row in applied
                        if row.get("operation") == "RELATED_SKILL_RESOLUTION_WARNING"
                    ],
                }
            )
            llm_log.append(
                {
                    "timestamp": utc_now(),
                    "stage": "skill_curator",
                    "task_index": task_index,
                    "delta_index": delta_index,
                    "packet_id": packet.get("packet_id"),
                    "model": args.model,
                    "reasoning_effort": args.reasoning_effort,
                    "status": curator_status,
                    **llm_token_fields(curator_prompt, curator_obj, curator_call_meta),
                }
            )

            if args.save_debug_artifacts:
                droot = debug_root / f"task_{task_index:02d}_{stable_hash(packet.get('packet_id'))[:10]}" / f"delta_{delta_index:02d}"
                droot.mkdir(parents=True, exist_ok=True)
                (droot / "curator_prompt_rendered.txt").write_text(curator_prompt, encoding="utf-8")
                if curator_raw:
                    (droot / "curator_raw_llm_output.txt").write_text(curator_raw, encoding="utf-8")
                write_json(droot / "delta.json", delta)
                write_json(droot / "curator_output.json", curator_obj)

            write_stable_outputs(run_dir, memory_dir, packets, bank, meta)
            if args.save_debug_artifacts:
                write_debug_outputs(
                    debug_root,
                    graph_rows=graph_rows,
                    delta_rows=delta_rows,
                    applied_rows=applied_rows,
                    update_log_rows=update_log_rows,
                    function_suggestion_rows=function_suggestion_rows,
                    llm_log=llm_log,
                    selection_rows=selection_rows,
                    internal_bank=bank,
                )

        write_stable_outputs(run_dir, memory_dir, packets, bank, meta)
        if args.save_debug_artifacts:
            write_debug_outputs(
                debug_root,
                graph_rows=graph_rows,
                delta_rows=delta_rows,
                applied_rows=applied_rows,
                update_log_rows=update_log_rows,
                function_suggestion_rows=function_suggestion_rows,
                llm_log=llm_log,
                selection_rows=selection_rows,
                internal_bank=bank,
            )

    graph_rows, graph_warning_rows = materialize_skill_graph(bank, relation_rows, [])
    graph_active_rows, active_graph_warnings = active_skill_graph_with_warnings(bank, graph_rows)
    for warning in active_graph_warnings:
        graph_warning_rows.append({"section": "skill_graph_active", **warning})
    runtime_view_with_candidates = render_runtime_view(bank, include_candidate=True)
    valid_functions = {str(card.get("tool")) for card in function_bank if card.get("tool")}
    for packet in packets:
        valid_functions.update(related_functions_from_packet(packet))
    compact_bank, compact_meta, runtime_view_active = write_stable_outputs(
        run_dir,
        memory_dir,
        packets,
        bank,
        meta,
        valid_functions=valid_functions,
    )
    debug_skill_index = build_skill_retrieval_index(bank, meta)
    if args.save_debug_artifacts:
        write_debug_outputs(
            debug_root,
            graph_rows=graph_rows,
            graph_active_rows=graph_active_rows,
            graph_warning_rows=graph_warning_rows,
            delta_rows=delta_rows,
            applied_rows=applied_rows,
            update_log_rows=update_log_rows,
            function_suggestion_rows=function_suggestion_rows,
            llm_log=llm_log,
            selection_rows=selection_rows,
            internal_bank=bank,
            runtime_with_candidates=runtime_view_with_candidates,
            compact_meta=compact_meta,
            skill_index=debug_skill_index,
            runtime_active=runtime_view_active,
        )

    errors = []
    warnings = []
    valid_skill_ids = {str(card.get("card_id")) for card in compact_bank if card.get("card_id")}
    meta_by_id = {str(row.get("card_id")): row for row in compact_meta if row.get("card_id")}
    for idx, card in enumerate(compact_bank, start=1):
        for error in runtime_card_validation_errors(card, valid_functions=valid_functions or None, valid_skill_ids=valid_skill_ids):
            errors.append({"line": idx, "card_id": card.get("card_id"), "error": error})
        for warning in runtime_card_validation_warnings(card, meta_by_id.get(str(card.get("card_id"))), valid_functions=valid_functions or None):
            warnings.append({"line": idx, "card_id": card.get("card_id"), "warning": warning})
    internal_bank_by_id = {str(card.get("card_id")): card for card in bank if card.get("card_id")}
    for idx, row in enumerate(compact_meta, start=1):
        card_id = str(row.get("card_id") or "")
        for error in meta_validation_errors(row, internal_bank_by_id.get(card_id)):
            errors.append({"line": idx, "card_id": card_id, "error": error, "section": "skill_memory_meta"})
    if args.save_debug_artifacts:
        for idx, edge in enumerate(graph_rows, start=1):
            for error in graph_validation_errors(edge, {str(c.get("card_id")) for c in bank if c.get("card_id")}, internal_bank_by_id):
                errors.append({"line": idx, "edge_id": edge.get("edge_id"), "error": error, "section": "skill_graph"})
        for idx, edge in enumerate(graph_active_rows, start=1):
            for error in graph_validation_errors(edge, {str(c.get("card_id")) for c in bank if c.get("card_id")}, internal_bank_by_id, active_only=True):
                errors.append({"line": idx, "edge_id": edge.get("edge_id"), "error": error, "section": "skill_graph_active"})
        for warning in graph_warning_rows:
            warnings.append({"section": "skill_graph", "warning": warning})
    for idx, packet in enumerate(packets, start=1):
        for warning in packet_schema_warnings(packet):
            warnings.append({"line": idx, "packet_id": packet.get("packet_id"), "section": "task_contrast_packets", "warning": warning})
    for idx, row in enumerate(runtime_view_active, start=1):
        for error in runtime_card_validation_errors(row, valid_functions=valid_functions or None, valid_skill_ids=valid_skill_ids):
            errors.append({"line": idx, "card_id": row.get("card_id"), "error": error, "section": "runtime_view_active"})
    runtime_policy_counts = Counter(str(c.get("runtime_policy") or "unknown") for c in bank if c.get("status") == "active")
    single_source_active_cards = [
        c for c in bank if c.get("status") == "active" and c.get("support_level") == "single"
    ]
    single_source_default_retrieval_cards = [
        c for c in single_source_active_cards if c.get("runtime_policy") == "default_retrieval"
    ]
    if args.save_debug_artifacts:
        write_jsonl(logs_dir / "llm_call_log.jsonl", llm_log)
        write_jsonl(validation_dir / "validation_errors.jsonl", errors)
        write_jsonl(validation_dir / "validation_warnings.jsonl", warnings)
    summary = {
        "run_dir": str(run_dir),
        "audit": args.audit,
        "ability": ability_filter or "all",
        "selected_task_count": len(packets),
        "trajectory_count_used": sum(int(p.get("trajectory_count") or 0) for p in packets),
        "reflector_calls": sum(1 for row in llm_log if row.get("stage") == "skill_reflector" and row.get("status") == "ok"),
        "curator_calls": sum(1 for row in llm_log if row.get("stage") == "skill_curator" and row.get("status") == "ok"),
        "estimated_prompt_tokens": sum(int(row.get("prompt_estimated_tokens") or 0) for row in llm_log),
        "estimated_output_tokens": sum(int(row.get("output_estimated_tokens") or 0) for row in llm_log),
        "provider_input_tokens": sum(int(row.get("input_tokens") or 0) for row in llm_log if row.get("token_source") == "provider_usage"),
        "provider_output_tokens": sum(int(row.get("output_tokens") or 0) for row in llm_log if row.get("token_source") == "provider_usage"),
        "provider_total_tokens": sum(int(row.get("total_tokens") or 0) for row in llm_log if row.get("token_source") == "provider_usage"),
        "provider_usage_call_count": sum(1 for row in llm_log if row.get("token_source") == "provider_usage"),
        "estimated_usage_call_count": sum(1 for row in llm_log if row.get("token_source") != "provider_usage"),
        "skill_delta_count": len(delta_rows),
        "skill_card_count": len(bank),
        "skill_graph_edge_count": len(graph_rows),
        "skill_graph_active_edge_count": len(graph_active_rows),
        "function_card_suggestion_count": len(function_suggestion_rows),
        "runtime_skill_view_active_count": len(runtime_view_active),
        "runtime_skill_view_with_candidates_count": len(runtime_view_with_candidates),
        "runtime_candidates_included_by_default": False,
        "default_persisted_skill_files": ["skill_memory_bank.jsonl"],
        "debug_only_skill_files": ["skill_memory_meta.jsonl", "skill_index.jsonl", "runtime_skill_view_active.jsonl", "runtime_skill_view_with_candidates.jsonl"],
        "validation_error_count": len(errors),
        "validation_warning_count": len(warnings),
        "active_count": sum(1 for c in bank if c.get("status") == "active"),
        "candidate_count": sum(1 for c in bank if c.get("status") == "candidate"),
        "needs_review_count": sum(1 for c in bank if c.get("status") == "needs_review"),
        "deprecated_count": sum(1 for c in bank if c.get("status") == "deprecated"),
        "active_by_runtime_policy": dict(sorted(runtime_policy_counts.items())),
        "single_source_active_count": len(single_source_active_cards),
        "exact_match_only_active_count": runtime_policy_counts.get("exact_match_only", 0),
        "state_triggered_only_active_count": runtime_policy_counts.get("state_triggered_only", 0),
        "single_source_default_retrieval_count": len(single_source_default_retrieval_cards),
    }
    if args.save_debug_artifacts:
        write_json(validation_dir / "validation_summary.json", summary)
        write_json(logs_dir / "run_manifest.json", summary)
    report = [
        "# Skill Memory Build",
        "",
        f"- Run directory: `{run_dir}`",
        f"- Ability: `{ability_filter or 'all'}`",
        f"- Selected task groups: {len(packets)}",
        f"- Trajectories used: {summary['trajectory_count_used']}",
        f"- Reflector LLM calls: {summary['reflector_calls']}",
        f"- Curator LLM calls: {summary['curator_calls']}",
        f"- Skill deltas: {len(delta_rows)}",
        f"- Skill cards: {len(bank)}",
        f"- Skill graph edges: {len(graph_rows)}",
        f"- Active skill graph edges: {len(graph_active_rows)}",
        f"- Function-card suggestions: {len(function_suggestion_rows)}",
        f"- Runtime active view cards (debug-derived): {len(runtime_view_active)}",
        f"- Runtime with-candidates cards (debug-derived): {len(runtime_view_with_candidates)}",
        f"- Active by runtime_policy: {dict(sorted(runtime_policy_counts.items()))}",
        f"- Single-source active cards: {len(single_source_active_cards)}",
        f"- Exact-match-only active cards: {runtime_policy_counts.get('exact_match_only', 0)}",
        f"- State-triggered-only active cards: {runtime_policy_counts.get('state_triggered_only', 0)}",
        f"- Single-source default-retrieval cards: {len(single_source_default_retrieval_cards)}",
        "- Candidate cards included in default runtime view: no",
        f"- Validation errors: {len(errors)}",
        f"- Validation warnings: {len(warnings)}",
        f"- Estimated prompt tokens: {summary['estimated_prompt_tokens']}",
        f"- Estimated output tokens: {summary['estimated_output_tokens']}",
        "",
        "## Selected Tasks",
        "",
    ]
    for row in selection_rows:
        report.append(f"- Task {row['task_index']}: `{row['case_hint']}`, outcomes={row['outcomes']}, score={row['score']}")
    if args.save_debug_artifacts:
        (logs_dir / "run_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
