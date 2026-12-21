#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  # pragma: no cover - optional local convenience
    def load_dotenv(*_args, **_kwargs):
        return False

from function_memory_utils import (
    build_final_evidence_package,
    estimated_tokens,
    load_store_tool_dirs,
    read_json,
    read_jsonl,
    stable_hash,
    utc_now,
    validate_card,
    write_json,
    write_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def render_prompt(template: str, target_tool: str, package: dict) -> str:
    stats = package.get("aggregate_stats") or {}
    return (
        template.replace("{{target_tool}}", target_tool)
        .replace("{{deterministic_aggregate_stats_json}}", json.dumps(stats, ensure_ascii=False, indent=2, sort_keys=True))
        .replace("{{final_function_evidence_package_json}}", json.dumps(package, ensure_ascii=False, indent=2, sort_keys=True))
    )


def build_package_for_tool_dir(tool_dir: Path) -> dict:
    """Load evidence for one App.function.

    Historical builds used a full evidence store with files such as
    observations.jsonl and grouped_call_patterns.jsonl. The current compact
    pipeline materializes a single prompt_input.json per function. Support both
    layouts, but prefer prompt_input.json when present because it contains the
    already-compressed LLM-facing evidence.
    """

    prompt_input = tool_dir / "prompt_input.json"
    if prompt_input.exists():
        package = read_json(prompt_input)
        package.setdefault("target_tool", tool_dir.name.replace("__", "."))
        package.setdefault("packaging", {})
        package["packaging"]["source_layout"] = "prompt_input_json"
        package["packaging"]["estimated_tokens"] = estimated_tokens(package)
        return package
    return build_final_evidence_package(tool_dir)


def compact_package_for_prompt(package: dict, max_tokens: int = 120_000) -> dict:
    if (package.get("packaging") or {}).get("source_layout") == "prompt_input_json":
        # Prompt inputs are already compacted by 03_build_function_prompt_inputs.py.
        return package
    if estimated_tokens(package) <= max_tokens:
        return package
    compact = copy.deepcopy(package)
    compact["grouped_call_patterns"] = compact.get("grouped_call_patterns", [])[:12]
    compact["representative_observations"] = compact.get("representative_observations", [])[:8]
    compact["failure_contexts"] = compact.get("failure_contexts", [])[:20]
    for group in compact.get("grouped_call_patterns") or []:
        group["evidence_refs"] = (group.get("evidence_refs") or [])[:12]
        group["task_context_examples"] = (group.get("task_context_examples") or [])[:2]
        for collection in group.get("result_collections_summary") or []:
            collection.pop("sample_records_deidentified", None)
            collection.pop("records_compact_deidentified", None)
        for example in group.get("args_for_llm_examples") or group.get("args_deidentified_examples") or []:
            if isinstance(example, dict):
                for key in list(example.keys()):
                    value = example.get(key)
                    if isinstance(value, (dict, list)) or len(str(value)) > 120:
                        example[key] = "<COMPACTED_VALUE>"
    for obs in compact.get("representative_observations") or []:
        for collection in obs.get("result_collections_compact") or []:
            collection.pop("sample_records_deidentified", None)
            collection.pop("records_compact_deidentified", None)
        obs["local_context"] = {
            "previous_tools": (obs.get("local_context") or {}).get("previous_tools") or [],
            "next_tools": (obs.get("local_context") or {}).get("next_tools") or [],
        }
    compact.setdefault("packaging", {})
    compact["packaging"]["compacted_for_prompt"] = True
    compact["packaging"]["estimated_tokens_before_compaction"] = estimated_tokens(package)
    compact["packaging"]["estimated_tokens"] = estimated_tokens(compact)
    if estimated_tokens(compact) <= max_tokens:
        return compact
    minimal = {
        "target_tool": compact.get("target_tool"),
        "aggregate_stats": compact.get("aggregate_stats"),
        "grouped_call_patterns": compact.get("grouped_call_patterns", [])[:8],
        "result_contracts_seen": compact.get("result_contracts_seen"),
        "failure_contexts": compact.get("failure_contexts", [])[:12],
        "representative_observations": [],
        "evidence_refs": compact.get("evidence_refs", [])[:50],
        "packaging": {
            "compacted_for_prompt": True,
            "minimal_package": True,
            "estimated_tokens_before_compaction": estimated_tokens(package),
        },
    }
    minimal["packaging"]["estimated_tokens"] = estimated_tokens(minimal)
    return minimal


def dry_run_card(package: dict) -> dict:
    tool = package.get("target_tool")
    app, function = tool.split(".", 1) if "." in str(tool) else (tool, "")
    observations = package.get("representative_observations") or []
    arg_keys = sorted({k for obs in observations for k in (obs.get("arg_keys") or [])})
    card = {
        "card_id": f"function::{tool}",
        "app": app,
        "function": function,
        "tool": tool,
        "what_it_does": "Dry-run fixture card generated from deterministic evidence packaging; real pilot must replace this with GPT-5.5 reasoning high output.",
        "arguments": [
            {
                "name": key,
                "meaning": "Observed argument key; dry-run does not infer detailed semantics.",
                "value_form": "observed",
            }
            for key in arg_keys[:12]
        ],
        "returns": observations[0].get("result_summary") if observations else "unknown",
        "usage_rules": [f"Use {tool} only when the current task requires this observed app function."],
        "common_mistakes": [],
        "side_effects": [],
    }
    return strip_runtime_audit_fields(scrub_card_private_values(card))


RUNTIME_FORBIDDEN_KEYS = {
    "evidence_refs",
    "evidence_ref",
    "trajectory_id",
    "scenario_id",
    "global_step_id",
    "source_event_index",
    "claim_id",
    "model",
    "models_seen",
}


def strip_runtime_audit_fields(value):
    if isinstance(value, dict):
        return {
            key: strip_runtime_audit_fields(item)
            for key, item in value.items()
            if key not in RUNTIME_FORBIDDEN_KEYS
        }
    if isinstance(value, list):
        return [strip_runtime_audit_fields(item) for item in value]
    return value


def scrub_card_private_values(value):
    import re

    if isinstance(value, dict):
        return {k: scrub_card_private_values(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub_card_private_values(v) for v in value]
    if isinstance(value, str):
        if re.fullmatch(r"20\d{2}-\d{2}-\d{2}", value) or re.fullmatch(r"\d+\.\d+", value):
            return value
        if re.fullmatch(r"\d{8,}", value):
            return "<ID>"
        value = re.sub(r"\b\d{8,}\b", "<ID>", value)
        return value
    if isinstance(value, int) and len(str(abs(value))) >= 8:
        return "<NUMBER_OR_ID>"
    return value


def call_gpt55(prompt: str, model: str, reasoning_effort: str) -> dict:
    if model != "gpt-5.5" or reasoning_effort != "high":
        raise RuntimeError("Final card generation must use GPT-5.5 with reasoning_effort=high.")
    from rtm_gaia2.llm_clients import extract_json_object

    helper = REPO_ROOT / "code/scripts/llm_call_helper.py"
    deadline = int(os.environ.get("RTM_STAGE_DEADLINE_SECONDS") or "300")
    env = dict(os.environ)
    env.setdefault("RTM_LLM_TIMEOUT_SECONDS", str(max(30, min(270, deadline - 20))))
    env.setdefault("RTM_LLM_MAX_RETRIES", "0")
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
    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()[-1000:]
        stdout = (proc.stdout or "").strip()[-1000:]
        raise RuntimeError(f"GPT55 helper failed with code {proc.returncode}; stderr={stderr}; stdout={stdout}")
    try:
        payload = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"GPT55 helper returned non-JSON stdout: {(proc.stdout or '')[:500]}") from exc
    text = str(payload.get("text") or "")
    if not text.strip():
        raise RuntimeError("GPT55 helper returned empty text")
    obj = extract_json_object(text)
    if "new_card" in obj and isinstance(obj["new_card"], dict):
        obj = obj["new_card"]
    obj["_call_meta"] = {"usage": payload.get("usage") or {}, "api": payload.get("api")}
    return obj


def function_tool_priority(package: dict) -> tuple[int, int, int, str]:
    """Rank observed functions for GPT consolidation.

    Full per-function consolidation is expensive on large Time tasks. Prefer
    functions that are likely to affect task success at runtime: external writes,
    high-frequency search/read functions, and functions observed across multiple
    trajectories. Deprioritize environment-internal event injection helpers.
    """

    stats = package.get("aggregate_stats") if isinstance(package.get("aggregate_stats"), dict) else {}
    tool = str(package.get("target_tool") or "")
    app, function = tool.split(".", 1) if "." in tool else (tool, "")
    call_count = int(stats.get("call_count") or 0)
    write_count = int(stats.get("write_call_count") or 0)
    trajectory_count = int(stats.get("trajectory_count") or 0)
    internal_like = function.startswith("create_and_add") or function in {
        "add_product",
        "add_item_to_product",
        "add_discount_code",
        "update_crime_rate",
    }
    if internal_like:
        return (-10_000 + trajectory_count, trajectory_count, call_count, tool)
    app_bonus = {
        "Calendar": 90,
        "EmailClientV2": 90,
        "Shopping": 90,
        "MessagingAppV2": 80,
        "Chats": 80,
        "Contacts": 70,
        "CabApp": 65,
        "CityApp": 60,
        "RentAFlat": 45,
        "AgentUserInterface": 55,
    }.get(app, 20)
    action_bonus = 0
    if any(term in function for term in ("send", "reply", "checkout", "order", "add_calendar", "delete", "remove", "add_to_cart")):
        action_bonus += 260
    if any(term in function for term in ("search", "list", "get")):
        action_bonus += 220
    critical_terms = {
        "get_all_discount_codes": 520,
        "get_discount_code_info": 430,
        "get_crime_rate": 520,
        "search_events": 420,
        "get_calendar_events_from_to": 380,
        "read_today_calendar_events": 320,
        "search_emails": 420,
        "list_emails": 320,
        "search_product": 400,
        "get_product_details": 320,
        "list_recent_conversations": 360,
        "lookup_user_id": 260,
        "search_contacts": 320,
        "get_contacts": 260,
        "order_ride": 320,
    }
    action_bonus += critical_terms.get(function, 0)
    if app == "AgentUserInterface":
        action_bonus += 120
    score = (write_count * 18) + (trajectory_count * 35) + min(call_count, 80) + app_bonus + action_bonus
    return (score, trajectory_count, call_count, tool)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="gpt-5.5")
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--package-dir")
    ap.add_argument("--prompt-dir")
    ap.add_argument("--llm-call-log")
    ap.add_argument("--max-tools", type=int, default=0, help="Limit GPT consolidation to top-ranked observed functions; 0 means all.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Reuse existing function_card_outputs/*.json and continue missing tools.")
    args = ap.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    store = Path(args.store)
    output = Path(args.output)
    package_dir = Path(args.package_dir) if args.package_dir else output.parent / "final_function_evidence_packages"
    prompt_dir = Path(args.prompt_dir) if args.prompt_dir else output.parent / "final_function_card_prompts"
    package_dir.mkdir(parents=True, exist_ok=True)
    prompt_dir.mkdir(parents=True, exist_ok=True)
    template = (REPO_ROOT / "code/prompts/function_card_final_builder_prompt.md").read_text(encoding="utf-8")
    all_tool_dirs = load_store_tool_dirs(store)
    prebuilt_packages: dict[str, dict] = {}
    if args.max_tools and args.max_tools > 0:
        ranked = []
        for tool_dir in all_tool_dirs:
            package = build_package_for_tool_dir(tool_dir)
            prebuilt_packages[str(tool_dir)] = package
            ranked.append((function_tool_priority(package), tool_dir, package.get("target_tool")))
        ranked.sort(reverse=True, key=lambda item: item[0])
        selected = ranked[: args.max_tools]
        skipped = ranked[args.max_tools :]
        write_json(
            output.parent / "selected_function_tools.json",
            {
                "max_tools": args.max_tools,
                "selected": [
                    {"target_tool": tool, "priority": list(priority)}
                    for priority, _tool_dir, tool in selected
                ],
                "skipped": [
                    {"target_tool": tool, "priority": list(priority)}
                    for priority, _tool_dir, tool in skipped
                ],
            },
        )
        tool_dirs = [tool_dir for _priority, tool_dir, _tool in selected]
    else:
        tool_dirs = all_tool_dirs

    cards = []
    logs = []
    for tool_dir in tool_dirs:
        package = prebuilt_packages.get(str(tool_dir)) or build_package_for_tool_dir(tool_dir)
        package = compact_package_for_prompt(package, max_tokens=20_000)
        target_tool = package.get("target_tool")
        package_path = package_dir / f"{tool_dir.name}.json"
        write_json(package_path, package)
        prompt = render_prompt(template, str(target_tool), package)
        if estimated_tokens(prompt) > 120_000 and not args.dry_run:
            raise RuntimeError(f"Final prompt for {target_tool} exceeds 120000 estimated tokens after compaction.")
        prompt_path = prompt_dir / f"{tool_dir.name}.prompt.txt"
        prompt_path.write_text(prompt, encoding="utf-8")
        card_output = output.parent / "function_card_outputs" / f"{tool_dir.name}.json"
        if args.resume and card_output.exists():
            existing = read_json(card_output)
            card = existing.get("card") if isinstance(existing.get("card"), dict) else existing
            cards.append(strip_runtime_audit_fields(card))
            logs.append(
                {
                    "timestamp": utc_now(),
                    "target_tool": target_tool,
                    "call_type": "final_card_generation",
                    "model": args.model,
                    "reasoning_effort": args.reasoning_effort,
                    "input_estimated_tokens": estimated_tokens(prompt),
                    "output_estimated_tokens": estimated_tokens(card),
                    "status": "resumed_existing",
                    "output_file": str(output),
                    "validation_status": "pending",
                }
            )
            if args.llm_call_log:
                write_jsonl(Path(args.llm_call_log), logs)
            continue
        status = "ok"
        output_obj = None
        call_meta = {}
        try:
            if args.dry_run:
                card = dry_run_card(package)
                output_obj = {"card": card, "target_tool": target_tool, "dry_run": True}
            else:
                if not os.environ.get("AZURE_OPENAI_BASE_URL") or not os.environ.get("AZURE_OPENAI_API_KEY"):
                    raise RuntimeError("Missing Azure GPT-5.5 configuration.")
                output_obj = call_gpt55(prompt, args.model, args.reasoning_effort)
                call_meta = output_obj.pop("_call_meta", {}) if isinstance(output_obj, dict) else {}
                card = output_obj
            card = strip_runtime_audit_fields(card)
            if isinstance(output_obj, dict) and "card" in output_obj:
                output_obj["card"] = card
            cards.append(card)
            write_json(
                card_output,
                {
                    "target_tool": target_tool,
                    "card": card,
                    "aggregate_stats": package.get("aggregate_stats") or {},
                    "model": args.model,
                    "reasoning_effort": args.reasoning_effort,
                    "timestamp": utc_now(),
                },
            )
        except Exception as exc:
            status = f"error: {type(exc).__name__}: {exc}"
        log_row = {
            "timestamp": utc_now(),
            "target_tool": target_tool,
            "call_type": "final_card_generation",
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "input_estimated_tokens": estimated_tokens(prompt),
            "output_estimated_tokens": estimated_tokens(output_obj) if output_obj is not None else 0,
            "status": status if not args.dry_run else "dry_run_fixture",
            "output_file": str(output),
            "validation_status": "pending",
        }
        usage = call_meta.get("usage") if isinstance(call_meta, dict) else {}
        if isinstance(usage, dict) and usage:
            input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
            output_tokens = usage.get("output_tokens", usage.get("completion_tokens"))
            cached_tokens = (usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            if isinstance(input_tokens, (int, float)):
                log_row["input_tokens"] = int(input_tokens)
            if isinstance(output_tokens, (int, float)):
                log_row["output_tokens"] = int(output_tokens)
            if isinstance(cached_tokens, (int, float)):
                log_row["cached_input_tokens"] = int(cached_tokens)
            log_row["api"] = call_meta.get("api")
        logs.append(log_row)
        if args.llm_call_log:
            write_jsonl(Path(args.llm_call_log), logs)
        if status.startswith("error") and os.environ.get("RTM_FUNCTION_CARD_STOP_ON_ERROR") == "1":
            break
    if cards:
        write_jsonl(output, cards)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("", encoding="utf-8")
    if args.llm_call_log:
        write_jsonl(Path(args.llm_call_log), logs)
    print(json.dumps({"output": str(output), "card_count": len(cards), "llm_call_count": len(logs)}, indent=2))


if __name__ == "__main__":
    main()
