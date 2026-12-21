from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .io import estimated_tokens, read_json, stable_hash, write_json


FORBIDDEN_RUNTIME_MARKERS = (
    "## ACE Evolving Playbook",
    "## Runtime Skill and Function Memory (RTM)",
    "RTM Memory",
)


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return ""


def first_system_prompt(trace_path: Path) -> tuple[str, int | None]:
    for line_number, line in enumerate(
        trace_path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or row.get("type") != "llm_call":
            continue
        request = row.get("request")
        if not isinstance(request, dict):
            continue
        messages = request.get("messages")
        if not isinstance(messages, list):
            continue
        for message in messages:
            if isinstance(message, dict) and message.get("role") == "system":
                prompt = _message_text(message.get("content"))
                if prompt:
                    seq = row.get("seq")
                    return prompt, seq if isinstance(seq, int) else None
        raise ValueError(f"{trace_path}:{line_number}: first LLM call has no system prompt")
    raise ValueError(f"{trace_path}: no LLM call with a system prompt")


def materialize_selection(scenario_dir: Path, ability_root: Path) -> dict[str, Any]:
    trace_path = scenario_dir / "trace.jsonl"
    if not trace_path.is_file():
        raise FileNotFoundError(trace_path)
    bank_path = ability_root / "awm_workflows.txt"
    template_path = ability_root / "runtime_workflow_block.md"
    config_path = ability_root / "awm_runtime_config.json"
    for path in (bank_path, template_path, config_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    bank = bank_path.read_text(encoding="utf-8")
    template = template_path.read_text(encoding="utf-8")
    if template.count("{{workflows}}") != 1:
        raise ValueError(f"{template_path}: expected exactly one workflow marker")
    block = template.replace("{{workflows}}", bank.strip())
    config = read_json(config_path)
    prompt, llm_request_seq = first_system_prompt(trace_path)

    failures: list[str] = []
    bank_sha256 = stable_hash(bank)
    if config.get("bank_sha256") != bank_sha256:
        failures.append("runtime config bank hash does not match mounted bank")
    if prompt.count(block) != 1:
        failures.append("first LLM system prompt does not contain exactly one full workflow block")
    if prompt.count("## Agent Workflow Memory") != 1:
        failures.append("first LLM system prompt does not contain exactly one AWM marker")
    for marker in FORBIDDEN_RUNTIME_MARKERS:
        if marker in prompt:
            failures.append(f"forbidden runtime marker present: {marker}")
    if failures:
        raise ValueError(f"{scenario_dir}: " + "; ".join(failures))

    selection = {
        "schema_version": "awm_gaia2_runtime_selection_v1",
        "method": "agent_workflow_memory",
        "ability": config.get("ability"),
        "injected": True,
        "delivery": "full_ability_library_at_task_start",
        "retrieval": "none",
        "top_k": None,
        "function_cards": False,
        "pre_tool": False,
        "jit": False,
        "dynamic_reinjection": False,
        "bank_sha256": bank_sha256,
        "bank_estimated_tokens": estimated_tokens(bank),
        "rendered_block_estimated_tokens": estimated_tokens(block),
        "audit_source": "first_llm_request_system_prompt",
        "trace_sha256": stable_hash(trace_path.read_text(encoding="utf-8")),
        "llm_request_seq": llm_request_seq,
        "trace_prompt_verified": True,
    }
    selection_path = scenario_dir / "AWM_MEMORY_SELECTION.json"
    if selection_path.is_file():
        existing = read_json(selection_path)
        stable_fields = {
            key: value
            for key, value in selection.items()
            if key not in {"trace_sha256"}
        }
        if any(existing.get(key) != value for key, value in stable_fields.items()):
            raise ValueError(f"{selection_path}: existing selection audit disagrees with trace")
    write_json(selection_path, selection)
    return selection
