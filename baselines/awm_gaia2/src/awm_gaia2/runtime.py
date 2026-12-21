from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from .io import stable_hash, utc_now, write_json
from .workflows import validate_workflow_bank


def prepare_runtime(
    *,
    bank_path: Path,
    template_path: Path,
    ability: str,
    runtime_root: Path,
) -> dict[str, Any]:
    bank = bank_path.read_text(encoding="utf-8")
    validation = validate_workflow_bank(bank)
    if not validation["valid"]:
        raise ValueError(f"workflow bank is invalid: {validation['errors']}")
    template = template_path.read_text(encoding="utf-8")
    if template.count("{{workflows}}") != 1:
        raise ValueError("runtime template must contain exactly one {{workflows}} marker")

    destination = runtime_root / ability
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bank_path, destination / "awm_workflows.txt")
    shutil.copy2(template_path, destination / "runtime_workflow_block.md")
    config = {
        "schema_version": "awm_gaia2_runtime_config_v1",
        "created_at": utc_now(),
        "ability": ability,
        "method": "agent_workflow_memory",
        "bank_sha256": stable_hash(bank),
        "workflow_count": validation["workflow_count"],
        "estimated_bank_tokens": validation["estimated_tokens"],
        "delivery": "full_ability_library_at_task_start",
        "retrieval": "none",
        "top_k": None,
        "function_cards": False,
        "pre_tool": False,
        "jit": False,
        "dynamic_reinjection": False,
    }
    write_json(destination / "awm_runtime_config.json", config)
    return config
