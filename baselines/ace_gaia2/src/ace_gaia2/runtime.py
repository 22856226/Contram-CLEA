from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .io import estimated_tokens, stable_hash, write_json, write_text
from .validation import validate_playbook


def render_runtime_block(playbook: str, template: str) -> str:
    marker = "{{playbook}}"
    if template.count(marker) != 1:
        raise ValueError("runtime template must contain exactly one {{playbook}} marker")
    return template.replace(marker, playbook.rstrip())


def prepare_runtime_memory(
    *,
    ability: str,
    playbook_path: Path,
    runtime_root: Path,
    runtime_template_path: Path,
    token_budget: int = 80000,
    allow_invalid: bool = False,
) -> dict[str, Any]:
    playbook = playbook_path.read_text(encoding="utf-8")
    report = validate_playbook(playbook, token_budget=token_budget)
    if not report["valid"] and not allow_invalid:
        raise ValueError("playbook validation failed; inspect validation_report.json")
    ability_root = runtime_root / ability
    ability_root.mkdir(parents=True, exist_ok=True)
    destination = ability_root / "ace_playbook.txt"
    shutil.copy2(playbook_path, destination)
    shutil.copy2(runtime_template_path, ability_root / "runtime_playbook_block.md")
    config = {
        "schema_version": "ace_gaia2_runtime_v1",
        "ability": ability,
        "injection": "complete_playbook_at_task_start",
        "retrieval": "none",
        "pre_tool": False,
        "jit": False,
        "dynamic_reinjection": False,
        "playbook_sha256": stable_hash(playbook),
        "playbook_estimated_tokens": estimated_tokens(playbook),
        "validation": report,
    }
    write_json(ability_root / "ace_runtime_config.json", config)
    rendered = render_runtime_block(
        playbook,
        runtime_template_path.read_text(encoding="utf-8"),
    )
    write_text(ability_root / "runtime_block_preview.md", rendered)
    return config
