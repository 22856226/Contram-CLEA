#!/usr/bin/env python3
"""ACE_GAIA2_RENDERER_WRAPPER_V1: add one complete playbook at task start.

The wrapper delegates all ordinary GAIA2 prompt rendering to the renderer that
was present at install time. It adds no retrieval, pre-tool hook, JIT guidance,
or later reinjection.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from typing import Any


WRAPPER_MARKER = "ACE_GAIA2_RENDERER_WRAPPER_V1"
ALLOWED_ABILITIES = frozenset(
    {"execution", "search", "ambiguity", "adaptability", "time"}
)


def _hash(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _estimated_tokens(text: str) -> int:
    return (len(text) + 3) // 4


def _base_candidates() -> list[Path]:
    candidates: list[Path] = []
    override = os.environ.get("ACE_BASE_RENDERER_PATH")
    if override:
        candidates.append(Path(override))
    candidates.extend(
        [
            Path(__file__).with_name("render_agent_prompt_ace_base.py"),
            Path("/opt/render_agent_prompt_ace_base.py"),
        ]
    )
    return candidates


def load_base_renderer() -> ModuleType:
    for path in _base_candidates():
        if not path.is_file():
            continue
        spec = importlib.util.spec_from_file_location("ace_gaia2_base_renderer", path)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(spec.name, None)
            raise
        return module
    raise RuntimeError("ACE base renderer is missing; reinstall the adapter")


def _fallback_ability(scenario_path: str) -> str | None:
    try:
        value: Any = json.loads(Path(scenario_path).read_text(encoding="utf-8"))
    except Exception:
        value = None
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            for key in ("ability", "capability", "split"):
                candidate = str(current.get(key) or "").lower()
                if candidate in ALLOWED_ABILITIES:
                    return candidate
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
        elif isinstance(current, str):
            candidate = current.strip().lower().replace("-", "_").replace(" ", "_")
            if candidate in ALLOWED_ABILITIES:
                return candidate
    low = scenario_path.lower()
    return next(
        (ability for ability in ALLOWED_ABILITIES if f"/{ability}/" in low),
        None,
    )


def resolve_ability(base: ModuleType, scenario_path: str) -> str | None:
    resolver = getattr(base, "extract_ability_from_scenario", None)
    if callable(resolver):
        try:
            value = resolver(scenario_path)
            candidate = str(value or "").strip().lower()
            if candidate in ALLOWED_ABILITIES:
                return candidate
        except Exception:
            pass
    return _fallback_ability(scenario_path)


def resolve_playbook_files(base: ModuleType, scenario_path: str) -> tuple[str | None, Path | None, Path | None]:
    ability = resolve_ability(base, scenario_path)
    memory_root = Path(
        os.environ.get("ACE_PLAYBOOK_DIR")
        or os.environ.get("RTM_MEMORY_DIR")
        or "/opt/gaia2_memory"
    )
    candidates = [memory_root / ability] if ability else []
    candidates.append(memory_root)
    for root in candidates:
        playbook = root / "ace_playbook.txt"
        template = root / "runtime_playbook_block.md"
        if playbook.is_file() and template.is_file():
            return ability, playbook, template
    return ability, None, None


def render_playbook_block(playbook: str, template: str) -> str:
    marker = "{{playbook}}"
    if template.count(marker) != 1:
        raise ValueError("ACE runtime template must contain exactly one {{playbook}} marker")
    return template.replace(marker, playbook.rstrip()).rstrip() + "\n"


def inject_playbook(prompt: str, block: str) -> str:
    if "## ACE Evolving Playbook" in prompt:
        raise ValueError("ACE playbook block is already present in the rendered prompt")
    marker = "\n## Notifications\n"
    if marker in prompt:
        return prompt.replace(marker, "\n" + block.rstrip() + "\n" + marker, 1)
    return prompt.rstrip() + "\n\n" + block


def render(
    scenario_path: str,
    template_path: str,
    output_prompt: str | None = None,
    output_approvals: str | None = None,
    exec_tool: str = "exec",
) -> str:
    base = load_base_renderer()
    prompt = base.render(
        scenario_path,
        template_path,
        output_prompt=None,
        output_approvals=output_approvals,
        exec_tool=exec_tool,
    )
    ability, playbook_path, runtime_template_path = resolve_playbook_files(base, scenario_path)
    selection: dict[str, Any] = {
        "schema_version": "ace_gaia2_runtime_selection_v1",
        "ability": ability,
        "injected": False,
        "retrieval": "none",
        "pre_tool": False,
        "jit": False,
        "dynamic_reinjection": False,
    }
    if playbook_path and runtime_template_path:
        playbook = playbook_path.read_text(encoding="utf-8")
        runtime_template = runtime_template_path.read_text(encoding="utf-8")
        block = render_playbook_block(playbook, runtime_template)
        prompt = inject_playbook(prompt, block)
        selection.update(
            {
                "injected": True,
                "playbook_sha256": _hash(playbook),
                "playbook_estimated_tokens": _estimated_tokens(playbook),
                "rendered_block_estimated_tokens": _estimated_tokens(block),
            }
        )
    if output_prompt:
        destination = Path(output_prompt)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(prompt, encoding="utf-8")
        (destination.parent / "ACE_MEMORY_SELECTION.json").write_text(
            json.dumps(selection, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return prompt


def main() -> None:
    parser = argparse.ArgumentParser(description="Render GAIA2 prompt with one full ACE playbook")
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--template", default="/opt/AGENTS_TEMPLATE.md")
    parser.add_argument("--output-prompt")
    parser.add_argument("--output-approvals")
    parser.add_argument("--exec-tool", default="exec")
    args = parser.parse_args()
    prompt = render(args.scenario, args.template, args.output_prompt, args.output_approvals, args.exec_tool)
    if not args.output_prompt:
        print(prompt)


if __name__ == "__main__":
    main()
