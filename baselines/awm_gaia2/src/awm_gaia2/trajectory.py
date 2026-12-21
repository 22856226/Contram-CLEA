from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .io import stable_hash


FINAL_TOOL = "AgentUserInterface.send_message_to_user"


def _load_normalizer(repo_root: Path):
    scripts = repo_root / "code" / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from function_memory_utils import build_audit_record  # type: ignore

    return build_audit_record


def _result_success(scenario_dir: Path) -> bool:
    result_path = scenario_dir / "result.json"
    if not result_path.is_file():
        raise FileNotFoundError(result_path)
    value = json.loads(result_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{result_path}: expected a JSON object")
    return value.get("success") is True


def _ordered_steps(record: dict[str, Any]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for turn in record.get("turns") or []:
        if not isinstance(turn, dict):
            continue
        for step in turn.get("steps") or []:
            if isinstance(step, dict):
                output.append(step)
    return sorted(output, key=lambda row: int(row.get("global_step_id") or 0))


def project_record(
    record: dict[str, Any],
    *,
    scenario_id: str,
    source_model: str,
    split: str,
) -> dict[str, Any]:
    task = record.get("task") if isinstance(record.get("task"), dict) else {}
    task_text = str(
        task.get("task_for_learning_deidentified")
        or task.get("task_for_learning_text")
        or ""
    ).strip()
    if not task_text:
        raise ValueError(f"{scenario_id}: normalized task text is empty")

    steps: list[dict[str, Any]] = []
    for index, step in enumerate(_ordered_steps(record), 1):
        tool = str(step.get("tool") or "").strip()
        if not tool:
            continue
        args_container = step.get("args") if isinstance(step.get("args"), dict) else {}
        args = args_container.get("deidentified")
        if not isinstance(args, dict):
            args = args_container.get("canonical")
        if not isinstance(args, dict):
            args = {}
        if tool == FINAL_TOOL:
            args = {"content": "<FINAL_RESPONSE>"}
        steps.append(
            {
                "step": index,
                "tool": tool,
                "args": args,
                "environment_after_action": str(
                    step.get("observation_summary") or "Observed tool result"
                ),
            }
        )
    if len(steps) < 2:
        raise ValueError(f"{scenario_id}: successful trajectory has fewer than two actions")

    action_signature = [step["tool"] for step in steps]
    return {
        "schema_version": "awm_gaia2_success_example_v1",
        "trajectory_id": stable_hash(f"{split}:{scenario_id}:{source_model}")[:20],
        "scenario_id": scenario_id,
        "source_model": source_model,
        "split": split,
        "ability": record.get("ability"),
        "task": task_text,
        "steps": steps,
        "action_signature_sha256": stable_hash("|".join(action_signature)),
    }


def prepare_success_examples(
    *,
    repo_root: Path,
    raw_root: Path,
    ability: str,
    split: str,
    source_models: Iterable[str],
    expected_per_model: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    build_audit_record = _load_normalizer(repo_root)
    model_order = list(source_models)
    candidates: list[tuple[str, str, Path]] = []
    raw_counts: Counter[str] = Counter()
    success_counts: Counter[str] = Counter()

    for model in model_order:
        model_root = raw_root / split / ability / model
        if not model_root.is_dir():
            raise FileNotFoundError(model_root)
        dirs = sorted(path for path in model_root.glob("scenario_*") if path.is_dir())
        raw_counts[model] = len(dirs)
        if expected_per_model and len(dirs) != expected_per_model:
            raise ValueError(
                f"balanced source check failed for {ability}/{model}: "
                f"expected {expected_per_model}, found {len(dirs)}"
            )
        for scenario_dir in dirs:
            if _result_success(scenario_dir):
                success_counts[model] += 1
                candidates.append((scenario_dir.name, model, scenario_dir))

    candidates.sort(key=lambda item: (item[0], model_order.index(item[1])))
    random.Random(seed).shuffle(candidates)
    examples: list[dict[str, Any]] = []
    for scenario_id, model, scenario_dir in candidates:
        condition = f"awm_success_only:{split}:{ability}:{model}"
        record = build_audit_record(
            scenario_dir,
            condition=condition,
            ability=ability,
        )
        if (record.get("evaluation") or {}).get("success") is not True:
            raise ValueError(f"normalizer success mismatch for {scenario_dir}")
        examples.append(
            project_record(
                record,
                scenario_id=scenario_id,
                source_model=model,
                split=split,
            )
        )

    if not examples:
        raise ValueError(f"no successful trajectories found for ability={ability}")
    signatures = Counter(row["action_signature_sha256"] for row in examples)
    report = {
        "schema_version": "awm_gaia2_prepare_report_v1",
        "ability": ability,
        "split": split,
        "source_models": model_order,
        "seed": seed,
        "raw_trajectories_by_model": dict(raw_counts),
        "successful_trajectories_by_model": dict(success_counts),
        "successful_trajectory_count": len(examples),
        "scenario_count_with_success": len({row["scenario_id"] for row in examples}),
        "unique_action_signatures": len(signatures),
        "exact_duplicate_action_paths": sum(count - 1 for count in signatures.values()),
        "selection": "success_only",
        "cross_model_contrast": False,
        "verifier_text_in_prompt": False,
        "source_model_identity_in_prompt": False,
        "exact_final_answer_in_prompt": False,
    }
    return examples, report


def prompt_projection(example: dict[str, Any], index: int) -> str:
    lines = [f"Query #{index}: {example['task']}", "Actions and Environments:"]
    for step in example.get("steps") or []:
        args = json.dumps(step.get("args") or {}, ensure_ascii=False, sort_keys=True)
        lines.extend(
            [
                "<action>",
                f"{step['tool']}({args})",
                "</action>",
                "<environment>",
                str(step.get("environment_after_action") or "Observed tool result"),
                "</environment>",
            ]
        )
    return "\n".join(lines)


def format_examples(examples: Iterable[dict[str, Any]]) -> str:
    blocks = [prompt_projection(example, index) for index, example in enumerate(examples, 1)]
    return "\n\n".join(["## Concrete Examples"] + blocks + ["## Summary Workflows"])
