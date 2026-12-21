from __future__ import annotations

import json
import random
from typing import Any, Iterable


ALLOWED_FEEDBACK_MODES = {"no_gt", "matched_feedback"}


def _steps(record: dict[str, Any]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for turn in record.get("turns") or []:
        if not isinstance(turn, dict):
            continue
        steps.extend(step for step in turn.get("steps") or [] if isinstance(step, dict))
    return sorted(steps, key=lambda item: int(item.get("global_step_id") or 0))


def _compact_result(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        return {}
    collections: list[dict[str, Any]] = []
    for item in result.get("collections") or []:
        if not isinstance(item, dict):
            continue
        collections.append(
            {
                "path": item.get("path_template") or item.get("path") or "$",
                "returned_count": item.get("returned_count"),
                "fields": item.get("fields") or [],
                "observed_records_deidentified": item.get("records_compact_deidentified") or [],
            }
        )
    scalars: list[dict[str, Any]] = []
    for item in result.get("scalars") or []:
        if not isinstance(item, dict):
            continue
        scalars.append(
            {
                "path": item.get("path_template") or item.get("path") or "$",
                "kind": item.get("kind") or "unknown",
                "value": item.get("value"),
            }
        )
    return {
        "status": result.get("status"),
        "kind": result.get("kind"),
        "summary": result.get("summary"),
        "top_level_keys": result.get("top_level_keys") or [],
        "collections": collections,
        "scalars": scalars,
        "text_excerpt_deidentified": result.get("text_excerpt_deidentified"),
    }


def _compact_step(step: dict[str, Any]) -> dict[str, Any]:
    args = step.get("args") if isinstance(step.get("args"), dict) else {}
    observed_args = args.get("for_llm")
    if observed_args is None:
        observed_args = args.get("deidentified")
    if observed_args is None:
        observed_args = args.get("canonical")
    return {
        "step": step.get("global_step_id") or step.get("step_id"),
        "turn": step.get("turn_id"),
        "sim_time": step.get("sim_time"),
        "event_kind": step.get("event_kind"),
        "tool": step.get("tool"),
        "is_write": bool(step.get("is_write")),
        "args_observed": observed_args if isinstance(observed_args, (dict, list)) else {},
        "observation": step.get("observation_summary"),
        "result": _compact_result(step.get("result")),
    }


def _environment_inputs(record: dict[str, Any]) -> list[dict[str, Any]]:
    inputs: list[dict[str, Any]] = []
    for turn in record.get("turns") or []:
        if not isinstance(turn, dict):
            continue
        event = turn.get("user_event")
        if not isinstance(event, dict):
            continue
        if str(event.get("turn_input_kind") or "") == "user_request":
            continue
        content = event.get("content_for_llm") or event.get("content_deidentified")
        if content:
            inputs.append(
                {
                    "turn": turn.get("turn_id"),
                    "kind": event.get("turn_input_kind") or event.get("event_kind"),
                    "sim_time": event.get("sim_time"),
                    "content": content,
                }
            )
    return inputs


def _task_text(record: dict[str, Any]) -> str:
    task = record.get("task") if isinstance(record.get("task"), dict) else {}
    return str(task.get("task_for_learning_text") or record.get("task_text") or "").strip()


def project_trajectory(record: dict[str, Any], feedback_mode: str) -> dict[str, Any]:
    if feedback_mode not in ALLOWED_FEEDBACK_MODES:
        raise ValueError(f"feedback_mode must be one of {sorted(ALLOWED_FEEDBACK_MODES)}")
    evaluation = record.get("evaluation") if isinstance(record.get("evaluation"), dict) else {}
    derived = evaluation.get("derived") if isinstance(evaluation.get("derived"), dict) else {}
    projection: dict[str, Any] = {
        "task": _task_text(record),
        "ability": record.get("ability"),
        "available_apps": record.get("apps") or [],
        "ordered_execution": [_compact_step(step) for step in _steps(record)],
        "environment_inputs_after_start": _environment_inputs(record),
        "final_response": evaluation.get("agent_response_deidentified"),
    }
    if record.get("time_context"):
        projection["observed_time_context"] = record.get("time_context")
    if feedback_mode == "matched_feedback":
        projection["compact_evaluation"] = {
            "success": evaluation.get("success"),
            "outcome": derived.get("outcome"),
            "failure_mode": derived.get("failure_mode"),
            "failure_signals": {
                key: value
                for key, value in (evaluation.get("parsed_failure_signals") or {}).items()
                if value is True
            },
            "agent_event_count": evaluation.get("num_agent_events"),
        }
    return projection


def projection_json(record: dict[str, Any], feedback_mode: str) -> str:
    return json.dumps(project_trajectory(record, feedback_mode), ensure_ascii=False, indent=2, sort_keys=True)


def _source_split(record: dict[str, Any]) -> str | None:
    provenance = record.get("ace_provenance") if isinstance(record.get("ace_provenance"), dict) else {}
    if provenance.get("split"):
        return str(provenance["split"])
    condition = str(record.get("condition") or "").lower()
    if "heldout" in condition:
        return "heldout"
    if "reference" in condition or "train" in condition:
        return "reference"
    return None


def select_and_order_records(
    records: Iterable[dict[str, Any]],
    *,
    ability: str,
    source_models: Iterable[str],
    source_split: str,
    seed: int,
    max_trajectories: int | None = None,
) -> list[dict[str, Any]]:
    models = {str(model) for model in source_models}
    selected: list[dict[str, Any]] = []
    for record in records:
        if str(record.get("ability") or "").lower() != ability.lower():
            continue
        if models and str(record.get("model") or "") not in models:
            continue
        observed_split = _source_split(record)
        if observed_split != source_split:
            continue
        selected.append(record)
    selected.sort(key=lambda row: (str(row.get("trajectory_id")), str(row.get("model"))))
    ids = [str(row.get("trajectory_id") or "") for row in selected]
    if not selected:
        raise ValueError(f"no {source_split} trajectories selected for ability={ability}")
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("selected trajectories contain missing or duplicate trajectory_id values")
    random.Random(seed).shuffle(selected)
    if max_trajectories is not None:
        selected = selected[:max_trajectories]
    return selected
