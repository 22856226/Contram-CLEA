from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .io import estimated_tokens, read_json, stable_hash, utc_now, write_json, write_text
from .llm import client_from_config
from .trajectory import format_examples
from .workflows import (
    EMAIL,
    SCENARIO_ID,
    UUID,
    drop_single_step_workflows,
    strip_code_fence,
    validate_workflow_bank,
)


INPUT_PRICE_PER_MILLION = 5.0
CACHED_INPUT_PRICE_PER_MILLION = 0.5
OUTPUT_PRICE_PER_MILLION = 30.0


def _usage_number(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


def response_cost(response: dict[str, Any]) -> dict[str, Any]:
    usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
    prompt_tokens = _usage_number(usage.get("prompt_tokens") or usage.get("input_tokens"))
    completion_tokens = _usage_number(
        usage.get("completion_tokens") or usage.get("output_tokens")
    )
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, dict):
        details = usage.get("input_tokens_details")
    details = details if isinstance(details, dict) else {}
    cached_tokens = min(prompt_tokens, _usage_number(details.get("cached_tokens")))
    cost = (
        max(0.0, prompt_tokens - cached_tokens) * INPUT_PRICE_PER_MILLION
        + cached_tokens * CACHED_INPUT_PRICE_PER_MILLION
        + completion_tokens * OUTPUT_PRICE_PER_MILLION
    ) / 1_000_000
    return {
        "prompt_tokens": int(prompt_tokens),
        "cached_tokens": int(cached_tokens),
        "completion_tokens": int(completion_tokens),
        "estimated_cost_usd": round(cost, 6),
    }


@dataclass(frozen=True)
class BuildConfig:
    profile: str
    source_split: str
    source_models: list[str]
    builder: dict[str, Any]
    prompt_token_budget: int
    save_prompt: bool
    trajectory_policy: str
    runtime_delivery: str

    @classmethod
    def from_json(cls, path: Path) -> "BuildConfig":
        value = read_json(path)
        return cls(
            profile=str(value.get("profile") or "awm_offline_matched_success_v1"),
            source_split=str(value.get("source_split") or "reference"),
            source_models=[str(item) for item in value.get("source_models") or []],
            builder=(value.get("builder") if isinstance(value.get("builder"), dict) else {}),
            prompt_token_budget=int(value.get("prompt_token_budget") or 125000),
            save_prompt=value.get("save_prompt") is not False,
            trajectory_policy=str(
                value.get("trajectory_policy")
                or "all_successful_matched_source_trajectories"
            ),
            runtime_delivery=str(
                value.get("runtime_delivery")
                or "full_ability_library_at_task_start"
            ),
        )


def build_prompt(
    *,
    instruction: str,
    one_shot: str,
    ability: str,
    examples: list[dict[str, Any]],
) -> str:
    evidence = format_examples(examples)
    return "\n\n".join(
        [
            instruction.strip(),
            one_shot.strip(),
            f"Ability group: {ability}\n{evidence}",
        ]
    ).rstrip() + "\n"


def validate_induction_prompt(
    prompt: str, examples: list[dict[str, Any]]
) -> dict[str, Any]:
    errors: list[str] = []
    low = prompt.lower()
    for example in examples:
        scenario_id = str(example.get("scenario_id") or "")
        source_model = str(example.get("source_model") or "")
        if scenario_id and scenario_id.lower() in low:
            errors.append(f"scenario ID leaked into prompt: {scenario_id}")
        if source_model and source_model.lower() in low:
            errors.append(f"source-model identity leaked into prompt: {source_model}")
    if SCENARIO_ID.search(prompt):
        errors.append("scenario-like identifier found in prompt")
    if EMAIL.search(prompt):
        errors.append("raw email address found in prompt")
    if UUID.search(prompt):
        errors.append("raw UUID found in prompt")
    if "oracle" in low or "failure_reason" in low:
        errors.append("oracle or raw failure label found in prompt")
    if low.count("verifier") > 1:
        errors.append("verifier text appears outside the fixed leakage instruction")
    if prompt.count("<FINAL_RESPONSE>") != len(examples):
        errors.append("final-response masking count does not match trajectory count")
    if prompt.count("Query #") != len(examples):
        errors.append("rendered query count does not match trajectory count")
    return {
        "valid": not errors,
        "errors": errors,
        "trajectory_count": len(examples),
        "masked_final_response_count": prompt.count("<FINAL_RESPONSE>"),
    }


def run_build(
    *,
    repo_root: Path,
    baseline_root: Path,
    config: BuildConfig,
    ability: str,
    examples: list[dict[str, Any]],
    output_dir: Path,
    dry_run: bool,
    max_cost_usd: Optional[float] = None,
    reuse_builder_response: Optional[Path] = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    instruction_path = baseline_root / "prompts" / "gaia2_instruction.txt"
    one_shot_path = baseline_root / "prompts" / "gaia2_one_shot.txt"
    instruction = instruction_path.read_text(encoding="utf-8")
    one_shot = one_shot_path.read_text(encoding="utf-8")
    prompt = build_prompt(
        instruction=instruction,
        one_shot=one_shot,
        ability=ability,
        examples=examples,
    )
    prompt_validation = validate_induction_prompt(prompt, examples)
    if not prompt_validation["valid"]:
        raise ValueError(f"AWM induction prompt failed leakage audit: {prompt_validation['errors']}")
    prompt_tokens = estimated_tokens(prompt)
    if prompt_tokens > config.prompt_token_budget:
        raise ValueError(
            f"AWM induction prompt exceeds frozen budget: {prompt_tokens} > "
            f"{config.prompt_token_budget}. Do not silently batch; document a new condition."
        )
    max_completion_tokens = int(config.builder.get("max_completion_tokens") or 16384)
    conservative_cost = (
        prompt_tokens * INPUT_PRICE_PER_MILLION
        + max_completion_tokens * OUTPUT_PRICE_PER_MILLION
    ) / 1_000_000
    if max_cost_usd is not None and conservative_cost > max_cost_usd:
        raise ValueError(
            f"conservative preflight cost ${conservative_cost:.2f} exceeds "
            f"--max-cost-usd ${max_cost_usd:.2f}"
        )

    if config.save_prompt or dry_run:
        write_text(output_dir / "induction_prompt.txt", prompt)
    source_summary = {
        "schema_version": "awm_gaia2_build_source_v1",
        "ability": ability,
        "trajectory_count": len(examples),
        "scenario_count": len({str(row.get("scenario_id")) for row in examples}),
        "source_models": config.source_models,
        "successful_trajectories_by_model": {
            model: sum(row.get("source_model") == model for row in examples)
            for model in config.source_models
        },
        "input_sha256": stable_hash(
            "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in examples)
        ),
        "prompt_sha256": stable_hash(prompt),
        "prompt_estimated_tokens": prompt_tokens,
        "prompt_budget_tokens": config.prompt_token_budget,
        "prompt_validation": prompt_validation,
        "cross_model_contrast": False,
        "success_only": True,
        "failures_used": False,
        "verifier_feedback_used": False,
        "curator_used": False,
        "function_cards_used": False,
    }
    write_json(output_dir / "source_summary.json", source_summary)
    if dry_run:
        report = {
            "schema_version": "awm_gaia2_build_report_v1",
            "created_at": utc_now(),
            "status": "dry_run",
            "profile": config.profile,
            "ability": ability,
            "source": source_summary,
            "conservative_max_call_cost_usd": round(conservative_cost, 4),
        }
        write_json(output_dir / "build_report.json", report)
        return report

    if reuse_builder_response is not None:
        response = read_json(reuse_builder_response)
        if not isinstance(response.get("text"), str) or not response["text"].strip():
            raise ValueError("reused builder response has no non-empty text")
    else:
        client = client_from_config(config.builder, repo_root)
        response = client.generate(prompt)
    write_json(output_dir / "builder_response.json", response)
    candidate = strip_code_fence(str(response.get("text") or ""))
    write_text(output_dir / "workflow_bank.candidate.txt", candidate)
    canaries = [str(row.get("scenario_id") or "") for row in examples]
    validation = validate_workflow_bank(candidate, canaries=canaries)
    postprocessing: dict[str, Any] | None = None
    if not validation["valid"]:
        filtered, dropped = drop_single_step_workflows(candidate)
        singleton_errors = [
            error
            for error in validation["errors"]
            if "expected at least 2" in error
        ]
        if dropped and len(singleton_errors) == len(validation["errors"]):
            filtered_validation = validate_workflow_bank(filtered, canaries=canaries)
            if filtered_validation["valid"]:
                postprocessing = {
                    "operation": "drop_workflows_below_official_two_step_minimum",
                    "deterministic": True,
                    "additional_model_call": False,
                    "dropped_workflows": dropped,
                    "candidate_validation": validation,
                }
                candidate = filtered
                validation = filtered_validation
    write_json(output_dir / "validation_report.json", validation)
    if not validation["valid"]:
        report = {
            "schema_version": "awm_gaia2_build_report_v1",
            "created_at": utc_now(),
            "status": "invalid_candidate",
            "profile": config.profile,
            "ability": ability,
            "source": source_summary,
            "usage": response_cost(response),
            "validation": validation,
        }
        write_json(output_dir / "build_report.json", report)
        raise ValueError(
            "AWM builder output failed validation; candidate was retained but not promoted"
        )

    write_text(output_dir / "workflow_bank.txt", candidate)
    report = {
        "schema_version": "awm_gaia2_build_report_v1",
        "created_at": utc_now(),
        "status": "complete",
        "profile": config.profile,
        "ability": ability,
        "builder": {
            "model": config.builder.get("model"),
            "reasoning_effort": config.builder.get("reasoning_effort"),
            "api_mode": config.builder.get("api_mode"),
        },
        "source": source_summary,
        "usage": response_cost(response),
        "validation": validation,
        "runtime_delivery": config.runtime_delivery,
        "builder_response_reused": reuse_builder_response is not None,
    }
    if reuse_builder_response is not None:
        report["reused_builder_response_sha256"] = stable_hash(
            json.dumps(response, ensure_ascii=False, sort_keys=True)
        )
    if postprocessing is not None:
        report["postprocessing"] = postprocessing
    write_json(output_dir / "build_report.json", report)
    return report
