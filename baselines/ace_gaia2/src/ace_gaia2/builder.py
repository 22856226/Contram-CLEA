from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .io import (
    append_jsonl,
    estimated_tokens,
    read_json,
    read_jsonl,
    render_template,
    stable_hash,
    utc_now,
    write_json,
    write_jsonl,
    write_text,
)
from .llm import LLMClient, MemoryBuilderCallError, client_from_config, extract_json_object
from .playbook import (
    apply_curator_operations,
    next_global_id,
    validate_curator_output,
    validate_reflection,
)
from .trajectory import project_trajectory, select_and_order_records
from .validation import validate_playbook


FROZEN_PROFILE = "appworld_release_add_only_matched_evidence"
NO_GT_PROFILE = "appworld_release_add_only_no_gt"
PROFILE_FEEDBACK_MODES = {
    FROZEN_PROFILE: "matched_feedback",
    NO_GT_PROFILE: "no_gt",
}
RESUME_SAFE_BUILDER_OVERRIDES = {
    "max_completion_tokens",
    "max_retries",
    "timeout_seconds",
}
RESUME_SAFE_CONFIG_OVERRIDES = {"max_build_cost_usd"}


INPUT_PRICE_PER_MILLION = 5.0
CACHED_INPUT_PRICE_PER_MILLION = 0.5
OUTPUT_PRICE_PER_MILLION = 30.0
LONG_CONTEXT_THRESHOLD = 272_000
LONG_INPUT_MULTIPLIER = 2.0
LONG_OUTPUT_MULTIPLIER = 1.5


class CostBudgetExceeded(RuntimeError):
    """Raised before a model call that could cross the configured build budget."""


@dataclass(frozen=True)
class BuildConfig:
    profile: str
    feedback_mode: str
    seed: int
    num_epochs: int
    source_split: str
    source_models: tuple[str, ...]
    builder: dict[str, Any]
    playbook_token_budget: int
    prompt_token_budget: int
    save_prompts: bool
    max_build_cost_usd: float | None = None

    @classmethod
    def from_json(cls, path: Path) -> "BuildConfig":
        value = read_json(path)
        if not isinstance(value, dict):
            raise ValueError("build config must be a JSON object")
        config = cls(
            profile=str(value.get("profile") or FROZEN_PROFILE),
            feedback_mode=str(value.get("feedback_mode") or "matched_feedback"),
            seed=int(value.get("seed") or 100),
            num_epochs=int(value.get("num_epochs", 1)),
            source_split=str(value.get("source_split") or "reference"),
            source_models=tuple(str(item) for item in value.get("source_models") or ()),
            builder=dict(value.get("builder") or {}),
            playbook_token_budget=int(value.get("playbook_token_budget") or 80000),
            prompt_token_budget=int(value.get("prompt_token_budget") or 200000),
            save_prompts=bool(value.get("save_prompts", True)),
            max_build_cost_usd=(
                float(value["max_build_cost_usd"])
                if value.get("max_build_cost_usd") is not None
                else None
            ),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.profile not in PROFILE_FEEDBACK_MODES:
            raise ValueError(f"unknown frozen profile: {self.profile}")
        if self.feedback_mode not in {"matched_feedback", "no_gt"}:
            raise ValueError("feedback_mode must be matched_feedback or no_gt")
        expected_feedback = PROFILE_FEEDBACK_MODES[self.profile]
        if self.feedback_mode != expected_feedback:
            raise ValueError(
                f"profile={self.profile} requires feedback_mode={expected_feedback}, "
                f"not {self.feedback_mode}"
            )
        if self.source_split != "reference":
            raise ValueError("offline ACE construction is restricted to source_split=reference")
        if self.num_epochs != 1:
            raise ValueError(
                "the frozen released-AppWorld ACE profiles require num_epochs=1"
            )
        if not self.source_models:
            raise ValueError("source_models cannot be empty")
        if self.playbook_token_budget < 1000:
            raise ValueError("playbook_token_budget is implausibly small")
        if self.prompt_token_budget < self.playbook_token_budget:
            raise ValueError("prompt_token_budget must be at least the playbook_token_budget")
        if self.max_build_cost_usd is not None and self.max_build_cost_usd <= 0:
            raise ValueError("max_build_cost_usd must be positive when provided")

    def with_cost_limit(self, max_cost_usd: float | None) -> "BuildConfig":
        if max_cost_usd is None:
            return self
        config = replace(self, max_build_cost_usd=float(max_cost_usd))
        config.validate()
        return config

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "feedback_mode": self.feedback_mode,
            "seed": self.seed,
            "num_epochs": self.num_epochs,
            "source_split": self.source_split,
            "source_models": list(self.source_models),
            "builder": self.builder,
            "playbook_token_budget": self.playbook_token_budget,
            "prompt_token_budget": self.prompt_token_budget,
            "save_prompts": self.save_prompts,
            "max_build_cost_usd": self.max_build_cost_usd,
        }


def _numeric_usage(usage: Any, prefix: str = "") -> dict[str, float]:
    output: dict[str, float] = {}
    if not isinstance(usage, dict):
        return output
    for key, value in usage.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            output[full_key] = float(value)
        elif isinstance(value, dict):
            output.update(_numeric_usage(value, prefix=full_key))
    return output


def _usage_value(usage: dict[str, Any], *keys: str) -> float:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return 0.0


def _response_cost(response: dict[str, Any]) -> dict[str, Any]:
    raw_usage = response.get("usage")
    usage = raw_usage if isinstance(raw_usage, dict) else {}
    prompt_tokens = _usage_value(usage, "prompt_tokens", "input_tokens")
    completion_tokens = _usage_value(usage, "completion_tokens", "output_tokens")
    if prompt_tokens <= 0:
        raise ValueError("model response omitted prompt/input token usage; cannot enforce cost budget")
    prompt_details = usage.get("prompt_tokens_details")
    if not isinstance(prompt_details, dict):
        prompt_details = usage.get("input_tokens_details")
    prompt_details = prompt_details if isinstance(prompt_details, dict) else {}
    cached_tokens = min(
        prompt_tokens,
        _usage_value(prompt_details, "cached_tokens"),
    )
    long_context = prompt_tokens > LONG_CONTEXT_THRESHOLD
    input_multiplier = LONG_INPUT_MULTIPLIER if long_context else 1.0
    output_multiplier = LONG_OUTPUT_MULTIPLIER if long_context else 1.0
    uncached_tokens = max(0.0, prompt_tokens - cached_tokens)
    cost = (
        uncached_tokens * INPUT_PRICE_PER_MILLION * input_multiplier
        + cached_tokens * CACHED_INPUT_PRICE_PER_MILLION * input_multiplier
        + completion_tokens * OUTPUT_PRICE_PER_MILLION * output_multiplier
    ) / 1_000_000
    return {
        "prompt_tokens": int(prompt_tokens),
        "cached_tokens": int(cached_tokens),
        "completion_tokens": int(completion_tokens),
        "long_context": long_context,
        "estimated_cost_usd": cost,
    }


def _add_usage(summary: dict[str, Any], role: str, response: dict[str, Any]) -> None:
    summary["calls"] = int(summary.get("calls") or 0) + 1
    by_role = summary.setdefault("calls_by_role", {})
    by_role[role] = int(by_role.get(role) or 0) + 1
    totals = summary.setdefault("numeric_usage_totals", {})
    for key, value in _numeric_usage(response.get("usage")).items():
        totals[key] = float(totals.get(key) or 0) + value
    billed = _response_cost(response)
    billing = summary.setdefault(
        "billing_estimate",
        {
            "estimated_cost_usd": 0.0,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "long_context_calls": 0,
        },
    )
    billing["estimated_cost_usd"] = float(billing.get("estimated_cost_usd") or 0) + float(
        billed["estimated_cost_usd"]
    )
    for key in ("prompt_tokens", "cached_tokens", "completion_tokens"):
        billing[key] = int(billing.get(key) or 0) + int(billed[key])
    billing["long_context_calls"] = int(billing.get("long_context_calls") or 0) + int(
        bool(billed["long_context"])
    )


def _new_usage(max_build_cost_usd: float | None) -> dict[str, Any]:
    return {
        "schema_version": "ace_gaia2_usage_v1",
        "calls": 0,
        "calls_by_role": {},
        "numeric_usage_totals": {},
        "billing_estimate": {
            "estimated_cost_usd": 0.0,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "long_context_calls": 0,
            "manual_reserve_usd": 0.0,
        },
        "max_build_cost_usd": max_build_cost_usd,
    }


def _reconstruct_usage(output_dir: Path, max_build_cost_usd: float | None) -> dict[str, Any]:
    usage = _new_usage(max_build_cost_usd)
    for path in sorted((output_dir / "calls").glob("*/*_response*.json")):
        role = path.name.split("_response", 1)[0]
        if role not in {"reflector", "curator"}:
            continue
        value = read_json(path)
        raw = value.get("raw") if isinstance(value, dict) else None
        if isinstance(raw, dict):
            _add_usage(usage, role, raw)
    adjustment_path = output_dir / "cost_adjustments.jsonl"
    if adjustment_path.exists():
        reserve = sum(
            float(row.get("reserved_cost_usd") or 0.0)
            for row in read_jsonl(adjustment_path)
        )
        billing = usage["billing_estimate"]
        billing["manual_reserve_usd"] = reserve
        billing["estimated_cost_usd"] = float(billing["estimated_cost_usd"]) + reserve
    return usage


def _record_prior_response_attempts(
    *,
    call_root: Path,
    role: str,
    response: dict[str, Any],
    usage: dict[str, Any],
) -> None:
    attempts = response.get("prior_response_attempts")
    if not isinstance(attempts, list):
        return
    for index, attempt in enumerate(attempts, start=1):
        if not isinstance(attempt, dict):
            continue
        write_json(
            call_root / f"{role}_response_retry_attempt{index}.json",
            {"parsed": None, "raw": attempt},
        )
        _add_usage(usage, role, attempt)


def _record_failed_response_attempts(
    *,
    call_root: Path,
    role: str,
    attempts: list[dict[str, Any]],
    usage: dict[str, Any],
) -> None:
    for index, attempt in enumerate(attempts, start=1):
        write_json(
            call_root / f"{role}_response_failed_attempt{index}.json",
            {"parsed": None, "raw": attempt},
        )
        _add_usage(usage, role, attempt)


def _resume_semantic_view(manifest: dict[str, Any]) -> dict[str, Any]:
    value = json.loads(json.dumps(manifest))
    value["created_at"] = None
    config = value.get("config")
    if isinstance(config, dict):
        for key in RESUME_SAFE_CONFIG_OVERRIDES:
            config.pop(key, None)
        builder = config.get("builder")
        if isinstance(builder, dict):
            for key in RESUME_SAFE_BUILDER_OVERRIDES:
                builder.pop(key, None)
    return value


class ACEBuilder:
    def __init__(
        self,
        *,
        repo_root: Path,
        baseline_root: Path,
        config: BuildConfig,
        llm: LLMClient | None = None,
    ) -> None:
        self.repo_root = repo_root
        self.baseline_root = baseline_root
        self.config = config
        self.llm = llm or client_from_config(config.builder, repo_root)
        prompt_root = baseline_root / "prompts"
        reflector_name = (
            "reflector_matched_feedback.md"
            if config.feedback_mode == "matched_feedback"
            else "reflector_no_gt.md"
        )
        self.reflector_template = (prompt_root / reflector_name).read_text(encoding="utf-8")
        self.curator_template = (prompt_root / "curator.md").read_text(encoding="utf-8")
        self.initial_playbook = (prompt_root / "initial_playbook.txt").read_text(encoding="utf-8")

    def _guard_prompt(self, prompt: str, role: str) -> int:
        estimate = estimated_tokens(prompt)
        if estimate > self.config.prompt_token_budget:
            raise ValueError(
                f"{role} prompt estimate {estimate} exceeds frozen budget "
                f"{self.config.prompt_token_budget}; do not truncate silently"
            )
        return estimate

    def _guard_cost(
        self,
        *,
        prompt_estimate: int,
        role: str,
        usage: dict[str, Any],
    ) -> None:
        limit = self.config.max_build_cost_usd
        if limit is None:
            return
        billing = usage.get("billing_estimate")
        billing = billing if isinstance(billing, dict) else {}
        spent = float(billing.get("estimated_cost_usd") or 0.0)

        # Deliberately pessimistic: assume no cache hit and double the local
        # character-based token estimate before authorizing the next call.
        prompt_ceiling = max(prompt_estimate * 2, prompt_estimate + 2048)
        completion_ceiling = int(self.config.builder.get("max_completion_tokens") or 4096)
        long_context = prompt_ceiling > LONG_CONTEXT_THRESHOLD
        input_multiplier = LONG_INPUT_MULTIPLIER if long_context else 1.0
        output_multiplier = LONG_OUTPUT_MULTIPLIER if long_context else 1.0
        call_ceiling = (
            prompt_ceiling * INPUT_PRICE_PER_MILLION * input_multiplier
            + completion_ceiling * OUTPUT_PRICE_PER_MILLION * output_multiplier
        ) / 1_000_000
        if spent + call_ceiling > limit:
            raise CostBudgetExceeded(
                f"{role} call blocked before billing: spent=${spent:.4f}, "
                f"conservative next-call ceiling=${call_ceiling:.4f}, "
                f"build limit=${limit:.2f}"
            )

    def _manifest(
        self,
        *,
        input_path: Path,
        ability: str,
        selected: list[dict[str, Any]],
        max_trajectories: int | None,
    ) -> dict[str, Any]:
        scenario_ids = {str(record.get("scenario_id") or "") for record in selected}
        return {
            "schema_version": "ace_gaia2_build_manifest_v1",
            "created_at": utc_now(),
            "profile": self.config.profile,
            "ability": ability,
            "feedback_mode": self.config.feedback_mode,
            "input_path": str(input_path),
            "input_sha256": stable_hash(input_path.read_text(encoding="utf-8")),
            "selected_trajectory_count": len(selected),
            "selected_scenario_count": len(scenario_ids),
            "source_models": list(self.config.source_models),
            "source_split": self.config.source_split,
            "seed": self.config.seed,
            "num_epochs": self.config.num_epochs,
            "max_trajectories": max_trajectories,
            "cross_trajectory_packet": False,
            "runtime_retrieval": "none",
            "runtime_injection": "complete_playbook_at_task_start",
            "config": self.config.as_dict(),
        }

    @staticmethod
    def _order_rows(selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "sequence": index,
                "trajectory_id": record.get("trajectory_id"),
                "scenario_id": record.get("scenario_id"),
                "ability": record.get("ability"),
                "source_model": record.get("model"),
            }
            for index, record in enumerate(selected, start=1)
        ]

    def _validate_evidence_grid(self, selected: list[dict[str, Any]]) -> dict[str, Any]:
        expected_models = set(self.config.source_models)
        counts = Counter(str(record.get("model") or "") for record in selected)
        missing_models = sorted(model for model in expected_models if counts.get(model, 0) == 0)
        if missing_models:
            raise ValueError(f"input evidence is missing configured source models: {missing_models}")
        by_scenario: dict[str, set[str]] = defaultdict(set)
        for record in selected:
            by_scenario[str(record.get("scenario_id") or "")].add(str(record.get("model") or ""))
        incomplete = {
            scenario_id: sorted(models)
            for scenario_id, models in by_scenario.items()
            if not scenario_id or models != expected_models
        }
        if incomplete:
            preview = dict(list(sorted(incomplete.items()))[:5])
            raise ValueError(
                "matched-evidence grid is incomplete; every scenario must contain exactly the configured "
                f"source models. First mismatches: {preview}"
            )
        return {
            "counts_by_model": dict(sorted(counts.items())),
            "scenario_count": len(by_scenario),
            "models_per_scenario": len(expected_models),
            "complete": True,
        }

    def run(
        self,
        *,
        input_path: Path,
        ability: str,
        output_dir: Path,
        resume: bool = False,
        dry_run: bool = False,
        max_trajectories: int | None = None,
    ) -> dict[str, Any]:
        records = read_jsonl(input_path)
        all_selected = select_and_order_records(
            records,
            ability=ability,
            source_models=self.config.source_models,
            source_split=self.config.source_split,
            seed=self.config.seed,
            max_trajectories=None,
        )
        evidence_grid = self._validate_evidence_grid(all_selected)
        selected = all_selected[:max_trajectories] if max_trajectories is not None else all_selected
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest = self._manifest(
            input_path=input_path,
            ability=ability,
            selected=selected,
            max_trajectories=max_trajectories,
        )
        manifest["input_evidence_grid"] = evidence_grid
        manifest["full_input_trajectory_count"] = len(all_selected)
        order_rows = self._order_rows(selected)
        manifest_hash = stable_hash({**manifest, "created_at": None})
        order_hash = stable_hash(order_rows)
        state_path = output_dir / "state.json"
        playbook_path = output_dir / "ace_playbook.txt"

        if dry_run:
            write_json(output_dir / "build_manifest.json", manifest)
            write_jsonl(output_dir / "processing_order.jsonl", order_rows)
            projection = project_trajectory(selected[0], self.config.feedback_mode)
            projection_text = json.dumps(projection, ensure_ascii=False, indent=2, sort_keys=True)
            prompt = render_template(
                self.reflector_template,
                {
                    "current_playbook": self.initial_playbook,
                    "trajectory": projection_text,
                },
            )
            prompt_tokens = self._guard_prompt(prompt, "Reflector")
            dry_root = output_dir / "dry_run"
            write_json(dry_root / "first_trajectory_projection.json", projection)
            write_text(dry_root / "first_reflector_prompt.txt", prompt)
            report = {
                "status": "dry_run_complete",
                "selected_trajectory_count": len(selected),
                "first_prompt_estimated_tokens": prompt_tokens,
                "prompt_token_budget": self.config.prompt_token_budget,
                "model_calls": 0,
            }
            write_json(dry_root / "report.json", report)
            return report

        if resume:
            if not state_path.exists() or not playbook_path.exists():
                raise ValueError("--resume requires state.json and ace_playbook.txt")
            state = read_json(state_path)
            if state.get("order_hash") != order_hash:
                raise ValueError("resume input order does not match the existing build")
            if state.get("manifest_hash") != manifest_hash:
                existing_manifest = read_json(output_dir / "build_manifest.json")
                if stable_hash(_resume_semantic_view(existing_manifest)) != stable_hash(
                    _resume_semantic_view(manifest)
                ):
                    raise ValueError("resume inputs/config do not match the existing build")
                append_jsonl(
                    output_dir / "resume_events.jsonl",
                    {
                        "created_at": utc_now(),
                        "event": "operational_resume_override",
                        "allowed_builder_keys": sorted(RESUME_SAFE_BUILDER_OVERRIDES),
                        "allowed_config_keys": sorted(RESUME_SAFE_CONFIG_OVERRIDES),
                        "previous_builder": existing_manifest.get("config", {}).get("builder", {}),
                        "resumed_builder": manifest.get("config", {}).get("builder", {}),
                        "previous_config": {
                            key: existing_manifest.get("config", {}).get(key)
                            for key in RESUME_SAFE_CONFIG_OVERRIDES
                        },
                        "resumed_config": {
                            key: manifest.get("config", {}).get(key)
                            for key in RESUME_SAFE_CONFIG_OVERRIDES
                        },
                    },
                )
                manifest_hash = str(state.get("manifest_hash") or "")
            playbook = playbook_path.read_text(encoding="utf-8")
            processed_ids = set(str(value) for value in state.get("processed_trajectory_ids") or [])
            next_id = int(state.get("next_global_id") or next_global_id(playbook))
            usage = _reconstruct_usage(output_dir, self.config.max_build_cost_usd)
            write_json(output_dir / "usage.json", usage)
        else:
            if state_path.exists():
                raise ValueError("output directory already contains a build; use --resume or a new directory")
            write_json(output_dir / "build_manifest.json", manifest)
            write_jsonl(output_dir / "processing_order.jsonl", order_rows)
            playbook = self.initial_playbook
            processed_ids: set[str] = set()
            next_id = next_global_id(playbook)
            usage = _new_usage(self.config.max_build_cost_usd)
            write_text(playbook_path, playbook)

        state = {
            "schema_version": "ace_gaia2_build_state_v1",
            "status": "running",
            "ability": ability,
            "manifest_hash": manifest_hash,
            "order_hash": order_hash,
            "processed_trajectory_ids": sorted(processed_ids),
            "processed_count": len(processed_ids),
            "selected_count": len(selected),
            "next_global_id": next_id,
            "playbook_sha256": stable_hash(playbook),
            "updated_at": utc_now(),
        }
        write_json(state_path, state)

        for sequence, record in enumerate(selected, start=1):
            trajectory_id = str(record.get("trajectory_id") or "")
            if trajectory_id in processed_ids:
                continue
            call_root = output_dir / "calls" / f"{sequence:04d}_{stable_hash(trajectory_id)[:8]}"
            call_root.mkdir(parents=True, exist_ok=True)
            projection = project_trajectory(record, self.config.feedback_mode)
            projection_text = json.dumps(projection, ensure_ascii=False, indent=2, sort_keys=True)
            reflector_prompt = render_template(
                self.reflector_template,
                {"current_playbook": playbook, "trajectory": projection_text},
            )
            reflector_prompt_tokens = self._guard_prompt(reflector_prompt, "Reflector")
            reflector_response_path = call_root / "reflector_response.json"
            reuse_reflector = resume and reflector_response_path.is_file()
            if reuse_reflector:
                if self.config.save_prompts:
                    prior_prompt_path = call_root / "reflector_prompt.txt"
                    if not prior_prompt_path.is_file() or stable_hash(
                        prior_prompt_path.read_text(encoding="utf-8")
                    ) != stable_hash(reflector_prompt):
                        raise ValueError(
                            "cannot reuse completed Reflector response because its prompt changed"
                        )
                else:
                    prior_meta = read_json(call_root / "reflector_prompt_meta.json")
                    if prior_meta.get("sha256") != stable_hash(reflector_prompt):
                        raise ValueError(
                            "cannot reuse completed Reflector response because its prompt changed"
                        )
            elif self.config.save_prompts:
                write_text(call_root / "reflector_prompt.txt", reflector_prompt)
            else:
                write_json(
                    call_root / "reflector_prompt_meta.json",
                    {"sha256": stable_hash(reflector_prompt), "estimated_tokens": estimated_tokens(reflector_prompt)},
                )
            try:
                active_role = "reflector"
                if reuse_reflector:
                    persisted_reflector = read_json(reflector_response_path)
                    reflection = validate_reflection(persisted_reflector.get("parsed"))
                    append_jsonl(
                        output_dir / "resume_events.jsonl",
                        {
                            "created_at": utc_now(),
                            "event": "reuse_completed_reflector",
                            "sequence": sequence,
                            "trajectory_id": trajectory_id,
                            "reflector_prompt_sha256": stable_hash(reflector_prompt),
                            "reflector_response_sha256": stable_hash(
                                reflector_response_path.read_text(encoding="utf-8")
                            ),
                        },
                    )
                else:
                    self._guard_cost(
                        prompt_estimate=reflector_prompt_tokens,
                        role="Reflector",
                        usage=usage,
                    )
                    reflector_raw = self.llm.generate(reflector_prompt)
                    _record_prior_response_attempts(
                        call_root=call_root,
                        role="reflector",
                        response=reflector_raw,
                        usage=usage,
                    )
                    reflection = validate_reflection(
                        extract_json_object(str(reflector_raw.get("text") or ""))
                    )
                    write_json(
                        reflector_response_path,
                        {"parsed": reflection, "raw": reflector_raw},
                    )
                    _add_usage(usage, "reflector", reflector_raw)

                curator_prompt = render_template(
                    self.curator_template,
                    {
                        "task": str(projection.get("task") or ""),
                        "trajectory": projection_text,
                        "reflection": json.dumps(reflection, ensure_ascii=False, indent=2, sort_keys=True),
                        "current_playbook": playbook,
                    },
                )
                curator_prompt_tokens = self._guard_prompt(curator_prompt, "Curator")
                if self.config.save_prompts:
                    write_text(call_root / "curator_prompt.txt", curator_prompt)
                else:
                    write_json(
                        call_root / "curator_prompt_meta.json",
                        {"sha256": stable_hash(curator_prompt), "estimated_tokens": estimated_tokens(curator_prompt)},
                    )
                active_role = "curator"
                self._guard_cost(
                    prompt_estimate=curator_prompt_tokens,
                    role="Curator",
                    usage=usage,
                )
                curator_raw = self.llm.generate(curator_prompt)
                _record_prior_response_attempts(
                    call_root=call_root,
                    role="curator",
                    response=curator_raw,
                    usage=usage,
                )
                curator = validate_curator_output(extract_json_object(str(curator_raw.get("text") or "")))
                write_json(
                    call_root / "curator_response.json",
                    {"parsed": curator, "raw": curator_raw},
                )
                _add_usage(usage, "curator", curator_raw)

                playbook, applied, next_id = apply_curator_operations(
                    playbook,
                    curator["operations"],
                    starting_id=next_id,
                )
                operation_row = {
                    "sequence": sequence,
                    "trajectory_id": trajectory_id,
                    "scenario_id": record.get("scenario_id"),
                    "source_model": record.get("model"),
                    "reflection": reflection,
                    "curator_reasoning": curator["reasoning"],
                    "requested_operation_count": len(curator["operations"]),
                    "applied_operations": applied,
                    "operation": "ADD" if applied else "NOOP",
                    "playbook_sha256_after": stable_hash(playbook),
                    "created_at": utc_now(),
                }
                append_jsonl(output_dir / "operations.jsonl", operation_row)
                write_text(playbook_path, playbook)
                snapshot = output_dir / "snapshots" / f"{sequence:04d}_ace_playbook.txt"
                write_text(snapshot, playbook)
                processed_ids.add(trajectory_id)
                state.update(
                    {
                        "status": "running",
                        "processed_trajectory_ids": sorted(processed_ids),
                        "processed_count": len(processed_ids),
                        "next_global_id": next_id,
                        "playbook_sha256": stable_hash(playbook),
                        "estimated_cost_usd": round(
                            float(
                                usage.get("billing_estimate", {}).get(
                                    "estimated_cost_usd", 0.0
                                )
                            ),
                            6,
                        ),
                        "updated_at": utc_now(),
                    }
                )
                write_json(output_dir / "usage.json", usage)
                write_json(state_path, state)
            except Exception as exc:
                if isinstance(exc, MemoryBuilderCallError):
                    _record_failed_response_attempts(
                        call_root=call_root,
                        role=active_role,
                        attempts=exc.response_attempts,
                        usage=usage,
                    )
                status = "budget_exhausted" if isinstance(exc, CostBudgetExceeded) else "error"
                state.update(
                    {
                        "status": status,
                        "failed_sequence": sequence,
                        "failed_trajectory_id": trajectory_id,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "estimated_cost_usd": round(
                            float(
                                usage.get("billing_estimate", {}).get(
                                    "estimated_cost_usd", 0.0
                                )
                            ),
                            6,
                        ),
                        "updated_at": utc_now(),
                    }
                )
                write_json(output_dir / "usage.json", usage)
                write_json(state_path, state)
                raise

        validation = validate_playbook(playbook, token_budget=self.config.playbook_token_budget)
        write_json(output_dir / "validation_report.json", validation)
        state.update(
            {
                "status": "complete" if validation["valid"] else "complete_with_validation_errors",
                "processed_trajectory_ids": sorted(processed_ids),
                "processed_count": len(processed_ids),
                "next_global_id": next_id,
                "playbook_sha256": stable_hash(playbook),
                "playbook_estimated_tokens": estimated_tokens(playbook),
                "validation_valid": validation["valid"],
                "estimated_cost_usd": round(
                    float(
                        usage.get("billing_estimate", {}).get(
                            "estimated_cost_usd", 0.0
                        )
                    ),
                    6,
                ),
                "updated_at": utc_now(),
            }
        )
        write_json(output_dir / "usage.json", usage)
        write_json(state_path, state)
        return state
