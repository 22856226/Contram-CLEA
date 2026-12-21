from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path


BASELINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BASELINE_ROOT.parents[1]
sys.path.insert(0, str(BASELINE_ROOT / "src"))

from ace_gaia2.builder import ACEBuilder, BuildConfig, CostBudgetExceeded, FROZEN_PROFILE
from ace_gaia2.io import read_json, read_jsonl, write_jsonl
from ace_gaia2.io import render_template
from ace_gaia2.llm import MemoryBuilderCallError
from ace_gaia2.playbook import (
    apply_curator_operations,
    parse_bullets,
    validate_curator_output,
)
from ace_gaia2.runtime import prepare_runtime_memory, render_runtime_block
from ace_gaia2.trajectory import project_trajectory


def synthetic_record() -> dict:
    return {
        "trajectory_id": "scenario_x::GPT55::reference",
        "scenario_id": "scenario_x",
        "ability": "search",
        "capability": "search",
        "model": "GPT55",
        "apps": ["Contacts", "MessagingAppV2"],
        "condition": "ace_matched_evidence:reference:search:GPT55",
        "ace_provenance": {
            "split": "reference",
            "model": "GPT55",
            "source_directory": "/local/example/private/run",
        },
        "task": {"task_for_learning_text": "Count all matching contacts."},
        "turns": [
            {
                "turn_id": 1,
                "user_event": {"turn_input_kind": "user_request"},
                "steps": [
                    {
                        "global_step_id": 1,
                        "turn_id": 1,
                        "event_kind": "tool_call",
                        "tool": "Contacts.search_contacts",
                        "is_write": False,
                        "args": {"for_llm": {"query": "<TEXT>"}},
                        "observation_summary": "one page returned",
                        "result": {
                            "status": "ok",
                            "kind": "dict",
                            "top_level_keys": ["contacts"],
                            "collections": [
                                {
                                    "path_template": "$.contacts",
                                    "returned_count": 20,
                                    "fields": ["id", "name"],
                                    "records_compact_deidentified": [],
                                }
                            ],
                        },
                    }
                ],
            }
        ],
        "evaluation": {
            "success": False,
            "agent_response_deidentified": "<NUMBER>",
            "num_agent_events": 3,
            "parsed_failure_signals": {"missing_write": True, "other": False},
            "derived": {"outcome": "fail", "failure_mode": "missing_write"},
        },
    }


class MockLLM:
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, prompt: str) -> dict:
        self.calls += 1
        if self.calls == 1:
            value = {
                "reasoning": "The first page was treated as the full set.",
                "error_identification": "Candidate enumeration stopped early.",
                "root_cause_analysis": "A nonempty page was mistaken for exhaustion.",
                "correct_approach": "Continue collection reads until their observed stop condition.",
                "key_insight": "Prove candidate-set completeness before finalizing.",
            }
        elif self.calls == 2:
            value = {
                "reasoning": "The playbook lacks a collection-exhaustion rule.",
                "operations": [
                    {
                        "type": "ADD",
                        "section": "verification_checklist",
                        "content": "Before finalizing an all-record query, continue collection reads until the observed exhaustion condition.",
                    }
                ],
            }
        else:
            raise AssertionError("unexpected model call")
        return {"text": json.dumps(value), "usage": {"input_tokens": 10, "output_tokens": 5}}


class FailAfterReflectorLLM(MockLLM):
    def generate(self, prompt: str) -> dict:
        if self.calls == 0:
            return super().generate(prompt)
        self.calls += 1
        raise MemoryBuilderCallError("curator unavailable", response_attempts=[])


class CuratorOnlyLLM:
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, prompt: str) -> dict:
        self.calls += 1
        value = {
            "reasoning": "The persisted reflection supports one reusable rule.",
            "operations": [
                {
                    "type": "ADD",
                    "section": "verification_checklist",
                    "content": "Before finalizing an all-record query, verify collection exhaustion.",
                }
            ],
        }
        return {"text": json.dumps(value), "usage": {"input_tokens": 10, "output_tokens": 5}}


class ACEGAIA2Tests(unittest.TestCase):
    @staticmethod
    def _load_runtime_wrapper():
        path = BASELINE_ROOT / "runtime" / "render_agent_prompt_ace_wrapper.py"
        spec = importlib.util.spec_from_file_location("ace_runtime_wrapper_test", path)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    def test_add_only_playbook_has_stable_ids(self) -> None:
        initial = (BASELINE_ROOT / "prompts" / "initial_playbook.txt").read_text(encoding="utf-8")
        updated, applied, next_id = apply_curator_operations(
            initial,
            [
                {
                    "type": "ADD",
                    "section": "verification_checklist",
                    "content": "Verify all required writes before finalizing.",
                }
            ],
        )
        bullets = parse_bullets(updated)
        self.assertIn("ver-00009", [bullet.bullet_id for bullet in bullets])
        self.assertEqual(applied[0]["bullet_id"], "ver-00009")
        self.assertEqual(applied[0]["type"], "ADD")
        self.assertEqual(next_id, 10)

    def test_curator_rejects_non_add_operation(self) -> None:
        with self.assertRaisesRegex(ValueError, "only ADD"):
            validate_curator_output(
                {
                    "reasoning": "test",
                    "operations": [
                        {"type": "MERGE", "section": "others", "content": "not allowed"}
                    ],
                }
            )

    def test_prompt_projection_omits_source_identity_and_paths(self) -> None:
        matched = project_trajectory(synthetic_record(), "matched_feedback")
        serialized = json.dumps(matched)
        self.assertNotIn("GPT55", serialized)
        self.assertNotIn("/local/example", serialized)
        self.assertIn("compact_evaluation", matched)
        no_gt = project_trajectory(synthetic_record(), "no_gt")
        self.assertNotIn("compact_evaluation", no_gt)

    def test_runtime_is_complete_playbook_without_retrieval_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            playbook = root / "source.txt"
            playbook.write_text(
                (BASELINE_ROOT / "prompts" / "initial_playbook.txt").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            config = prepare_runtime_memory(
                ability="search",
                playbook_path=playbook,
                runtime_root=root / "runtime",
                runtime_template_path=BASELINE_ROOT / "prompts" / "runtime_playbook_block.md",
            )
            ability_root = root / "runtime" / "search"
            self.assertEqual(config["retrieval"], "none")
            self.assertFalse(config["pre_tool"])
            self.assertTrue((ability_root / "ace_playbook.txt").is_file())
            self.assertFalse((ability_root / "skill_memory_bank.jsonl").exists())

    def test_runtime_wrapper_inserts_before_notifications(self) -> None:
        module = self._load_runtime_wrapper()
        prompt = "# Agent\n\n## Rules\nBase rules.\n\n## Notifications\nNotify.\n"
        block = "## ACE Evolving Playbook\n\n### PLAYBOOK BEGIN\nrule\n### PLAYBOOK END\n"
        result = module.inject_playbook(prompt, block)
        self.assertLess(result.index("## ACE Evolving Playbook"), result.index("## Notifications"))
        self.assertEqual(result.count("## ACE Evolving Playbook"), 1)

    def test_runtime_wrapper_reads_ability_from_string_tags(self) -> None:
        module = self._load_runtime_wrapper()

        class BaseWithoutAbility:
            @staticmethod
            def extract_ability_from_scenario(_scenario_path: str):
                return None

        with tempfile.TemporaryDirectory() as temporary:
            scenario = Path(temporary) / "scenario.json"
            scenario.write_text(
                json.dumps({"metadata": {"definition": {"tags": ["Universe", "Search"]}}}),
                encoding="utf-8",
            )
            self.assertEqual(module.resolve_ability(BaseWithoutAbility, str(scenario)), "search")

    def test_base_renderer_loader_registers_module_for_dataclasses(self) -> None:
        module = self._load_runtime_wrapper()
        with tempfile.TemporaryDirectory() as temporary:
            base_path = Path(temporary) / "base.py"
            base_path.write_text(
                "from dataclasses import dataclass\n"
                "@dataclass\n"
                "class Marker:\n"
                "    value: str = 'ok'\n",
                encoding="utf-8",
            )
            previous = os.environ.get("ACE_BASE_RENDERER_PATH")
            os.environ["ACE_BASE_RENDERER_PATH"] = str(base_path)
            try:
                loaded = module.load_base_renderer()
            finally:
                if previous is None:
                    os.environ.pop("ACE_BASE_RENDERER_PATH", None)
                else:
                    os.environ["ACE_BASE_RENDERER_PATH"] = previous
            self.assertEqual(loaded.Marker().value, "ok")

    def test_frozen_profile_rejects_multiple_epochs(self) -> None:
        config = BuildConfig(
            profile=FROZEN_PROFILE,
            feedback_mode="matched_feedback",
            seed=100,
            num_epochs=2,
            source_split="reference",
            source_models=("GPT55",),
            builder={},
            playbook_token_budget=80000,
            prompt_token_budget=200000,
            save_prompts=True,
        )
        with self.assertRaisesRegex(ValueError, "num_epochs=1"):
            config.validate()

    def test_builder_dry_run_makes_no_model_calls(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path = root / "audit.jsonl"
            write_jsonl(input_path, [synthetic_record()])
            mock = MockLLM()
            config = BuildConfig(
                profile=FROZEN_PROFILE,
                feedback_mode="matched_feedback",
                seed=100,
                num_epochs=1,
                source_split="reference",
                source_models=("GPT55",),
                builder={},
                playbook_token_budget=80000,
                prompt_token_budget=200000,
                save_prompts=True,
            )
            builder = ACEBuilder(
                repo_root=REPO_ROOT,
                baseline_root=BASELINE_ROOT,
                config=config,
                llm=mock,
            )
            result = builder.run(
                input_path=input_path,
                ability="search",
                output_dir=root / "dry",
                dry_run=True,
            )
            self.assertEqual(result["model_calls"], 0)
            self.assertEqual(mock.calls, 0)

    def test_one_trajectory_produces_reflect_then_curate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path = root / "audit.jsonl"
            write_jsonl(input_path, [synthetic_record()])
            mock = MockLLM()
            config = BuildConfig(
                profile=FROZEN_PROFILE,
                feedback_mode="matched_feedback",
                seed=100,
                num_epochs=1,
                source_split="reference",
                source_models=("GPT55",),
                builder={},
                playbook_token_budget=80000,
                prompt_token_budget=200000,
                save_prompts=True,
            )
            output = root / "build"
            state = ACEBuilder(
                repo_root=REPO_ROOT,
                baseline_root=BASELINE_ROOT,
                config=config,
                llm=mock,
            ).run(input_path=input_path, ability="search", output_dir=output)
            self.assertEqual(state["status"], "complete")
            self.assertEqual(mock.calls, 2)
            operations = read_jsonl(output / "operations.jsonl")
            self.assertEqual(len(operations), 1)
            self.assertEqual(operations[0]["operation"], "ADD")
            self.assertEqual(read_json(output / "usage.json")["calls"], 2)
            self.assertGreater(state["estimated_cost_usd"], 0)
            self.assertIn("ver-00009", (output / "ace_playbook.txt").read_text(encoding="utf-8"))

    def test_resume_reuses_completed_reflector_before_retrying_curator(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path = root / "audit.jsonl"
            write_jsonl(input_path, [synthetic_record()])
            config = BuildConfig(
                profile=FROZEN_PROFILE,
                feedback_mode="matched_feedback",
                seed=100,
                num_epochs=1,
                source_split="reference",
                source_models=("GPT55",),
                builder={},
                playbook_token_budget=80000,
                prompt_token_budget=200000,
                save_prompts=True,
            )
            output = root / "build"
            first = FailAfterReflectorLLM()
            with self.assertRaises(MemoryBuilderCallError):
                ACEBuilder(
                    repo_root=REPO_ROOT,
                    baseline_root=BASELINE_ROOT,
                    config=config,
                    llm=first,
                ).run(input_path=input_path, ability="search", output_dir=output)
            self.assertEqual(first.calls, 2)
            self.assertTrue(next((output / "calls").glob("*/reflector_response.json"), None))

            resumed = CuratorOnlyLLM()
            state = ACEBuilder(
                repo_root=REPO_ROOT,
                baseline_root=BASELINE_ROOT,
                config=config,
                llm=resumed,
            ).run(
                input_path=input_path,
                ability="search",
                output_dir=output,
                resume=True,
            )
            self.assertEqual(state["status"], "complete")
            self.assertEqual(resumed.calls, 1)
            events = read_jsonl(output / "resume_events.jsonl")
            self.assertEqual(events[-1]["event"], "reuse_completed_reflector")

    def test_cost_guard_blocks_before_first_model_call(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path = root / "audit.jsonl"
            write_jsonl(input_path, [synthetic_record()])
            mock = MockLLM()
            config = BuildConfig(
                profile=FROZEN_PROFILE,
                feedback_mode="matched_feedback",
                seed=100,
                num_epochs=1,
                source_split="reference",
                source_models=("GPT55",),
                builder={"max_completion_tokens": 4096},
                playbook_token_budget=80000,
                prompt_token_budget=200000,
                save_prompts=True,
                max_build_cost_usd=0.0001,
            )
            output = root / "budgeted"
            with self.assertRaises(CostBudgetExceeded):
                ACEBuilder(
                    repo_root=REPO_ROOT,
                    baseline_root=BASELINE_ROOT,
                    config=config,
                    llm=mock,
                ).run(input_path=input_path, ability="search", output_dir=output)
            self.assertEqual(mock.calls, 0)
            self.assertEqual(read_json(output / "state.json")["status"], "budget_exhausted")

    def test_runtime_template_contains_playbook_once(self) -> None:
        template = (BASELINE_ROOT / "prompts" / "runtime_playbook_block.md").read_text(encoding="utf-8")
        rendered = render_runtime_block("## TEST\n[abc-00001] rule", template)
        self.assertEqual(rendered.count("[abc-00001] rule"), 1)

    def test_eval_template_uses_strict_markers(self) -> None:
        template = (BASELINE_ROOT / "configs" / "eval_gpt55.template.toml").read_text(encoding="utf-8")
        keys = {
            "ABILITY": "search",
            "SUBSET_MANIFEST": "/tmp/subset.json",
            "IMAGE": "localhost/image",
            "MODEL": "gpt-5.5",
            "API_KEY_ENV": "KEY",
            "BASE_URL": "https://example.invalid/v1",
            "RUNTIME_ROOT": "/tmp/runtime",
            "JUDGE_MODEL": "gpt-5.5",
            "JUDGE_API_KEY_ENV": "KEY",
            "JUDGE_BASE_URL": "https://example.invalid/v1",
            "TIMEOUT": "300",
            "CONCURRENCY": "2",
            "OUTPUT_DIR": "/tmp/output",
        }
        rendered = render_template(template, keys)
        self.assertIn('splits = ["search"]', rendered)
        self.assertNotIn("{{", rendered)


if __name__ == "__main__":
    unittest.main()
