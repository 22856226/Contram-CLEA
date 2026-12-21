from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


BASELINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BASELINE_ROOT.parents[1]
sys.path.insert(0, str(BASELINE_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "code" / "scripts"))

from awm_gaia2.builder import BuildConfig, build_prompt, run_build
from awm_gaia2.audit import materialize_selection
from awm_gaia2.io import read_jsonl, stable_hash
from awm_gaia2.trajectory import format_examples, project_record
from awm_gaia2.workflows import (
    drop_single_step_workflows,
    parse_workflows,
    validate_workflow_bank,
)
def _load_wrapper():
    path = BASELINE_ROOT / "runtime" / "render_agent_prompt_awm_wrapper.py"
    spec = importlib.util.spec_from_file_location("awm_test_wrapper", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load AWM wrapper")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AWMProjectionTests(unittest.TestCase):
    def test_projection_hides_runtime_provenance_and_exact_answer(self) -> None:
        record = {
            "task": {"task_for_learning_deidentified": "Find the requested record."},
            "turns": [
                {
                    "steps": [
                        {
                            "global_step_id": 1,
                            "tool": "Contacts.search",
                            "args": {"deidentified": {"query": "<QUERY>"}},
                            "observation_summary": "One matching contact was observed.",
                        },
                        {
                            "global_step_id": 2,
                            "tool": "AgentUserInterface.send_message_to_user",
                            "args": {"deidentified": {"content": "private exact answer"}},
                            "observation_summary": "The response was delivered.",
                        },
                    ]
                }
            ],
        }
        scenario_id = "scenario_example"
        projected = project_record(
            record,
            scenario_id=scenario_id,
            source_model="GPT55",
            split="reference",
        )
        prompt = format_examples([projected])
        self.assertNotIn(scenario_id, prompt)
        self.assertNotIn("GPT55", prompt)
        self.assertNotIn("verifier", prompt.lower())
        self.assertNotIn("oracle", prompt.lower())
        self.assertIn("<FINAL_RESPONSE>", prompt)
        self.assertNotIn("private exact answer", prompt)

    def test_only_prompt_fields_are_rendered(self) -> None:
        example = {
            "scenario_id": "scenario_secret",
            "source_model": "model_secret",
            "task": "Find the requested record.",
            "steps": [
                {"tool": "App.read", "args": {"query": "<TEXT>"}, "environment_after_action": "Observed list with 2 items"},
                {"tool": "AgentUserInterface.send_message_to_user", "args": {"content": "<FINAL_RESPONSE>"}, "environment_after_action": "Observed string result"},
            ],
        }
        prompt = format_examples([example])
        self.assertNotIn("scenario_secret", prompt)
        self.assertNotIn("model_secret", prompt)


class AWMWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bank = """Workflow 1: Enumerate records
<think>Read the first page.</think>
<action>App.list(offset=0)</action>
<think>Read the next page if needed.</think>
<action>App.list(offset={next_offset})</action>

Workflow 2: Report the requested field
<think>Search the requested set.</think>
<action>App.search(query={query})</action>
<think>Return only the requested field.</think>
<action>AgentUserInterface.send_message_to_user(content={result})</action>
"""

    def test_parser_and_validator(self) -> None:
        workflows = parse_workflows(self.bank)
        self.assertEqual(len(workflows), 2)
        self.assertEqual([workflow.action_count for workflow in workflows], [2, 2])
        report = validate_workflow_bank(self.bank)
        self.assertTrue(report["valid"], report["errors"])

    def test_validator_rejects_leakage_and_single_step(self) -> None:
        bad = """Workflow 1: Copy oracle answer
<action>AgentUserInterface.send_message_to_user(content=user@example.com)</action>
"""
        report = validate_workflow_bank(bad)
        self.assertFalse(report["valid"])
        self.assertTrue(any("at least 2" in error for error in report["errors"]))
        self.assertTrue(any("oracle" in error for error in report["errors"]))

    def test_single_step_filter_is_deterministic(self) -> None:
        mixed = self.bank + """
Workflow 3: Reply once
<think>Return the answer.</think>
<action>AgentUserInterface.send_message_to_user(content={result})</action>
"""
        filtered, dropped = drop_single_step_workflows(mixed)
        self.assertEqual(len(dropped), 1)
        self.assertEqual(dropped[0]["name"], "Reply once")
        report = validate_workflow_bank(filtered)
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["workflow_count"], 2)


class AWMRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.wrapper = _load_wrapper()

    def test_ability_resolution_reads_nested_tags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scenario = Path(tmp) / "scenario.json"
            scenario.write_text(
                json.dumps({"metadata": {"definition": {"tags": ["Universe", "Search"]}}}),
                encoding="utf-8",
            )
            ability = self.wrapper.resolve_ability(SimpleNamespace(), str(scenario))
            self.assertEqual(ability, "search")

    def test_full_library_injection_has_no_retrieval(self) -> None:
        block = "## Agent Workflow Memory\n\nWorkflow 1: Example\n"
        prompt = "base\n\n## Notifications\nnone\n"
        rendered = self.wrapper.inject_workflows(prompt, block)
        self.assertIn(block.strip(), rendered)
        self.assertLess(rendered.index("## Agent Workflow Memory"), rendered.index("## Notifications"))

    def test_runtime_file_resolution_uses_flat_mount(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "awm_workflows.txt").write_text("Workflow 1: x", encoding="utf-8")
            (root / "runtime_workflow_block.md").write_text("{{workflows}}", encoding="utf-8")
            scenario = root / "scenario.json"
            scenario.write_text(
                json.dumps({"metadata": {"definition": {"tags": ["Universe", "Search"]}}}),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"AWM_WORKFLOW_DIR": str(root)}):
                ability, bank, template = self.wrapper.resolve_workflow_files(
                    SimpleNamespace(), str(scenario)
                )
            self.assertEqual(ability, "search")
            self.assertEqual(bank, root / "awm_workflows.txt")
            self.assertEqual(template, root / "runtime_workflow_block.md")

    def test_trace_backed_selection_audit(self) -> None:
        bank = """Workflow 1: Enumerate records
<think>Read the first page.</think>
<action>App.list(offset=0)</action>
<think>Continue until complete.</think>
<action>App.list(offset={next_offset})</action>
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ability_root = root / "runtime" / "search"
            scenario_dir = root / "run" / "search" / "scenario_test"
            ability_root.mkdir(parents=True)
            scenario_dir.mkdir(parents=True)
            (ability_root / "awm_workflows.txt").write_text(bank, encoding="utf-8")
            (ability_root / "runtime_workflow_block.md").write_text(
                "## Agent Workflow Memory\n\n{{workflows}}\n", encoding="utf-8"
            )
            (ability_root / "awm_runtime_config.json").write_text(
                json.dumps({"ability": "search", "bank_sha256": stable_hash(bank)}),
                encoding="utf-8",
            )
            block = "## Agent Workflow Memory\n\n" + bank.strip() + "\n"
            trace = {
                "seq": 1,
                "type": "llm_call",
                "request": {"messages": [{"role": "system", "content": "base\n" + block}]},
            }
            (scenario_dir / "trace.jsonl").write_text(
                json.dumps(trace) + "\n", encoding="utf-8"
            )
            selection = materialize_selection(scenario_dir, ability_root)
            self.assertTrue(selection["injected"])
            self.assertEqual(selection["retrieval"], "none")
            self.assertTrue((scenario_dir / "AWM_MEMORY_SELECTION.json").is_file())


class AWMBuilderTests(unittest.TestCase):
    def test_dry_run_writes_no_bank(self) -> None:
        config = BuildConfig.from_json(BASELINE_ROOT / "configs" / "build.example.json")
        examples = [
            {
                "scenario_id": "scenario_test",
                "source_model": "GPT55",
                "split": "reference",
                "ability": "search",
                "task": "Find a requested item.",
                "steps": [
                    {"tool": "App.search", "args": {"query": "<TEXT>"}, "environment_after_action": "Observed list with 1 item"},
                    {"tool": "AgentUserInterface.send_message_to_user", "args": {"content": "<FINAL_RESPONSE>"}, "environment_after_action": "Observed string result"},
                ],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            report = run_build(
                repo_root=REPO_ROOT,
                baseline_root=BASELINE_ROOT,
                config=config,
                ability="search",
                examples=examples,
                output_dir=Path(tmp),
                dry_run=True,
            )
            self.assertEqual(report["status"], "dry_run")
            self.assertTrue((Path(tmp) / "induction_prompt.txt").is_file())
            self.assertFalse((Path(tmp) / "workflow_bank.txt").exists())

    def test_upstream_prompt_hashes_are_frozen(self) -> None:
        snapshot = json.loads(
            (
                BASELINE_ROOT
                / "third_party"
                / "agent-workflow-memory"
                / "UPSTREAM_SNAPSHOT.json"
            ).read_text()
        )
        for name, expected in snapshot["files"].items():
            text = (
                BASELINE_ROOT / "third_party" / "agent-workflow-memory" / name
            ).read_text(encoding="utf-8")
            self.assertEqual(stable_hash(text), expected)


if __name__ == "__main__":
    unittest.main()
