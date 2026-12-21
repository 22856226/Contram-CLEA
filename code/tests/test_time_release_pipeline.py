from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_ROOT = REPO_ROOT / "code" / "scripts"
sys.path.insert(0, str(SCRIPTS_ROOT))

from skill_memory_utils import (  # noqa: E402
    normalize_runtime_card,
    runtime_card_validation_errors,
)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONSOLIDATE = load_module(
    "consolidate_time_skill_bank",
    SCRIPTS_ROOT / "12_consolidate_time_skill_bank.py",
)
PREPARE = load_module(
    "prepare_runtime_memory",
    REPO_ROOT / "scripts" / "13_prepare_runtime_memory.py",
)


def sample_card(
    card_id: str,
    title: str,
    *,
    scope: str = "scenario_family",
) -> dict:
    return {
        "card_id": card_id,
        "title": title,
        "applies_when": "A timed obligation remains open.",
        "solves": "Premature finalization.",
        "scope": scope,
        "tags": ["deadline", "no reply", "premature_final"],
        "skill": {
            "core_rule": "Keep the obligation open until its closing event.",
            "completion_condition": ["The event or fallback closes the branch."],
            "success_contrast": [],
            "failure_contrast": ["Finalizing before the deadline fails."],
            "recovery": ["Resume from the latest live notification."],
            "efficiency": [],
        },
        "evidence": {
            "observed_feedback": [],
            "state_transition": [],
            "good_examples": [],
            "bad_examples": [],
        },
        "functions_used": [],
    }


class TimeReleasePipelineTests(unittest.TestCase):
    def test_scope_survives_runtime_normalization(self) -> None:
        normalized = normalize_runtime_card(
            sample_card(
                "skill::skill_123456789abc",
                "Keep timed obligations open",
                scope="ability_universal",
            )
        )
        self.assertEqual(normalized["scope"], "ability_universal")

    def test_time_card_schema_accepts_scope(self) -> None:
        card = sample_card(
            "skill::skill_123456789abc",
            "Keep timed obligations open",
            scope="ability_universal",
        )
        self.assertEqual(runtime_card_validation_errors(card), [])

    def test_consolidation_clusters_app_surface_variants(self) -> None:
        cards = [
            sample_card(
                "skill::skill_111111111111",
                "Keep email deadline obligations open",
            ),
            sample_card(
                "skill::skill_222222222222",
                "Keep message deadline obligations open",
            ),
            sample_card(
                "skill::skill_333333333333",
                "Enumerate every candidate before writing",
            ),
        ]
        clusters = CONSOLIDATE.cluster_cards(cards, threshold=0.30)
        self.assertTrue(any({0, 1}.issubset(set(cluster)) for cluster in clusters))

    def test_runtime_policy_separates_standard_and_time(self) -> None:
        standard = PREPARE.runtime_policy(
            "search",
            pinned_card_ids=[],
            late_tick_card_id="",
        )
        time = PREPARE.runtime_policy(
            "time",
            pinned_card_ids=["skill::skill_123456789abc"],
            late_tick_card_id="skill::skill_123456789abc",
        )
        self.assertTrue(standard["pre_tool_memory_enabled"])
        self.assertFalse(time["pre_tool_memory_enabled"])
        self.assertEqual(
            time["pinned_card_ids"],
            ["skill::skill_123456789abc"],
        )


if __name__ == "__main__":
    unittest.main()
