from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code/scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from function_memory_utils import (  # noqa: E402
    build_delta_evidence,
    contains_raw_private_values,
    extract_function_observations,
    merge_deltas_into_store,
    read_jsonl,
)
from rtm_gaia2.hierarchical_memory import (  # noqa: E402
    canonical_args_for,
    grouping_canonical_args_for,
    result_schema_signature,
    task_for_learning_deidentified,
    task_for_learning_text,
    value_for_llm_learning,
)


class FunctionMemoryPipelineTests(unittest.TestCase):
    def test_task_for_learning_text_light_sanitization_consistency(self) -> None:
        text = "Send a message to Axel and email Nalani Jensen about Wine Tasting at 2026-06-11 10:30."
        out1 = task_for_learning_deidentified(text)
        out2 = task_for_learning_deidentified(text)
        self.assertEqual(out1, out2)
        self.assertIn("Wine Tasting", out1)
        self.assertNotIn("<PERSON", out1)

    def test_task_for_learning_text_keeps_semantic_title_case(self) -> None:
        text = "Purchase one of every variant of the Dreamworks Trolls BFF Blanket before Phone Call."
        out = task_for_learning_text(text)
        self.assertIn("Dreamworks Trolls BFF Blanket", out)
        self.assertIn("Phone Call", out)
        self.assertNotIn("<PERSON", out)

    def test_task_for_learning_text_sanitizes_high_risk_patterns(self) -> None:
        text = "Email a@example.com, call +1 555 123 4567, and inspect /Users/<USER>/private/file.txt with token 123e4567-e89b-12d3-a456-426614174000."
        out = task_for_learning_text(text)
        self.assertIn("<EMAIL>", out)
        self.assertIn("<PHONE>", out)
        self.assertIn("<PATH>", out)
        self.assertIn("<ID_OR_TOKEN>", out)

    def test_task_for_learning_text_sanitizes_address_without_eating_time(self) -> None:
        text = "Book a cab to 1423 SE Division St, Portland, OR 97202 30 minutes before the event."
        out = task_for_learning_text(text)
        self.assertIn("<ADDRESS>", out)
        self.assertIn("30 minutes", out)
        self.assertNotIn("1423", out)

    def test_value_for_llm_learning_preserves_semantic_names_and_titles(self) -> None:
        value = {
            "attendee": "Maya Chen",
            "product_name": "Dreamworks Trolls BFF Blanket",
            "title": "Wine Tasting",
            "job": "School Principal",
        }
        out = value_for_llm_learning(value)
        self.assertEqual(out["attendee"], "Maya Chen")
        self.assertEqual(out["product_name"], "Dreamworks Trolls BFF Blanket")
        self.assertEqual(out["title"], "Wine Tasting")
        self.assertEqual(out["job"], "School Principal")
        self.assertNotIn("<PERSON", json.dumps(out))

    def test_value_for_llm_learning_does_not_corrupt_datetime_as_phone(self) -> None:
        value = {
            "start_datetime": "2024-10-15 00:00:00",
            "end_datetime": "2024-10-15 23:59:59",
            "ride_time": "2024-10-15T09:30:00",
        }
        out = value_for_llm_learning(value)
        serialized = json.dumps(out)
        self.assertNotIn("<PHONE>:", serialized)
        self.assertNotIn("<PHONE>-", serialized)
        self.assertNotIn("<PHONE>T", serialized)
        self.assertEqual(out["start_datetime"], "2024-10-15 00:00:00")
        self.assertEqual(out["end_datetime"], "2024-10-15 23:59:59")

    def test_product_name_not_person_canonical(self) -> None:
        args = canonical_args_for({"product_name": "Dreamworks Trolls BFF Blanket"})
        self.assertEqual(args["product_name"], "<PRODUCT_NAME_OR_TEXT>")

    def test_title_and_job_do_not_canonicalize_to_person(self) -> None:
        args = canonical_args_for({"title": "Wine Tasting", "job": "School Principal"})
        self.assertNotEqual(args["title"], "<PERSON_OR_CONTACT>")
        self.assertNotEqual(args["job"], "<PERSON_OR_CONTACT>")

    def test_path_roles_canonicalize_source_destination(self) -> None:
        args = canonical_args_for({"path1": "/tmp/source.txt", "path2": "/tmp/dest.txt"})
        self.assertEqual(args["path1"], "<SOURCE_PATH>")
        self.assertEqual(args["path2"], "<DESTINATION_PATH>")
        grouping = grouping_canonical_args_for({"path1": "/tmp/source.txt", "path2": "/tmp/dest.txt"})
        self.assertEqual(grouping["path1"], "<SOURCE_PATH>")
        self.assertEqual(grouping["path2"], "<DESTINATION_PATH>")

    def test_zip_code_grouping_canonical(self) -> None:
        args = grouping_canonical_args_for({"zip_code": "60631", "folder_name": "INBOX"})
        self.assertEqual(args["zip_code"], "<ZIP_CODE>")
        self.assertEqual(args["folder_name"], "INBOX")

    def test_result_schema_path_templates(self) -> None:
        result = {
            "kind": "dict",
            "top_level_keys": ["a54563a9fba34e7fb58497d3c7588274"],
            "collections": [{"path": "a54563a9fba34e7fb58497d3c7588274.emails", "fields": ["subject"]}],
            "scalars": [{"path": "a54563a9fba34e7fb58497d3c7588274.name", "kind": "string"}],
        }
        sig = result_schema_signature(result)
        paths = [c["path_template"] for c in sig["collections"]] + [s["path_template"] for s in sig["scalars"]]
        self.assertTrue(all("<RECORD_ID>" in p for p in paths))

    def test_function_observation_has_evidence_ref(self) -> None:
        tr = {
            "trajectory_id": "t1",
            "scenario_id": "s1",
            "ability": "search",
            "model": "m",
            "condition": "c",
            "task": {
                "task_for_learning_text": "Find emails.",
                "task_for_learning_deidentified": "Find emails.",
                "sanitization_policy": "raw_or_lightly_sanitized_for_llm",
            },
            "evaluation": {"success": True, "reward": 1, "derived": {"failure_mode": None}, "parsed_failure_signals": {}},
            "turns": [
                {
                    "turn_id": 1,
                    "steps": [
                        {
                            "turn_id": 1,
                            "step_id": 1,
                            "global_step_id": 1,
                            "source_event_index": 2,
                            "tool": "EmailClientV2.list_emails",
                            "event_kind": "SEARCH",
                            "is_write": False,
                            "actor": "agent",
                            "actor_source": "events",
                            "is_agent_observed_action": True,
                            "is_environment_event": False,
                            "args": {"deidentified": {"folder_name": "INBOX"}, "canonical": {"folder_name": "<FOLDER>"}, "grouping_canonical": {"folder_name": "INBOX"}, "arg_keys": ["folder_name"]},
                            "result": {"status": "ok", "kind": "dict", "schema_signature": {"hash": "h", "top_level_keys_template": ["emails"], "collections": [], "scalars": []}},
                        }
                    ],
                }
            ],
        }
        obs = extract_function_observations([tr])
        self.assertEqual(len(obs), 1)
        self.assertIn("evidence_ref", obs[0])
        self.assertEqual(obs[0]["tool"], "EmailClientV2.list_emails")

    def test_group_pagination_collapse(self) -> None:
        base = {
            "trajectory_id": "t1",
            "scenario_id": "s1",
            "ability": "search",
            "model": "m",
            "condition": "c",
            "trajectory_success": True,
            "tool": "EmailClientV2.list_emails",
            "app": "EmailClientV2",
            "function": "list_emails",
            "event_kind": "SEARCH",
            "is_write": False,
            "result_status": "ok",
            "result_schema_signature": {"hash": "schema1"},
            "arg_keys": ["folder_name", "offset", "limit"],
            "evidence_ref": {"trajectory_id": "t1", "global_step_id": 1},
            "result_collections_compact": [],
            "result_scalars_compact": [],
        }
        observations = []
        for offset in [0, 10, 20]:
            obs = dict(base)
            obs["observation_id"] = f"obs{offset}"
            obs["global_step_id"] = offset + 1
            obs["args_grouping_canonical"] = {"folder_name": "INBOX", "offset": "<OFFSET>", "limit": "<PAGE_SIZE>"}
            observations.append(obs)
        deltas = build_delta_evidence(observations, "b1", task_count=1)
        groups = deltas[0]["call_groups_delta"]
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["pattern_type"], "pagination")
        self.assertNotIn("offset", groups[0]["args_grouping_canonical"])

    def test_evidence_store_merge(self) -> None:
        observations = [
            {
                "observation_id": "o1",
                "trajectory_id": "t1",
                "scenario_id": "s1",
                "ability": "search",
                "model": "m",
                "condition": "c",
                "trajectory_success": True,
                "tool": "Contacts.get_contacts",
                "app": "Contacts",
                "function": "get_contacts",
                "event_kind": "READ",
                "is_write": False,
                "args_grouping_canonical": {"offset": "<OFFSET>"},
                "args_deidentified": {"offset": 0},
                "args_canonical": {"offset": "<OFFSET>"},
                "arg_keys": ["offset"],
                "result_status": "ok",
                "result_schema_signature": {"hash": "h"},
                "evidence_ref": {"trajectory_id": "t1", "global_step_id": 1},
            }
        ]
        deltas = build_delta_evidence(observations, "b1", task_count=1)
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "store"
            merge_deltas_into_store(deltas, store)
            self.assertTrue((store / "Contacts__get_contacts" / "aggregate_stats.json").exists())
            self.assertEqual(len(read_jsonl(store / "Contacts__get_contacts" / "observations.jsonl")), 1)

    def test_no_private_hash_false_positive(self) -> None:
        self.assertFalse(contains_raw_private_values(json.dumps({"evidence_store_hash": "a21b9541d65b0da2c600c3eeb392b50615027f8602f296f4dbf5c6d6b7b09509"})))


if __name__ == "__main__":
    unittest.main()
