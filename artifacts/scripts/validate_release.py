#!/usr/bin/env python3
"""Validate the public GAIA2 artifact bundle."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = REPO_ROOT / "artifacts"
SPLIT_PATH = REPO_ROOT / "protocol" / "main_split_seed20260610.json"
RESULTS_PATH = ARTIFACT_ROOT / "results" / "gaia2_scenario_results.csv"
MANIFEST_PATH = ARTIFACT_ROOT / "results" / "gaia2_memory_bank_manifest.csv"
REPRODUCE_SCRIPT = ARTIFACT_ROOT / "scripts" / "reproduce_gaia2_tables.py"

EXPECTED_RESULT_COLUMNS = [
    "benchmark",
    "split",
    "model",
    "ability",
    "condition",
    "scenario_id",
    "success",
    "agent_events",
]


def validate_split_manifest() -> None:
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    if split.get("per_ability_reference_count") != 40:
        raise AssertionError("reference split must contain 40 tasks per ability")
    if split.get("per_ability_heldout_count") != 40:
        raise AssertionError("held-out split must contain 40 tasks per ability")

    expected_ids: dict[tuple[str, str], set[str]] = {}
    for ability, ability_split in split.get("abilities", {}).items():
        reference = ability_split.get("reference", [])
        heldout = ability_split.get("heldout", [])
        if len(reference) != 40 or len(set(reference)) != 40:
            raise AssertionError(f"invalid reference split for {ability}")
        if len(heldout) != 40 or len(set(heldout)) != 40:
            raise AssertionError(f"invalid held-out split for {ability}")
        if set(reference).intersection(heldout):
            raise AssertionError(f"split overlap for {ability}")
        expected_ids[(ability, "reference")] = set(reference)
        expected_ids[(ability, "heldout")] = set(heldout)

    with RESULTS_PATH.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["ability"], row["split"])
            if row["scenario_id"] not in expected_ids.get(key, set()):
                raise AssertionError(
                    f"result outside fixed split: {key} {row['scenario_id']}"
                )


def validate_result_schema() -> None:
    with RESULTS_PATH.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != EXPECTED_RESULT_COLUMNS:
            raise AssertionError(
                f"unexpected result columns: {reader.fieldnames}"
            )
        rows = list(reader)
    if len(rows) != 4680:
        raise AssertionError(f"expected 4680 result rows, found {len(rows)}")

    forbidden_columns = {
        "agent_response",
        "failure_reason",
        "verifier_report",
        "scenario_file",
        "provider",
        "base_url",
        "source_path",
    }
    if forbidden_columns.intersection(reader.fieldnames or []):
        raise AssertionError("private or verbose fields found in result release")


def validate_jsonl(path: Path) -> None:
    card_ids: set[str] = set()
    count = 0
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AssertionError(f"{path}:{line_number}: {exc}") from exc
        card_id = record.get("card_id")
        if not isinstance(card_id, str) or not card_id:
            raise AssertionError(f"{path}:{line_number}: missing card_id")
        if card_id in card_ids:
            raise AssertionError(f"{path}: duplicate card_id {card_id}")
        card_ids.add(card_id)
        count += 1
    if count == 0:
        raise AssertionError(f"empty bank: {path}")


def validate_manifest() -> None:
    with MANIFEST_PATH.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 54:
        raise AssertionError(f"expected 54 manifest entries, found {len(rows)}")

    listed_paths = set()
    for row in rows:
        path = REPO_ROOT / row["relative_path"]
        if not path.is_file():
            raise AssertionError(f"manifest file missing: {row['relative_path']}")
        listed_paths.add(path.resolve())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row["sha256"]:
            raise AssertionError(f"hash mismatch: {row['relative_path']}")
        if path.suffix == ".jsonl":
            validate_jsonl(path)
            record_count = sum(
                1
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
            if record_count != int(row["records"]):
                raise AssertionError(
                    f"record count mismatch: {row['relative_path']}"
                )
        elif path.name == "runtime_policy.json":
            json.loads(path.read_text(encoding="utf-8"))

    actual_paths = {
        path.resolve()
        for path in (ARTIFACT_ROOT / "memory_banks").rglob("*")
        if path.is_file()
    }
    if listed_paths != actual_paths:
        missing = sorted(str(path) for path in actual_paths - listed_paths)
        extra = sorted(str(path) for path in listed_paths - actual_paths)
        raise AssertionError(
            f"memory manifest coverage mismatch; unlisted={missing}, extra={extra}"
        )


def validate_time_policies() -> None:
    for policy_path in (
        ARTIFACT_ROOT
        / "memory_banks"
        / "gaia2"
        / "contramem"
        / "time"
        / "runtime_policy.json",
        *(
            ARTIFACT_ROOT
            / "memory_banks"
            / "gaia2"
            / "self_memory"
            / model
            / "time"
            / "runtime_policy.json"
            for model in ("gpt55", "claude_sonnet_4_6", "deepseek_v4_pro")
        ),
    ):
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        bank_path = policy_path.with_name("skill_memory_bank.jsonl")
        card_ids = {
            json.loads(line)["card_id"]
            for line in bank_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        selected_ids = list(policy.get("pinned_card_ids", []))
        late_card = policy.get("late_tick_reinject_card_id")
        if late_card:
            selected_ids.append(late_card)
        missing = sorted(set(selected_ids) - card_ids)
        if missing:
            raise AssertionError(
                f"{policy_path.relative_to(REPO_ROOT)} references missing cards: "
                f"{missing}"
            )
        if policy.get("pre_tool_memory_enabled") is not False:
            raise AssertionError(
                f"{policy_path.relative_to(REPO_ROOT)} must disable pre-tool memory"
            )


def validate_public_text() -> None:
    private_path_patterns = (
        re.compile(
            re.escape("/" + "Users" + "/") + r"(?!<USER>)[^/\s]+/"
        ),
        re.compile(
            re.escape("/" + "home" + "/")
            + r"(?!agent(?:/|\b)|<USER>)[^/\s]+/"
        ),
    )
    secret_patterns = (
        re.compile(r"ghp_[A-Za-z0-9]{20,}"),
        re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
        re.compile(r"hf_[A-Za-z0-9]{20,}"),
        re.compile(r"sk-(?:or-v1-)?[A-Za-z0-9]{20,}"),
    )

    text_suffixes = {
        ".csv",
        ".json",
        ".jsonl",
        ".md",
        ".py",
        ".toml",
        ".tpl",
        ".txt",
        ".yaml",
        ".yml",
    }
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        if path.suffix.lower() not in text_suffixes:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for pattern in private_path_patterns:
            if pattern.search(text):
                raise AssertionError(
                    f"private path found in {path.relative_to(REPO_ROOT)}"
                )
        for pattern in secret_patterns:
            if pattern.search(text):
                raise AssertionError(
                    f"credential-like value found in {path.relative_to(REPO_ROOT)}"
                )


def run_reproduction_check() -> None:
    completed = subprocess.run(
        [sys.executable, str(REPRODUCE_SCRIPT), "--check-only"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise AssertionError(
            "table reproduction failed:\n"
            + completed.stdout
            + completed.stderr
        )


def main() -> None:
    validate_split_manifest()
    validate_result_schema()
    validate_manifest()
    validate_time_policies()
    validate_public_text()
    run_reproduction_check()
    print(
        "PASS: split, artifact schema, bank hashes, Time policies, anonymity "
        "checks, and paper-table reproduction all succeeded."
    )


if __name__ == "__main__":
    main()
