#!/usr/bin/env python3
"""Recompute the released GAIA2/ARE paper tables from minimal records."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Iterable


ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ARTIFACT_ROOT / "results" / "gaia2_scenario_results.csv"
TARGETS_PATH = ARTIFACT_ROOT / "results" / "gaia2_paper_targets.json"
MANIFEST_PATH = ARTIFACT_ROOT / "results" / "gaia2_memory_bank_manifest.csv"

ABILITIES = ("execution", "search", "ambiguity", "adaptability", "time")
SHORT_ABILITIES = ("execution", "search", "ambiguity")
SOURCE_MODELS = ("GPT-5.5", "Claude Sonnet 4.6", "DeepSeek V4 Pro")
ALL_MODELS = SOURCE_MODELS + ("Qwen3.7 Plus",)
ONE_DECIMAL = Decimal("0.1")


def round_one_decimal(value: float) -> float:
    """Round reported statistics to one decimal using conventional half-up ties."""
    return float(
        Decimal(str(value)).quantize(ONE_DECIMAL, rounding=ROUND_HALF_UP)
    )


def format_one_decimal(value: float, *, signed: bool = False) -> str:
    rounded = Decimal(str(value)).quantize(
        ONE_DECIMAL, rounding=ROUND_HALF_UP
    )
    return f"{rounded:+.1f}" if signed else f"{rounded:.1f}"


def load_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with RESULTS_PATH.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            rows.append(
                {
                    **raw,
                    "success": int(raw["success"]),
                    "agent_events": (
                        None if raw["agent_events"] == "" else int(raw["agent_events"])
                    ),
                }
            )
    return rows


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def select(
    rows: Iterable[dict[str, Any]],
    *,
    split: str,
    model: str,
    ability: str,
    condition: str,
) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row["split"] == split
        and row["model"] == model
        and row["ability"] == ability
        and row["condition"] == condition
    ]


def pass_count(
    rows: Iterable[dict[str, Any]],
    *,
    split: str,
    model: str,
    ability: str,
    condition: str,
) -> int:
    cell = select(
        rows,
        split=split,
        model=model,
        ability=ability,
        condition=condition,
    )
    if len(cell) != 40:
        raise AssertionError(
            f"expected 40 rows for {split}/{model}/{ability}/{condition}, "
            f"found {len(cell)}"
        )
    if len({row["scenario_id"] for row in cell}) != 40:
        raise AssertionError(
            f"duplicate scenario IDs in {split}/{model}/{ability}/{condition}"
        )
    return sum(row["success"] for row in cell)


def pass_vector(
    rows: Iterable[dict[str, Any]],
    *,
    split: str,
    model: str,
    condition: str,
    abilities: Iterable[str] = ABILITIES,
) -> list[int]:
    return [
        pass_count(
            rows,
            split=split,
            model=model,
            ability=ability,
            condition=condition,
        )
        for ability in abilities
    ]


def percent(passes: int, total: int = 40) -> float:
    return 100.0 * passes / total


def exact_two_sided_binomial_p(a: int, b: int) -> float:
    n = a + b
    k = min(a, b)
    lower_tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * lower_tail)


def assert_vector(actual: list[int], expected: list[int], label: str) -> None:
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected}, found {actual}")


def assert_paired_scenarios(
    rows: list[dict[str, Any]],
    *,
    split: str,
    model: str,
    ability: str,
    conditions: Iterable[str],
) -> None:
    scenario_sets = []
    for condition in conditions:
        cell = select(
            rows,
            split=split,
            model=model,
            ability=ability,
            condition=condition,
        )
        scenario_sets.append({row["scenario_id"] for row in cell})
    if any(current != scenario_sets[0] for current in scenario_sets[1:]):
        raise AssertionError(
            f"unpaired scenarios for {split}/{model}/{ability}: "
            f"{tuple(conditions)}"
        )


def validate_structure(rows: list[dict[str, Any]]) -> None:
    if len(rows) != 4680:
        raise AssertionError(f"expected 4680 released rows, found {len(rows)}")

    unique_keys = {
        (
            row["split"],
            row["model"],
            row["ability"],
            row["condition"],
            row["scenario_id"],
        )
        for row in rows
    }
    if len(unique_keys) != len(rows):
        raise AssertionError("duplicate scenario-condition rows found")

    for row in rows:
        if row["benchmark"] != "GAIA2/ARE":
            raise AssertionError(f"unexpected benchmark: {row['benchmark']}")
        if row["success"] not in (0, 1):
            raise AssertionError(f"invalid success value: {row['success']}")
        if row["agent_events"] is not None and row["agent_events"] < 0:
            raise AssertionError(f"invalid agent event count: {row['agent_events']}")

    for model in ALL_MODELS:
        for ability in ABILITIES:
            assert_paired_scenarios(
                rows,
                split="heldout",
                model=model,
                ability=ability,
                conditions=("no_memory", "contramem"),
            )
            assert_paired_scenarios(
                rows,
                split="reference",
                model=model,
                ability=ability,
                conditions=("no_memory", "contramem"),
            )
    for model in SOURCE_MODELS:
        for ability in ABILITIES:
            assert_paired_scenarios(
                rows,
                split="heldout",
                model=model,
                ability=ability,
                conditions=("no_memory", "self_memory", "contramem"),
            )

    extra_conditions = {
        "gpt55_multi_rollout": SHORT_ABILITIES,
        "function_cards_only": SHORT_ABILITIES,
        "skill_cards_only": SHORT_ABILITIES,
        "raw_trajectory_retrieval": SHORT_ABILITIES,
        "awm": SHORT_ABILITIES,
        "ace": SHORT_ABILITIES,
        "reflector_append_only": ABILITIES[:4],
    }
    for condition, abilities in extra_conditions.items():
        for ability in abilities:
            assert_paired_scenarios(
                rows,
                split="heldout",
                model="GPT-5.5",
                ability=ability,
                conditions=("no_memory", condition),
            )

    for row in rows:
        if (
            row["condition"] in {"no_memory", "self_memory", "contramem"}
            and row["agent_events"] is None
        ):
            raise AssertionError("main-condition row is missing agent_events")


def validate_paper_targets(
    rows: list[dict[str, Any]], targets: dict[str, Any]
) -> None:
    for model, conditions in targets["main_heldout_passes"].items():
        for condition, expected in conditions.items():
            assert_vector(
                pass_vector(
                    rows,
                    split="heldout",
                    model=model,
                    condition=condition,
                ),
                expected,
                f"main heldout {model}/{condition}",
            )

    for model, conditions in targets["reference_passes"].items():
        for condition, expected in conditions.items():
            assert_vector(
                pass_vector(
                    rows,
                    split="reference",
                    model=model,
                    condition=condition,
                ),
                expected,
                f"reference {model}/{condition}",
            )

    for condition, expected in targets["component_passes"].items():
        assert_vector(
            pass_vector(
                rows,
                split="heldout",
                model="GPT-5.5",
                condition=condition,
                abilities=SHORT_ABILITIES,
            ),
            expected,
            f"component {condition}",
        )

    for condition, expected in targets["prior_memory_passes"].items():
        assert_vector(
            pass_vector(
                rows,
                split="heldout",
                model="GPT-5.5",
                condition=condition,
                abilities=SHORT_ABILITIES,
            ),
            expected,
            f"prior memory {condition}",
        )


def load_bank_counts() -> dict[tuple[str, str, str, str], int]:
    counts: dict[tuple[str, str, str, str], int] = {}
    with MANIFEST_PATH.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (
                row["condition"],
                row["model"],
                row["ability"],
                row["bank_type"],
            )
            counts[key] = int(row["records"])
    return counts


def compute_event_means(rows: list[dict[str, Any]]) -> dict[str, list[float]]:
    output: dict[str, list[float]] = {}
    for ability in ABILITIES:
        models = SOURCE_MODELS if ability == "time" else ALL_MODELS
        values = []
        for condition in ("no_memory", "contramem"):
            cell = [
                row
                for row in rows
                if row["split"] == "heldout"
                and row["ability"] == ability
                and row["model"] in models
                and row["condition"] == condition
            ]
            expected_n = 120 if ability == "time" else 160
            if len(cell) != expected_n:
                raise AssertionError(
                    f"event table {ability}/{condition}: "
                    f"expected {expected_n} rows, found {len(cell)}"
                )
            values.append(sum(row["agent_events"] for row in cell) / len(cell))
        output[ability] = values
    output["macro"] = [
        sum(output[ability][index] for ability in ABILITIES) / len(ABILITIES)
        for index in range(2)
    ]
    return output


def compute_flips(rows: list[dict[str, Any]]) -> dict[str, Any]:
    failure_to_pass = 0
    pass_to_failure = 0
    for model in ALL_MODELS:
        for ability in ABILITIES:
            baseline = {
                row["scenario_id"]: row["success"]
                for row in select(
                    rows,
                    split="heldout",
                    model=model,
                    ability=ability,
                    condition="no_memory",
                )
            }
            memory = {
                row["scenario_id"]: row["success"]
                for row in select(
                    rows,
                    split="heldout",
                    model=model,
                    ability=ability,
                    condition="contramem",
                )
            }
            for scenario_id in baseline:
                before, after = baseline[scenario_id], memory[scenario_id]
                failure_to_pass += int(before == 0 and after == 1)
                pass_to_failure += int(before == 1 and after == 0)
    discordant = failure_to_pass + pass_to_failure
    chi_square = (failure_to_pass - pass_to_failure) ** 2 / discordant
    return {
        "failure_to_pass": failure_to_pass,
        "pass_to_failure": pass_to_failure,
        "mcnemar_chi_square": chi_square,
        "exact_two_sided_p": exact_two_sided_binomial_p(
            failure_to_pass, pass_to_failure
        ),
    }


def validate_derived_statistics(
    rows: list[dict[str, Any]],
    targets: dict[str, Any],
    bank_counts: dict[tuple[str, str, str, str], int],
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    event_means = compute_event_means(rows)
    for ability, expected in targets["heldout_event_means"].items():
        actual = [round_one_decimal(value) for value in event_means[ability]]
        if actual != expected:
            raise AssertionError(
                f"event means {ability}: expected {expected}, found {actual}"
            )

    flips = compute_flips(rows)
    expected_flips = targets["paired_flips"]
    for key in ("failure_to_pass", "pass_to_failure"):
        if flips[key] != expected_flips[key]:
            raise AssertionError(
                f"{key}: expected {expected_flips[key]}, found {flips[key]}"
            )
    if round_one_decimal(flips["mcnemar_chi_square"]) != expected_flips[
        "mcnemar_chi_square"
    ]:
        raise AssertionError("McNemar statistic does not match the paper")

    expected_bank = targets["shared_bank_cards"]
    function_count = bank_counts[("contramem", "shared", "all", "function")]
    if function_count != expected_bank["function"]:
        raise AssertionError("shared Function Card count mismatch")
    skill_total = 0
    for ability in ABILITIES:
        actual = bank_counts[("contramem", "shared", ability, "skill")]
        if actual != expected_bank[ability]:
            raise AssertionError(
                f"shared {ability} Skill Card count: "
                f"expected {expected_bank[ability]}, found {actual}"
            )
        skill_total += actual
    if skill_total != expected_bank["skill_total"]:
        raise AssertionError("shared Skill Card total mismatch")

    for ability, expected in targets["curator_ablation"].items():
        raw_cards = bank_counts[
            ("reflector_append_only", "GPT-5.5", ability, "skill")
        ]
        curated_cards = bank_counts[("contramem", "shared", ability, "skill")]
        raw_passes = pass_count(
            rows,
            split="heldout",
            model="GPT-5.5",
            ability=ability,
            condition="reflector_append_only",
        )
        curated_passes = pass_count(
            rows,
            split="heldout",
            model="GPT-5.5",
            ability=ability,
            condition="contramem",
        )
        actual = {
            "append_only_cards": raw_cards,
            "curated_cards": curated_cards,
            "append_only_passes": raw_passes,
            "curated_passes": curated_passes,
        }
        if actual != expected:
            raise AssertionError(
                f"curator ablation {ability}: expected {expected}, found {actual}"
            )

    return event_means, flips


def markdown_rate_table(
    title: str,
    rows: list[tuple[str, list[int], int]],
    abilities: Iterable[str],
) -> str:
    ability_list = list(abilities)
    header = "| Method | " + " | ".join(ability.title() for ability in ability_list)
    header += " | Overall |"
    divider = "|" + "---|" * (len(ability_list) + 2)
    lines = [f"## {title}", "", header, divider]
    for label, passes, denominator in rows:
        rates = [percent(value, denominator) for value in passes]
        overall = 100.0 * sum(passes) / (denominator * len(passes))
        values = " | ".join(format_one_decimal(value) for value in rates)
        lines.append(
            f"| {label} | {values} | {format_one_decimal(overall)} |"
        )
    return "\n".join(lines)


def render_markdown(
    rows: list[dict[str, Any]],
    targets: dict[str, Any],
    event_means: dict[str, list[float]],
    flips: dict[str, Any],
) -> str:
    sections = []

    main_rows = []
    for model in SOURCE_MODELS:
        conditions = ("no_memory", "self_memory", "contramem")
        for condition in conditions:
            main_rows.append(
                (
                    f"{model} / {condition}",
                    pass_vector(
                        rows,
                        split="heldout",
                        model=model,
                        condition=condition,
                    ),
                    40,
                )
            )
    for condition in ("no_memory", "self_memory", "contramem"):
        source_passes = [
            sum(
                pass_count(
                    rows,
                    split="heldout",
                    model=model,
                    ability=ability,
                    condition=condition,
                )
                for model in SOURCE_MODELS
            )
            for ability in ABILITIES
        ]
        main_rows.append((f"Source macro / {condition}", source_passes, 120))
    for condition in ("no_memory", "contramem"):
        main_rows.append(
            (
                f"Qwen3.7 Plus / {condition}",
                pass_vector(
                    rows,
                    split="heldout",
                    model="Qwen3.7 Plus",
                    condition=condition,
                ),
                40,
            )
        )
    sections.append(markdown_rate_table("Main held-out results", main_rows, ABILITIES))

    reference_rows = []
    for model in ALL_MODELS:
        for condition in ("no_memory", "contramem"):
            reference_rows.append(
                (
                    f"{model} / {condition}",
                    pass_vector(
                        rows,
                        split="reference",
                        model=model,
                        condition=condition,
                    ),
                    40,
                )
            )
    for condition in ("no_memory", "contramem"):
        aggregate_passes = [
            sum(
                pass_count(
                    rows,
                    split="reference",
                    model=model,
                    ability=ability,
                    condition=condition,
                )
                for model in ALL_MODELS
            )
            for ability in ABILITIES
        ]
        reference_rows.append(
            (f"Aggregate / {condition}", aggregate_passes, 160)
        )
    sections.append(
        markdown_rate_table("Reference-split results", reference_rows, ABILITIES)
    )

    component_rows = [
        (
            condition,
            pass_vector(
                rows,
                split="heldout",
                model="GPT-5.5",
                condition=condition,
                abilities=SHORT_ABILITIES,
            ),
            40,
        )
        for condition in targets["component_passes"]
    ]
    sections.append(
        markdown_rate_table("Component study", component_rows, SHORT_ABILITIES)
    )

    prior_rows = [
        (
            condition,
            pass_vector(
                rows,
                split="heldout",
                model="GPT-5.5",
                condition=condition,
                abilities=SHORT_ABILITIES,
            ),
            40,
        )
        for condition in targets["prior_memory_passes"]
    ]
    sections.append(
        markdown_rate_table("Prior memory baselines", prior_rows, SHORT_ABILITIES)
    )

    curator_lines = [
        "## Curator ablation",
        "",
        "| Ability | Raw Cards | Curated Cards | Reduction | Raw Pass | Curated Pass |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    bank_counts = load_bank_counts()
    for ability in ("search", "ambiguity", "execution", "adaptability"):
        raw_cards = bank_counts[
            ("reflector_append_only", "GPT-5.5", ability, "skill")
        ]
        curated_cards = bank_counts[("contramem", "shared", ability, "skill")]
        raw_passes = pass_count(
            rows,
            split="heldout",
            model="GPT-5.5",
            ability=ability,
            condition="reflector_append_only",
        )
        curated_passes = pass_count(
            rows,
            split="heldout",
            model="GPT-5.5",
            ability=ability,
            condition="contramem",
        )
        reduction = 100.0 * (raw_cards - curated_cards) / raw_cards
        curator_lines.append(
            f"| {ability.title()} | {raw_cards} | {curated_cards} | "
            f"{format_one_decimal(reduction)}% | "
            f"{raw_passes}/40 | {curated_passes}/40 |"
        )
    sections.append("\n".join(curator_lines))

    event_lines = [
        "## Held-out agent events",
        "",
        "| Ability | Avg No | Avg CONTRAMEM | Delta |",
        "|---|---:|---:|---:|",
    ]
    for ability in (*ABILITIES, "macro"):
        no_memory, contramem = event_means[ability]
        event_lines.append(
            f"| {ability.title()} | {format_one_decimal(no_memory)} | "
            f"{format_one_decimal(contramem)} | "
            f"{format_one_decimal(contramem - no_memory, signed=True)} |"
        )
    sections.append("\n".join(event_lines))

    non_temporal = [
        row
        for row in rows
        if row["split"] == "heldout"
        and row["ability"] != "time"
        and row["model"] in ALL_MODELS
        and row["condition"] in {"no_memory", "contramem"}
    ]
    by_condition: dict[str, list[int]] = defaultdict(list)
    for row in non_temporal:
        by_condition[row["condition"]].append(row["agent_events"])
    no_mean = sum(by_condition["no_memory"]) / len(by_condition["no_memory"])
    memory_mean = sum(by_condition["contramem"]) / len(
        by_condition["contramem"]
    )
    reduction = 100.0 * (no_mean - memory_mean) / no_mean
    sections.append(
        "\n".join(
            [
                "## Paired statistics",
                "",
                f"- Failure to pass: {flips['failure_to_pass']}",
                f"- Pass to failure: {flips['pass_to_failure']}",
                "- McNemar chi-square: "
                f"{format_one_decimal(flips['mcnemar_chi_square'])}",
                f"- Exact two-sided p: {flips['exact_two_sided_p']:.3e}",
                f"- Non-temporal events: {no_mean:.4f} -> {memory_mean:.5f} "
                f"({format_one_decimal(reduction)}% reduction)",
            ]
        )
    )
    return "\n\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate all released values without printing tables",
    )
    args = parser.parse_args()

    rows = load_rows()
    targets = load_json(TARGETS_PATH)
    validate_structure(rows)
    validate_paper_targets(rows, targets)
    bank_counts = load_bank_counts()
    event_means, flips = validate_derived_statistics(rows, targets, bank_counts)

    if args.check_only:
        print(
            "PASS: released GAIA2 records reproduce the paper tables, "
            "paired statistics, event means, and memory-bank counts."
        )
    else:
        print(render_markdown(rows, targets, event_means, flips))


if __name__ == "__main__":
    main()
