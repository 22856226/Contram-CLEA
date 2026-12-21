from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Iterable

from .io import estimated_tokens, stable_hash


WORKFLOW_HEADING = re.compile(
    r"^(?:#{1,3}\s*)?Workflow\s+(\d+)\s*:\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d ()-]{7,}\d)(?!\w)")
UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b", re.IGNORECASE)
SCENARIO_ID = re.compile(r"\bscenario_[A-Za-z0-9_-]+\b", re.IGNORECASE)
EXACT_DATE = re.compile(r"\b20\d{2}[-/]\d{1,2}[-/]\d{1,2}\b")

PROHIBITED_PHRASES = (
    "verifier",
    "oracle",
    "failure_reason",
    "raw judge",
    "gpt-5.5",
    "claude sonnet",
    "deepseek",
    "function card",
    "skill card",
    "curator",
)


@dataclass(frozen=True)
class Workflow:
    number: int
    name: str
    text: str
    action_count: int


def strip_code_fence(text: str) -> str:
    value = text.strip()
    if not value.startswith("```"):
        return value + "\n"
    lines = value.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip() + "\n"


def parse_workflows(text: str) -> list[Workflow]:
    matches = list(WORKFLOW_HEADING.finditer(text))
    workflows: list[Workflow] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        block = text[match.start() : end].strip()
        workflows.append(
            Workflow(
                number=int(match.group(1)),
                name=match.group(2).strip(),
                text=block,
                action_count=len(re.findall(r"<action>", block, re.IGNORECASE)),
            )
        )
    return workflows


def drop_single_step_workflows(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Enforce AWM's explicit two-step minimum without another model sample."""
    matches = list(WORKFLOW_HEADING.finditer(text))
    if not matches:
        return text, []
    prefix = text[: matches[0].start()].strip()
    kept: list[str] = []
    dropped: list[dict[str, Any]] = []
    for workflow in parse_workflows(text):
        if workflow.action_count < 2:
            dropped.append(
                {
                    "number": workflow.number,
                    "name": workflow.name,
                    "action_count": workflow.action_count,
                    "reason": "violates_explicit_minimum_two_steps",
                }
            )
            continue
        new_number = len(kept) + 1
        block = WORKFLOW_HEADING.sub(
            f"Workflow {new_number}: {workflow.name}", workflow.text, count=1
        )
        kept.append(block.strip())
    parts = ([prefix] if prefix else []) + kept
    return "\n\n".join(parts).strip() + "\n", dropped


def validate_workflow_bank(
    text: str,
    *,
    canaries: Iterable[str] = (),
) -> dict[str, Any]:
    workflows = parse_workflows(text)
    errors: list[str] = []
    warnings: list[str] = []
    if not workflows:
        errors.append("no 'Workflow N: name' blocks were found")
    normalized_names: set[str] = set()
    expected_numbers = list(range(1, len(workflows) + 1))
    observed_numbers = [workflow.number for workflow in workflows]
    if observed_numbers and observed_numbers != expected_numbers:
        warnings.append(
            f"workflow numbering is non-contiguous: observed={observed_numbers}"
        )
    for workflow in workflows:
        normalized = re.sub(r"\W+", " ", workflow.name.lower()).strip()
        if normalized in normalized_names:
            errors.append(f"duplicate workflow name: {workflow.name}")
        normalized_names.add(normalized)
        if workflow.action_count < 2:
            errors.append(
                f"workflow {workflow.number} has {workflow.action_count} action blocks; expected at least 2"
            )

    low = text.lower()
    for phrase in PROHIBITED_PHRASES:
        if phrase in low:
            errors.append(f"prohibited baseline/leakage phrase found: {phrase}")
    for label, pattern in (
        ("email", EMAIL),
        ("phone", PHONE),
        ("uuid", UUID),
        ("scenario id", SCENARIO_ID),
        ("exact date", EXACT_DATE),
    ):
        if pattern.search(text):
            errors.append(f"possible source-specific {label} found")
    for canary in canaries:
        candidate = str(canary).strip()
        if candidate and candidate.lower() in low:
            errors.append(f"source canary leaked into workflow bank: {candidate[:40]}")

    return {
        "schema_version": "awm_gaia2_workflow_validation_v1",
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "workflow_count": len(workflows),
        "action_count": sum(workflow.action_count for workflow in workflows),
        "estimated_tokens": estimated_tokens(text),
        "sha256": stable_hash(text),
        "workflows": [asdict(workflow) for workflow in workflows],
    }
