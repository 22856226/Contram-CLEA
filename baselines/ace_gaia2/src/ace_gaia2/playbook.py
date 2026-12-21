from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


SECTION_HEADERS: dict[str, str] = {
    "strategies_and_hard_rules": "STRATEGIES AND HARD RULES",
    "apis_to_use_for_specific_information": "APIs TO USE FOR SPECIFIC INFORMATION",
    "useful_code_snippets_and_templates": "USEFUL CODE SNIPPETS AND TEMPLATES",
    "common_mistakes_and_correct_strategies": "COMMON MISTAKES AND CORRECT STRATEGIES",
    "problem_solving_heuristics_and_workflows": "PROBLEM-SOLVING HEURISTICS AND WORKFLOWS",
    "verification_checklist": "VERIFICATION CHECKLIST",
    "troubleshooting_and_pitfalls": "TROUBLESHOOTING AND PITFALLS",
    "others": "OTHERS",
}

SECTION_SLUGS: dict[str, str] = {
    "strategies_and_hard_rules": "shr",
    "apis_to_use_for_specific_information": "api",
    "useful_code_snippets_and_templates": "ucs",
    "common_mistakes_and_correct_strategies": "cmc",
    "problem_solving_heuristics_and_workflows": "psw",
    "verification_checklist": "ver",
    "troubleshooting_and_pitfalls": "trb",
    "others": "misc",
}

BULLET_RE = re.compile(r"^\[([a-z]+-\d{5})\]\s+(.+)$")


@dataclass(frozen=True)
class Bullet:
    bullet_id: str
    content: str
    section: str


def normalize_section(value: str) -> str:
    return value.strip().lower().replace(" ", "_").replace("&", "and").rstrip(":")


def parse_bullets(playbook: str) -> list[Bullet]:
    current_section = "others"
    bullets: list[Bullet] = []
    for line in playbook.splitlines():
        if line.startswith("## "):
            header = line[3:].strip()
            matches = [key for key, value in SECTION_HEADERS.items() if value == header]
            current_section = matches[0] if matches else "others"
            continue
        match = BULLET_RE.match(line.strip())
        if match:
            bullets.append(Bullet(match.group(1), match.group(2).strip(), current_section))
    return bullets


def next_global_id(playbook: str) -> int:
    highest = 0
    for bullet in parse_bullets(playbook):
        try:
            highest = max(highest, int(bullet.bullet_id.rsplit("-", 1)[1]))
        except (IndexError, ValueError):
            continue
    return highest + 1


def validate_reflection(value: Any) -> dict[str, str]:
    required = (
        "reasoning",
        "error_identification",
        "root_cause_analysis",
        "correct_approach",
        "key_insight",
    )
    if not isinstance(value, dict):
        raise ValueError("Reflector output must be a JSON object")
    extras = set(value) - set(required)
    missing = set(required) - set(value)
    if extras or missing:
        raise ValueError(f"Reflector fields mismatch; missing={sorted(missing)}, extra={sorted(extras)}")
    output: dict[str, str] = {}
    for key in required:
        text = str(value.get(key) or "").strip()
        if not text:
            raise ValueError(f"Reflector field {key!r} is empty")
        output[key] = text
    return output


def validate_curator_output(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("Curator output must be a JSON object")
    if set(value) != {"reasoning", "operations"}:
        raise ValueError("Curator output must contain exactly reasoning and operations")
    reasoning = str(value.get("reasoning") or "").strip()
    operations = value.get("operations")
    if not reasoning:
        raise ValueError("Curator reasoning is empty")
    if not isinstance(operations, list):
        raise ValueError("Curator operations must be a list")
    clean_operations: list[dict[str, str]] = []
    for index, operation in enumerate(operations):
        if not isinstance(operation, dict) or set(operation) != {"type", "section", "content"}:
            raise ValueError(f"Curator operation {index} has an invalid schema")
        if operation.get("type") != "ADD":
            raise ValueError(f"Curator operation {index}: only ADD is supported")
        section = normalize_section(str(operation.get("section") or ""))
        if section not in SECTION_HEADERS:
            raise ValueError(f"Curator operation {index}: unknown section {section!r}")
        content = str(operation.get("content") or "").strip()
        if not content:
            raise ValueError(f"Curator operation {index}: content is empty")
        clean_operations.append({"type": "ADD", "section": section, "content": content})
    return {"reasoning": reasoning, "operations": clean_operations}


def _insert_under_section(playbook: str, section: str, bullet_text: str) -> str:
    header = "## " + SECTION_HEADERS[section]
    lines = playbook.rstrip().splitlines()
    try:
        start = lines.index(header)
    except ValueError as exc:
        raise ValueError(f"playbook is missing section header {header!r}") from exc
    insertion = len(lines)
    for index in range(start + 1, len(lines)):
        if lines[index].startswith("## "):
            insertion = index
            break
    while insertion > start + 1 and not lines[insertion - 1].strip():
        insertion -= 1
    addition = bullet_text.splitlines()
    lines[insertion:insertion] = addition
    return "\n".join(lines).rstrip() + "\n"


def apply_curator_operations(
    playbook: str,
    operations: list[dict[str, str]],
    starting_id: int | None = None,
) -> tuple[str, list[dict[str, str]], int]:
    next_id = starting_id if starting_id is not None else next_global_id(playbook)
    applied: list[dict[str, str]] = []
    updated = playbook
    for operation in operations:
        section = normalize_section(operation["section"])
        if section not in SECTION_HEADERS:
            raise ValueError(f"unknown ACE playbook section: {section}")
        content = operation["content"].strip()
        bullet_id = f"{SECTION_SLUGS[section]}-{next_id:05d}"
        next_id += 1
        updated = _insert_under_section(updated, section, f"[{bullet_id}] {content}")
        applied.append(
            {
                "type": "ADD",
                "section": section,
                "content": content,
                "bullet_id": bullet_id,
            }
        )
    return updated, applied, next_id
