from __future__ import annotations

import re
from collections import Counter
from typing import Any

from .io import estimated_tokens
from .playbook import SECTION_HEADERS, parse_bullets


FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("scenario_id", re.compile(r"scenario_universe_", re.IGNORECASE)),
    ("raw_oracle_reference", re.compile(r"OracleEvent|oracle[_ -]?(event|answer|write)", re.IGNORECASE)),
    ("source_model_name", re.compile(r"GPT-?5\.5|Claude(?: Sonnet)?|DeepSeek", re.IGNORECASE)),
    ("local_absolute_path", re.compile(r"/(?:Users|home|var|tmp)/[^\s]+")),
    ("uuid", re.compile(r"\b[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}\b", re.IGNORECASE)),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("raw_judge_prose", re.compile(r"Cannot match .*user_message_checker|raw judge", re.IGNORECASE)),
)


def validate_playbook(playbook: str, token_budget: int = 80000) -> dict[str, Any]:
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    for header in SECTION_HEADERS.values():
        if f"## {header}" not in playbook:
            errors.append({"kind": "missing_section", "value": header})
    bullets = parse_bullets(playbook)
    ids = [bullet.bullet_id for bullet in bullets]
    contents = [" ".join(bullet.content.lower().split()) for bullet in bullets]
    for bullet_id, count in Counter(ids).items():
        if count > 1:
            errors.append({"kind": "duplicate_bullet_id", "value": bullet_id, "count": count})
    for content, count in Counter(contents).items():
        if content and count > 1:
            warnings.append({"kind": "exact_duplicate_content", "value": content[:200], "count": count})
    for bullet in bullets:
        for name, pattern in FORBIDDEN_PATTERNS:
            if pattern.search(bullet.content):
                errors.append({"kind": name, "bullet_id": bullet.bullet_id})
        if re.search(r"\b20\d{2}-\d{2}-\d{2}\b", bullet.content):
            warnings.append({"kind": "exact_date_review", "bullet_id": bullet.bullet_id})
        if len(bullet.content) > 1600:
            warnings.append({"kind": "very_long_bullet", "bullet_id": bullet.bullet_id, "characters": len(bullet.content)})
    token_estimate = estimated_tokens(playbook)
    if token_estimate > token_budget:
        errors.append(
            {
                "kind": "playbook_token_budget_exceeded",
                "estimated_tokens": token_estimate,
                "budget": token_budget,
            }
        )
    return {
        "valid": not errors,
        "bullet_count": len(bullets),
        "estimated_tokens": token_estimate,
        "token_budget": token_budget,
        "errors": errors,
        "warnings": warnings,
        "section_counts": dict(Counter(bullet.section for bullet in bullets)),
    }
