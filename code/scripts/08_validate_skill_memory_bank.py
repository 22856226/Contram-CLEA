#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from function_memory_utils import read_jsonl, write_json, write_jsonl
from skill_memory_utils import (
    graph_validation_errors,
    meta_validation_errors,
    reciprocal_requires_cycle_warnings,
    related_functions_from_packet,
    runtime_card_validation_errors,
    runtime_card_validation_warnings,
)


VALID_RUNTIME_POLICY_VALUES = {"default_retrieval", "exact_match_only", "state_triggered_only", "review_only", "disabled"}
VALID_RISK_VALUES = {"low", "medium", "high"}
VALID_SPECIFICITY_VALUES = {"narrow", "moderate", "broad"}
VALID_CONTRAST_VALUES = {
    "mixed_success_failure",
    "all_success_efficiency_gap",
    "self_recovery",
    "all_failed_diagnostic",
    "all_success_similar",
    "unknown",
}


def packet_schema_warnings(packet: dict) -> list[str]:
    warnings = []
    for traj_index, traj in enumerate(packet.get("trajectories") or []):
        for span_index, span in enumerate(traj.get("span_sequence") or []):
            for summary_index, summary in enumerate(span.get("result_summaries") or []):
                path = f"trajectory[{traj_index}].span[{span_index}].result_summary[{summary_index}]"
                if "collections" in summary or "scalars" in summary:
                    warnings.append(f"{path} uses old collections/scalars result-summary schema")
                schema = summary.get("result_schema") if isinstance(summary.get("result_schema"), dict) else {}
                if not schema and (summary.get("kind") != "unknown" or summary.get("summary")):
                    warnings.append(f"{path} missing result_schema")
                for coll in schema.get("record_collections") or []:
                    if not isinstance(coll, dict):
                        continue
                    fields = coll.get("fields") or []
                    coll_path = str(coll.get("path") or "")
                    if fields == []:
                        warnings.append(f"{path} has empty-field record_collection")
                    if "$[]." in coll_path or coll_path.count("[]") > 1:
                        warnings.append(f"{path} has nested record_collection path")
                    if coll_path.strip("$.[]").lower() in {"range", "total", "count", "status"}:
                        warnings.append(f"{path} has metadata-like record_collection path")
    return warnings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill-bank", required=True)
    ap.add_argument("--skill-meta")
    ap.add_argument("--skill-graph")
    ap.add_argument("--skill-graph-active")
    ap.add_argument("--skill-graph-warnings")
    ap.add_argument("--function-bank")
    ap.add_argument("--task-packets")
    ap.add_argument("--runtime-view")
    ap.add_argument("--runtime-view-includes-candidate", action="store_true")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    bank = read_jsonl(Path(args.skill_bank))
    meta = read_jsonl(Path(args.skill_meta)) if args.skill_meta else []
    graph = read_jsonl(Path(args.skill_graph)) if args.skill_graph else []
    active_graph = read_jsonl(Path(args.skill_graph_active)) if args.skill_graph_active else []
    graph_warnings = read_jsonl(Path(args.skill_graph_warnings)) if args.skill_graph_warnings else []
    runtime_view = read_jsonl(Path(args.runtime_view)) if args.runtime_view else []
    function_bank = read_jsonl(Path(args.function_bank)) if args.function_bank else []
    valid_functions = {str(card.get("tool")) for card in function_bank if card.get("tool")} if function_bank else None
    task_packets = []
    if args.task_packets:
        task_packets = read_jsonl(Path(args.task_packets))
        valid_functions = valid_functions or set()
        for packet in task_packets:
            valid_functions.update(related_functions_from_packet(packet))

    errors = []
    warnings = []
    seen_titles = {}
    valid_skill_ids = {str(card.get("card_id")) for card in bank if card.get("card_id")}
    meta_by_id = {str(row.get("card_id")): row for row in meta if row.get("card_id")}
    bank_by_id = {str(card.get("card_id")): card for card in bank if card.get("card_id")}
    for idx, card in enumerate(bank, start=1):
        card_id = str(card.get("card_id") or "")
        for err in runtime_card_validation_errors(card, valid_functions=valid_functions, valid_skill_ids=valid_skill_ids):
            errors.append({"line": idx, "card_id": card.get("card_id"), "error": err})
        for warning in runtime_card_validation_warnings(card, meta_by_id.get(card_id), valid_functions=valid_functions):
            warnings.append({"line": idx, "card_id": card_id, "warning": warning})
        title_key = str(card.get("title") or "").strip().lower()
        if title_key:
            if title_key in seen_titles:
                warnings.append({"line": idx, "card_id": card.get("card_id"), "warning": f"duplicate-ish title with line {seen_titles[title_key]}"})
            seen_titles[title_key] = idx
        vague = " ".join(str(x) for x in (card.get("do") or card.get("success_patterns") or card.get("guidance") or [])).strip().lower()
        if vague in {"be careful", "verify information", "check carefully"}:
            warnings.append({"line": idx, "card_id": card.get("card_id"), "warning": "vague guidance"})
        if (
            card.get("status") == "active"
            and meta_by_id.get(card_id, {}).get("support_level") == "single"
            and card.get("runtime_policy") == "default_retrieval"
        ):
            warnings.append({"line": idx, "card_id": card_id, "warning": "single-source active card uses default_retrieval"})

    for idx, row in enumerate(meta, start=1):
        card_id = str(row.get("card_id") or "")
        if card_id not in valid_skill_ids:
            errors.append({"line": idx, "card_id": card_id, "section": "skill_memory_meta", "error": "meta row references unknown card_id"})
        for err in meta_validation_errors(row, bank_by_id.get(card_id)):
            errors.append({"line": idx, "card_id": card_id, "section": "skill_memory_meta", "error": err})

    for idx, edge in enumerate(graph, start=1):
        for err in graph_validation_errors(edge, valid_skill_ids, bank_by_id):
            errors.append({"line": idx, "edge_id": edge.get("edge_id"), "section": "skill_graph", "error": err})
    for idx, edge in enumerate(active_graph, start=1):
        for err in graph_validation_errors(edge, valid_skill_ids, bank_by_id, active_only=True):
            errors.append({"line": idx, "edge_id": edge.get("edge_id"), "section": "skill_graph_active", "error": err})
    for warning in reciprocal_requires_cycle_warnings(active_graph):
        warnings.append({"section": "skill_graph_active", "warning": warning})
    for idx, warning_row in enumerate(graph_warnings, start=1):
        warnings.append({"line": idx, "section": "skill_graph", "warning": warning_row})

    for idx, packet in enumerate(task_packets, start=1):
        for warning in packet_schema_warnings(packet):
            warnings.append({"line": idx, "packet_id": packet.get("packet_id"), "section": "task_contrast_packets", "warning": warning})

    runtime_ids = {str(row.get("card_id")) for row in runtime_view if row.get("card_id")}
    for idx, row in enumerate(runtime_view, start=1):
        card_id = str(row.get("card_id") or "")
        if card_id not in valid_skill_ids:
            errors.append({"line": idx, "card_id": card_id, "section": "runtime_view", "error": "runtime card references unknown card_id"})
        for err in runtime_card_validation_errors(row, valid_functions=valid_functions, valid_skill_ids=valid_skill_ids):
            errors.append({"line": idx, "card_id": card_id, "section": "runtime_view", "error": err})
    if args.runtime_view and not runtime_ids:
        warnings.append({"section": "runtime_view", "warning": "runtime view is empty"})

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "validation_errors.jsonl", errors)
    write_jsonl(out / "validation_warnings.jsonl", warnings)
    summary = {
        "cards": len(bank),
        "error_count": len(errors),
        "warning_count": len(warnings),
        "active_count": sum(1 for c in bank if c.get("status") == "active"),
        "candidate_count": sum(1 for c in bank if c.get("status") == "candidate"),
        "needs_review_count": sum(1 for c in bank if c.get("status") == "needs_review"),
        "deprecated_count": sum(1 for c in bank if c.get("status") == "deprecated"),
        "meta_rows": len(meta),
        "graph_edges": len(graph),
        "active_graph_edges": len(active_graph),
        "graph_warnings": len(graph_warnings),
        "runtime_view_cards": len(runtime_view),
        "runtime_view_includes_candidate": bool(args.runtime_view_includes_candidate),
    }
    write_json(out / "validation_summary.json", summary)
    report = [
        "# Skill Memory Validation",
        "",
        f"- Cards: {summary['cards']}",
        f"- Errors: {summary['error_count']}",
        f"- Warnings: {summary['warning_count']}",
        f"- Active: {summary['active_count']}",
        f"- Candidate: {summary['candidate_count']}",
        f"- Needs review: {summary['needs_review_count']}",
        f"- Deprecated: {summary['deprecated_count']}",
        f"- Meta rows: {summary['meta_rows']}",
        f"- Skill graph edges: {summary['graph_edges']}",
        f"- Active skill graph edges: {summary['active_graph_edges']}",
        f"- Skill graph warnings: {summary['graph_warnings']}",
        f"- Runtime view cards: {summary['runtime_view_cards']}",
        f"- Candidate cards included in runtime view: {'yes' if args.runtime_view_includes_candidate else 'no'}",
    ]
    (out / "validation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
