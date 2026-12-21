#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from function_memory_utils import read_jsonl, write_json, write_jsonl


DEFAULT_OUT_ROOT = "retrieval_runs/deterministic_runtime_memory"


def load_retriever_module() -> Any:
    path = Path(__file__).with_name("10_runtime_memory_retriever.py")
    spec = importlib.util.spec_from_file_location("runtime_memory_retriever", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import retriever module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compact(value: Any, limit: int = 280) -> str:
    text = " ".join(str(value or "").split())
    return text[:limit]


def tool_family(tool: str) -> str:
    return str(tool).split(".", 1)[0] if "." in str(tool) else str(tool)


def card_families(card: dict[str, Any]) -> set[str]:
    index = card.get("_retrieval_index") if isinstance(card.get("_retrieval_index"), dict) else {}
    indexed = {str(x) for x in (index.get("function_families") or []) if str(x)}
    indexed.update(str(x) for x in (index.get("apps") or []) if str(x))
    if indexed:
        return indexed
    families = {str(x) for x in card.get("prerequisite_function_families") or []}
    for key in ("example_functions", "direct_write_functions"):
        for tool in card.get(key) or []:
            families.add(tool_family(str(tool)))
    return {fam for fam in families if fam}


def packet_success_trajectories(packet: dict[str, Any]) -> list[dict[str, Any]]:
    return [tr for tr in packet.get("trajectories") or [] if tr.get("outcome") == "pass"]


def packet_families(packet: dict[str, Any], *, successful_only: bool = True) -> set[str]:
    trajectories = packet_success_trajectories(packet) if successful_only else packet.get("trajectories") or []
    families: set[str] = set()
    for tr in trajectories:
        for span in tr.get("span_sequence") or []:
            if span.get("tool_family"):
                families.add(str(span["tool_family"]))
            for tool in span.get("tools") or []:
                families.add(tool_family(str(tool)))
    return families


def packet_write_tools(packet: dict[str, Any], *, successful_only: bool = True) -> list[str]:
    trajectories = packet_success_trajectories(packet) if successful_only else packet.get("trajectories") or []
    tools: list[str] = []
    for tr in trajectories:
        for span in tr.get("span_sequence") or []:
            if not span.get("write_or_side_effect"):
                continue
            for tool in span.get("tools") or []:
                if tool not in tools:
                    tools.append(str(tool))
    return tools


def packet_tools(packet: dict[str, Any]) -> list[str]:
    tools: list[str] = []
    for tr in packet.get("trajectories") or []:
        for span in tr.get("span_sequence") or []:
            for tool in span.get("tools") or []:
                if tool not in tools:
                    tools.append(str(tool))
    return tools


def first_state_probe(packet: dict[str, Any]) -> dict[str, Any] | None:
    for tr in packet.get("trajectories") or []:
        for span in tr.get("span_sequence") or []:
            tool = (span.get("tools") or [None])[0]
            for summary in span.get("result_summaries") or []:
                status = summary.get("status")
                if status == "empty_collection":
                    return {"kind": "empty_result", "tool": tool, "observation": []}
                if status == "empty_dict":
                    return {"kind": "empty_result", "tool": tool, "observation": {}}
            if int(span.get("call_count") or 0) >= 3 and tool:
                history = [{"tool": tool, "args": {}} for _ in range(2)]
                return {"kind": "repeated_equivalent_call", "tool": tool, "observation": {"status": "ok"}, "history": history}
    writes = packet_write_tools(packet, successful_only=False)
    if writes:
        return {
            "kind": "write_intent_detected",
            "tool": None,
            "observation": {"status": "ready"},
            "proposed_tool": writes[0],
            "proposed_args": {"target_id": "<ID>"},
        }
    return None


def relevance_row(packet: dict[str, Any], task_result: dict[str, Any], pre_result: dict[str, Any], state_result: dict[str, Any] | None) -> dict[str, Any]:
    expected_families = packet_families(packet, successful_only=True) or packet_families(packet, successful_only=False)
    selected_skill_families: set[str] = set()
    for card in task_result.get("skills") or []:
        selected_skill_families |= card_families(card)
    family_overlap = sorted(selected_skill_families & expected_families)
    skill_ids = [card.get("card_id") for card in task_result.get("skills") or []]
    function_tools = [card.get("tool") for card in pre_result.get("functions") or [] if card]
    state_skill_ids = [card.get("card_id") for card in (state_result or {}).get("skills") or []]
    return {
        "packet_id": packet.get("packet_id"),
        "scenario_hash": packet.get("source_scenario_hash"),
        "task": compact(packet.get("task_for_learning"), 500),
        "expected_success_families": sorted(expected_families),
        "task_start_skill_ids": skill_ids,
        "task_start_skill_titles": [card.get("title") for card in task_result.get("skills") or []],
        "task_start_flags": task_result.get("flags") or [],
        "task_start_family_overlap": family_overlap,
        "task_start_has_family_overlap": bool(family_overlap),
        "pre_tool_functions": function_tools,
        "pre_tool_skill_ids": [card.get("card_id") for card in pre_result.get("skills") or []],
        "state_skill_ids": state_skill_ids,
        "task_start_selected_diagnostics": task_result.get("selected_diagnostics") or [],
        "pre_tool_selected_diagnostics": pre_result.get("selected_diagnostics") or [],
        "state_selected_diagnostics": (state_result or {}).get("selected_diagnostics") or [],
        "state_flags": (state_result or {}).get("flags") or [],
        "rendered_task_start": task_result.get("rendered_text") or "",
        "rendered_pre_tool": pre_result.get("rendered_text") or "",
        "rendered_state": (state_result or {}).get("rendered_text") or "",
    }


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Runtime Memory Retrieval Preview",
        "",
        f"- packets: {summary['packet_count']}",
        f"- task_start_nonempty: {summary['task_start_nonempty']}",
        f"- task_start_family_overlap_rate: {summary['task_start_family_overlap_rate']:.2f}",
        f"- pre_tool_exact_function_hits: {summary['pre_tool_exact_function_hits']}",
        f"- state_triggered_nonempty: {summary['state_triggered_nonempty']}",
        f"- validation_passed: {summary.get('validation_passed', 0)}/{summary.get('validation_case_count', 0)}",
        "",
        "## Source Paths",
        "",
    ]
    for key, value in (summary.get("source_paths") or {}).items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Validation Failures",
            "",
            ", ".join(summary.get("validation_failed") or []) or "none",
            "",
        ]
    )
    lines.extend(
        [
        "## Per Task",
        "",
        ]
    )
    for row in rows:
        lines.extend(
            [
                f"### {row['scenario_hash']}",
                "",
                f"Task: {row['task']}",
                "",
                f"Expected families: {', '.join(row['expected_success_families']) or 'unknown'}",
                f"Task-start skills: {', '.join(row['task_start_skill_titles']) or 'none'}",
                f"Family overlap: {', '.join(row['task_start_family_overlap']) or 'none'}",
                f"Pre-tool function cards: {', '.join(str(x) for x in row['pre_tool_functions']) or 'none'}",
                f"Pre-tool selected skills: {', '.join(row['pre_tool_skill_ids']) or 'none'}",
                f"State probe tool: {row.get('state_probe_tool') or 'none'}",
                f"State flags: {', '.join(row['state_flags']) or 'none'}",
                f"State selected skills: {', '.join(row['state_skill_ids']) or 'none'}",
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validation_cases(retriever: Any, module: Any) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def add_case(name: str, passed: bool, result: dict[str, Any], note: str) -> None:
        cases.append(
            {
                "name": name,
                "passed": passed,
                "note": note,
                "skills": [card.get("title") for card in result.get("skills") or []],
                "skill_ids": [card.get("card_id") for card in result.get("skills") or []],
                "functions": [card.get("tool") for card in result.get("functions") or [] if card],
                "flags": result.get("flags") or [],
                "rendered_text": result.get("rendered_text") or "",
                "selected_diagnostics": result.get("selected_diagnostics") or [],
            }
        )

    result = retriever.retrieve_pre_tool_call(
        "SandboxLocalFileSystem.mv",
        {"src": "/tmp/a", "dst": "/tmp/b"},
        task_text="Move holiday pictures into a new folder, then create a Messages group chat.",
    )
    add_case(
        "SandboxLocalFileSystem.mv_no_recipient_skill",
        not result.get("skills"),
        result,
        "File move should use exact function card only; recipient/channel skills are not relevant to the current tool.",
    )

    result = retriever.retrieve_state_triggered(
        observation=[],
        tool="Shopping.list_cart",
        task_text="Order picnic supplies from shopping and send a message later.",
    )
    add_case(
        "Shopping.list_cart_empty_function_only",
        not result.get("skills") and any(card.get("tool") == "Shopping.list_cart" for card in result.get("functions") or []),
        result,
        "Unrelated empty shopping observation should not retrieve communication skills.",
    )

    result = retriever.retrieve_pre_tool_call(
        "EmailClientV2.delete_email",
        {"email_id": "<ID>", "folder_name": "INBOX"},
        task_text="Delete all emails I received in August.",
    )
    add_case(
        "EmailClientV2.delete_email_exact_function",
        any(card.get("tool") == "EmailClientV2.delete_email" for card in result.get("functions") or []),
        result,
        "Delete email should retrieve its exact function card; skill may be absent if no active delete-specific skill exists.",
    )

    result = retriever.retrieve_task_start(
        "Find the earliest upcoming day where I only have a single event that starts at 9 AM."
    )
    add_case(
        "Calendar_earliest_day_skill",
        any("Earliest day" in str(card.get("title")) for card in result.get("skills") or []),
        result,
        "Earliest-day calendar task should retrieve the exact-match earliest-day skill.",
    )

    flags = module.detect_state_flags(
        {"events": [{"event_id": "1"}, {"event_id": "2"}], "total": 2},
        tool="Calendar.get_calendar_events_from_to",
    )
    add_case(
        "Normal_multi_event_list_not_ambiguous",
        "ambiguous_lookup" not in flags,
        {"flags": sorted(flags), "skills": [], "functions": [], "rendered_text": ""},
        "Normal list/range event results should not be ambiguous by default.",
    )

    flags = module.detect_state_flags({"events": [], "total": 0}, tool="Calendar.get_calendar_events_from_to")
    add_case(
        "Empty_events_total_zero",
        "empty_result" in flags,
        {"flags": sorted(flags), "skills": [], "functions": [], "rendered_text": ""},
        "{events: [], total: 0} should trigger empty_result.",
    )

    return cases


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline preview/evaluation for deterministic runtime memory retrieval.")
    ap.add_argument("--packets", required=True)
    ap.add_argument("--output-dir")
    ap.add_argument("--max-packets", type=int)
    ap.add_argument("--iteration", default="iteration")
    ap.add_argument("--function-bank", required=True)
    ap.add_argument("--skill-bank", required=True)
    ap.add_argument("--skill-graph")
    ap.add_argument("--skip-validation-cases", action="store_true")
    args = ap.parse_args()

    module = load_retriever_module()
    output_dir = Path(args.output_dir or Path(DEFAULT_OUT_ROOT) / datetime.now().strftime("%Y%m%d_%H%M%S"))
    skill_graph_path = Path(args.skill_graph) if args.skill_graph else Path(module.DEFAULT_SKILL_GRAPH)
    if not skill_graph_path.exists() or not skill_graph_path.is_file():
        skill_graph_path = None
    retriever = module.RuntimeMemoryRetriever(
        function_bank_path=Path(args.function_bank),
        skill_bank_path=Path(args.skill_bank),
        skill_graph_path=skill_graph_path,
    )
    source_paths = {
        "function_bank": str(Path(args.function_bank)),
        "skill_bank": str(Path(args.skill_bank)),
        "skill_graph": str(skill_graph_path) if skill_graph_path else "",
        "packets": str(Path(args.packets)),
    }
    packets = read_jsonl(Path(args.packets))
    if args.max_packets:
        packets = packets[: args.max_packets]

    rows: list[dict[str, Any]] = []
    for packet in packets:
        task = str(packet.get("task_for_learning") or "")
        task_result = retriever.retrieve_task_start(task)
        exact_tools = [tool for tool in packet_tools(packet) if tool in retriever.function_by_tool]
        write_tools = packet_write_tools(packet, successful_only=True) or packet_write_tools(packet, successful_only=False)
        probe_tool = exact_tools[0] if exact_tools else (write_tools[0] if write_tools else (packet_tools(packet) or [""])[0])
        pre_result = retriever.retrieve_pre_tool_call(probe_tool, {}, task_text=task) if probe_tool else {"skills": [], "functions": [], "rendered_text": ""}
        state_probe = first_state_probe(packet)
        state_result = None
        if state_probe:
            state_result = retriever.retrieve_state_triggered(
                observation=state_probe.get("observation"),
                tool=state_probe.get("tool"),
                task_text=task,
                history=state_probe.get("history") or [],
                proposed_tool=state_probe.get("proposed_tool"),
                proposed_args=state_probe.get("proposed_args") or {},
            )
        row = relevance_row(packet, task_result, pre_result, state_result)
        row["pre_tool_probe_tool"] = probe_tool
        row["state_probe_kind"] = state_probe.get("kind") if state_probe else None
        row["state_probe_tool"] = state_probe.get("tool") if state_probe else None
        rows.append(row)

    packet_count = len(rows)
    summary = {
        "packet_count": packet_count,
        "task_start_nonempty": sum(bool(row["task_start_skill_ids"]) for row in rows),
        "task_start_family_overlap": sum(bool(row["task_start_family_overlap"]) for row in rows),
        "task_start_family_overlap_rate": sum(bool(row["task_start_family_overlap"]) for row in rows) / max(1, packet_count),
        "pre_tool_exact_function_hits": sum(bool(row["pre_tool_functions"]) for row in rows),
        "state_triggered_nonempty": sum(bool(row["state_skill_ids"]) for row in rows),
        "task_start_skill_counter": Counter(skill_id for row in rows for skill_id in row["task_start_skill_ids"]),
        "state_skill_counter": Counter(skill_id for row in rows for skill_id in row["state_skill_ids"]),
        "source_paths": source_paths,
    }
    cases = [] if args.skip_validation_cases else validation_cases(retriever, module)
    summary["validation_case_count"] = len(cases)
    summary["validation_passed"] = sum(bool(case["passed"]) for case in cases)
    summary["validation_failed"] = [case["name"] for case in cases if not case["passed"]]
    summary = json.loads(json.dumps(summary, ensure_ascii=False, default=dict))
    write_jsonl(output_dir / f"{args.iteration}_preview.jsonl", rows)
    write_jsonl(output_dir / f"{args.iteration}_validation_cases.jsonl", cases)
    write_json(output_dir / f"{args.iteration}_summary.json", summary)
    write_report(output_dir / f"{args.iteration}_report.md", summary, rows)
    print(json.dumps({"output_dir": str(output_dir), **summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
