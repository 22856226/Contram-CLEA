#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


TOKENISH_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def stable_hash(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def estimated_tokens(value: Any) -> int:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return len(TOKENISH_RE.findall(text))


def compact_text(value: Any, *, limit: int = 500) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 18)].rstrip() + " ...[truncated]"


def normalize_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def compact_value(value: Any, *, max_str: int = 180, max_items: int = 8, depth: int = 0) -> Any:
    if depth >= 3:
        if isinstance(value, (dict, list)):
            return "<NESTED_VALUE>"
        return compact_value(value, max_str=max_str, max_items=max_items, depth=depth + 1)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return compact_text(value, limit=max_str)
    if isinstance(value, list):
        return [compact_value(item, max_str=max_str, max_items=max_items, depth=depth + 1) for item in value[:max_items]]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key in sorted(value.keys(), key=str)[:max_items]:
            out[str(key)] = compact_value(value.get(key), max_str=max_str, max_items=max_items, depth=depth + 1)
        if len(value) > max_items:
            out["<TRUNCATED_KEYS>"] = len(value) - max_items
        return out
    return compact_text(value, limit=max_str)


def task_text(record: dict[str, Any]) -> str:
    task = record.get("task") if isinstance(record.get("task"), dict) else {}
    return (
        str(task.get("task_for_learning_text") or "")
        or str(task.get("resolved_user_request_for_llm") or "")
        or str(task.get("initial_user_message_for_llm") or "")
        or str(record.get("task_text") or "")
    )


def outcome(record: dict[str, Any]) -> str:
    evaluation = record.get("evaluation") if isinstance(record.get("evaluation"), dict) else {}
    derived = evaluation.get("derived") if isinstance(evaluation.get("derived"), dict) else {}
    if derived.get("outcome"):
        return str(derived.get("outcome"))
    success = evaluation.get("success")
    if success is True:
        return "pass"
    if success is False:
        return "fail"
    return "unknown"


def iter_agent_steps(record: dict[str, Any]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for turn in record.get("turns") or []:
        if not isinstance(turn, dict):
            continue
        for step in turn.get("steps") or []:
            if not isinstance(step, dict):
                continue
            if step.get("is_agent_observed_action") is False:
                continue
            if step.get("is_environment_event"):
                continue
            if step.get("tool"):
                steps.append(step)
    return steps


def args_pattern(step: dict[str, Any]) -> dict[str, Any]:
    args = step.get("args") if isinstance(step.get("args"), dict) else {}
    raw_pattern = args.get("grouping_canonical") or args.get("canonical") or args.get("deidentified") or args.get("for_llm") or {}
    if not isinstance(raw_pattern, dict):
        raw_pattern = {"value": raw_pattern}
    arg_keys = args.get("arg_keys")
    if not isinstance(arg_keys, list):
        arg_keys = sorted(str(key) for key in raw_pattern.keys())
    return {
        "arg_keys": [str(key) for key in arg_keys[:16]],
        "args_pattern": compact_value(raw_pattern, max_str=120, max_items=10),
    }


def result_status(result: Any) -> str:
    if not isinstance(result, dict):
        return "unknown"
    status = str(result.get("status") or "")
    if status:
        return status
    kind = result.get("kind")
    summary = str(result.get("summary") or "").lower()
    if "0 item" in summary or "empty" in summary:
        return "empty"
    if "error" in summary:
        return "error"
    return str(kind or "unknown")


def result_summary(step: dict[str, Any]) -> dict[str, Any]:
    result = step.get("result") if isinstance(step.get("result"), dict) else {}
    collections = result.get("collections") if isinstance(result.get("collections"), list) else []
    scalars = result.get("scalars") if isinstance(result.get("scalars"), list) else []
    returned_counts: list[Any] = []
    for collection in collections[:3]:
        if not isinstance(collection, dict):
            continue
        count = (
            collection.get("returned_count")
            if collection.get("returned_count") is not None
            else collection.get("records_total_in_event")
        )
        if count is not None:
            returned_counts.append(count)
    return {
        "status": result_status(result),
        "kind": result.get("kind"),
        "collection_count": len(collections),
        "returned_counts": returned_counts[:3],
        "scalar_count": len(scalars),
    }


def ordered_compact_spans(
    steps: list[dict[str, Any]],
    *,
    max_spans: int,
    max_args_per_span: int,
    max_results_per_span: int,
) -> tuple[list[dict[str, Any]], int]:
    groups: list[list[dict[str, Any]]] = []
    for step in steps:
        if groups and groups[-1][-1].get("tool") == step.get("tool") and bool(groups[-1][-1].get("is_write")) == bool(step.get("is_write")):
            groups[-1].append(step)
        else:
            groups.append([step])

    truncated_count = 0
    kept = groups
    if max_spans > 0 and len(groups) > max_spans:
        # Preserve both the initial search/verification phase and the final
        # write/finalization phase. The bank manifest records truncation.
        keep_head = max_spans // 2
        keep_tail = max_spans - keep_head
        kept = groups[:keep_head] + groups[-keep_tail:]
        truncated_count = len(groups) - len(kept)

    spans: list[dict[str, Any]] = []
    for index, group in enumerate(kept, start=1):
        tool = str(group[0].get("tool") or "")
        seen_args: set[str] = set()
        arg_patterns: list[dict[str, Any]] = []
        seen_results: set[str] = set()
        result_summaries: list[dict[str, Any]] = []
        statuses: Counter[str] = Counter()
        for step in group:
            arg = args_pattern(step)
            arg_key = json.dumps(arg, ensure_ascii=False, sort_keys=True, default=str)
            if arg_key not in seen_args and len(arg_patterns) < max_args_per_span:
                seen_args.add(arg_key)
                arg_patterns.append(arg)
            summary = result_summary(step)
            statuses[str(summary.get("status") or "unknown")] += 1
            summary_key = json.dumps(summary, ensure_ascii=False, sort_keys=True, default=str)
            if summary_key not in seen_results and len(result_summaries) < max_results_per_span:
                seen_results.add(summary_key)
                result_summaries.append(summary)
        spans.append(
            {
                "i": index,
                "tool": tool,
                "kind": "write" if group[0].get("is_write") else "read",
                "call_count": len(group),
                "args_patterns": arg_patterns,
                "result_status_counts": dict(statuses),
                "result_summaries": result_summaries,
            }
        )
    return spans, truncated_count


WRITE_CONTENT_KEYS = {
    "content",
    "message",
    "body",
    "subject",
    "title",
    "description",
    "location",
    "recipients",
    "cc",
    "attendees",
    "user_id",
    "conversation_id",
    "item_id",
    "quantity",
    "discount_code",
    "start_datetime",
    "end_datetime",
}


def write_summary(steps: list[dict[str, Any]]) -> dict[str, Any]:
    writes = [step for step in steps if step.get("is_write")]
    counts = Counter(str(step.get("tool") or "") for step in writes)
    items = []
    for index, step in enumerate(writes, start=1):
        args = step.get("args") if isinstance(step.get("args"), dict) else {}
        pattern = args.get("grouping_canonical") or args.get("canonical") or args.get("deidentified") or args.get("for_llm") or {}
        if not isinstance(pattern, dict):
            pattern = {}
        slots = {key: compact_value(pattern.get(key), max_str=160, max_items=6) for key in WRITE_CONTENT_KEYS if key in pattern}
        items.append(
            {
                "write_index": index,
                "tool": step.get("tool"),
                "arg_keys": sorted(str(k) for k in pattern.keys())[:16],
                "semantic_slots": slots,
            }
        )
    return {
        "write_tool_counts": dict(counts),
        "write_tool_order": [str(step.get("tool") or "") for step in writes],
        "write_details": items[:16],
    }


def final_response_type(steps: list[dict[str, Any]]) -> str:
    tools = [str(step.get("tool") or "") for step in steps]
    if any("AgentUserInterface.send_message_to_user" in tool for tool in tools):
        return "user_final_response"
    if any("send_" in tool or "reply_" in tool for tool in tools):
        return "outbound_message_or_email"
    if any(any(marker in tool for marker in (".delete_", ".add_", ".order_", ".cancel_", ".checkout", ".update_")) for tool in tools):
        return "side_effect_write"
    return "unknown"


def final_message(record: dict[str, Any]) -> str:
    evaluation = record.get("evaluation") if isinstance(record.get("evaluation"), dict) else {}
    return normalize_text(evaluation.get("agent_response_deidentified") or evaluation.get("agent_response_raw") or "")


def judge_feedback(record: dict[str, Any]) -> list[str]:
    evaluation = record.get("evaluation") if isinstance(record.get("evaluation"), dict) else {}
    values = evaluation.get("failure_reasons_deidentified") or evaluation.get("raw_failure_reasons") or []
    if isinstance(values, str):
        values = [values]
    if not values:
        daemon = evaluation.get("daemon_judgment") if isinstance(evaluation.get("daemon_judgment"), dict) else {}
        value = daemon.get("failure_reason_deidentified") or daemon.get("failure_reason_raw")
        values = [value] if value else []
    out = []
    for value in values:
        text = normalize_text(value)
        if text and text not in out:
            out.append(text)
    return out[:3]


def retrieval_text_for_row(row: dict[str, Any]) -> str:
    pieces = [row.get("prior_task")]
    for trajectory in row.get("trajectories") or []:
        pieces.append(str(trajectory.get("outcome") or ""))
        pieces.append(str(trajectory.get("final_response_type") or ""))
        pieces.extend(str(tool) for tool in trajectory.get("tool_path") or [])
        pieces.append(json.dumps(trajectory.get("write_summary") or {}, ensure_ascii=False, default=str))
        pieces.extend(str(x) for x in trajectory.get("judge_feedback") or [])
    return "\n".join(piece for piece in pieces if str(piece or "").strip())


def build_raw_compact_bank(
    records: list[dict[str, Any]],
    *,
    max_spans_per_trajectory: int,
    max_args_per_span: int,
    max_results_per_span: int,
    max_trajectories_per_task: int,
) -> list[dict[str, Any]]:
    by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        scenario_id = str(record.get("scenario_id") or "")
        if scenario_id:
            by_scenario[scenario_id].append(record)

    rows: list[dict[str, Any]] = []
    for scenario_id, group in sorted(by_scenario.items()):
        group = sorted(group, key=lambda r: str(r.get("model") or r.get("trajectory_id") or ""))
        trajectories = []
        for index, record in enumerate(group[:max_trajectories_per_task], start=1):
            steps = iter_agent_steps(record)
            spans, truncated = ordered_compact_spans(
                steps,
                max_spans=max_spans_per_trajectory,
                max_args_per_span=max_args_per_span,
                max_results_per_span=max_results_per_span,
            )
            trajectories.append(
                {
                    "trajectory_alias": f"trajectory_{index}",
                    "outcome": outcome(record),
                    "tool_call_count": len(steps),
                    "write_action_count": sum(1 for step in steps if step.get("is_write")),
                    "final_response_type": final_response_type(steps),
                    "agent_final_message": final_message(record),
                    "judge_feedback": judge_feedback(record),
                    "ordered_spans": spans,
                    "truncated_span_count": truncated,
                    "tool_path": [str(span.get("tool") or "") for span in spans],
                    "write_summary": write_summary(steps),
                }
            )
        row = {
            "raw_compact_schema_version": "raw_compact_trajectory_group_v1",
            "row_id": f"rawtask::{stable_hash(scenario_id)[:12]}",
            "ability": group[0].get("ability") or group[0].get("capability"),
            "source_scenario_hash": stable_hash(scenario_id)[:16],
            "source_scenario_id": scenario_id,
            "prior_task": task_text(group[0]),
            "trajectory_count": len(trajectories),
            "trajectories": trajectories,
        }
        row["retrieval_text"] = retrieval_text_for_row(row)
        row["estimated_tokens_full_row"] = estimated_tokens(row)
        rows.append(row)
    return rows


def build_quality_report(rows: list[dict[str, Any]], *, output_bank: Path) -> str:
    if not rows:
        return "# Raw Compact Trajectory Bank Quality Report\n\nNo rows built.\n"
    trajectory_counts = [len(row.get("trajectories") or []) for row in rows]
    row_tokens = [estimated_tokens(row) for row in rows]
    traj_tokens = [estimated_tokens(traj) for row in rows for traj in (row.get("trajectories") or [])]
    truncated = sum(int(traj.get("truncated_span_count") or 0) for row in rows for traj in (row.get("trajectories") or []))

    def pct(values: list[int], q: float) -> int:
        if not values:
            return 0
        values = sorted(values)
        return values[min(len(values) - 1, int(round((len(values) - 1) * q)))]

    lines = [
        "# Raw Compact Trajectory Bank Quality Report",
        "",
        f"Bank: `{output_bank}`",
        "",
        "## Counts",
        "",
        f"- task groups: {len(rows)}",
        f"- trajectories: {sum(trajectory_counts)}",
        f"- trajectories per group: min={min(trajectory_counts)}, median={pct(trajectory_counts, 0.5)}, max={max(trajectory_counts)}",
        f"- total truncated spans: {truncated}",
        "",
        "## Token-ish Size",
        "",
        f"- row tokens: median={pct(row_tokens, 0.5)}, p90={pct(row_tokens, 0.9)}, max={max(row_tokens)}",
        f"- single trajectory tokens: median={pct(traj_tokens, 0.5)}, p90={pct(traj_tokens, 0.9)}, max={max(traj_tokens)}",
        "- projected top-2 task groups with 3 trajectories each: roughly 2 * row median before render caps.",
        "",
        "## Design Checks",
        "",
        "- Keeps observed task text, pass/fail outcome, ordered compact tool spans, final response shape, write summary, and verifier feedback.",
        "- Runtime-facing result summaries keep only status/kind/count inventories, not raw collection fields or dynamic record keys.",
        "- Does not include cross-trajectory contrast, success/failure attribution, learned skill rules, function-card manuals, or curator output.",
        "- Source scenario hash is retained for same-scenario exclusion; raw scenario IDs are metadata and should not be rendered to the agent.",
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a raw compact trajectory retrieval bank from audit normalized trajectories.")
    parser.add_argument("--audit", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--quality-report")
    parser.add_argument("--max-spans-per-trajectory", type=int, default=999)
    parser.add_argument("--max-args-per-span", type=int, default=3)
    parser.add_argument("--max-results-per-span", type=int, default=2)
    parser.add_argument("--max-trajectories-per-task", type=int, default=3)
    args = parser.parse_args()

    audit_path = Path(args.audit)
    output_path = Path(args.output)
    records = read_jsonl(audit_path)
    rows = build_raw_compact_bank(
        records,
        max_spans_per_trajectory=args.max_spans_per_trajectory,
        max_args_per_span=args.max_args_per_span,
        max_results_per_span=args.max_results_per_span,
        max_trajectories_per_task=args.max_trajectories_per_task,
    )
    count = write_jsonl(output_path, rows)
    manifest = {
        "audit": str(audit_path),
        "output": str(output_path),
        "audit_trajectory_count": len(records),
        "raw_task_group_count": count,
        "raw_trajectory_count": sum(len(row.get("trajectories") or []) for row in rows),
        "max_spans_per_trajectory": args.max_spans_per_trajectory,
        "max_args_per_span": args.max_args_per_span,
        "max_results_per_span": args.max_results_per_span,
        "max_trajectories_per_task": args.max_trajectories_per_task,
        "estimated_tokens_total": sum(estimated_tokens(row) for row in rows),
        "estimated_tokens_max_row": max([estimated_tokens(row) for row in rows] or [0]),
    }
    if args.manifest:
        Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
        Path(args.manifest).write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.quality_report:
        Path(args.quality_report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.quality_report).write_text(build_quality_report(rows, output_bank=output_path), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
