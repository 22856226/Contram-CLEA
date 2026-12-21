#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_@.+-]+|[0-9]+|[\u4e00-\u9fff]+")
STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "this",
    "that",
    "from",
    "into",
    "then",
    "than",
    "them",
    "they",
    "their",
    "there",
    "where",
    "when",
    "what",
    "which",
    "have",
    "has",
    "had",
    "please",
    "tell",
    "answer",
    "only",
    "send",
    "user",
    "task",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def tokenize(text: Any) -> list[str]:
    low = json.dumps(text, ensure_ascii=False, default=str).lower().replace("-", "_")
    return [tok for tok in TOKEN_RE.findall(low) if len(tok) > 2 and tok not in STOPWORDS]


def bm25_scores(query: str, docs: list[str]) -> list[float]:
    query_terms = tokenize(query)
    doc_terms = [tokenize(doc) for doc in docs]
    if not query_terms or not doc_terms:
        return [0.0 for _ in docs]
    avgdl = sum(len(tokens) for tokens in doc_terms) / max(1, len(doc_terms))
    df: Counter[str] = Counter()
    for tokens in doc_terms:
        df.update(set(tokens))
    n_docs = len(docs)
    scores: list[float] = []
    k1 = 1.5
    b = 0.75
    for tokens in doc_terms:
        tf = Counter(tokens)
        dl = max(1, len(tokens))
        score = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if not freq:
                continue
            idf = math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            score += idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * dl / max(avgdl, 1e-9)))
        scores.append(score)
    return scores


def compact(text: Any, limit: int = 260) -> str:
    out = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(out) <= limit:
        return out
    return out[: max(0, limit - 18)].rstrip() + " ...[truncated]"


def retrieve(query: str, bank: list[dict[str, Any]], *, exclude_scenario_hash: str | None, top_k: int) -> list[dict[str, Any]]:
    docs = [str(row.get("retrieval_text") or row.get("prior_task") or "") for row in bank]
    scores = bm25_scores(query, docs)
    candidates = []
    for row, score in zip(bank, scores):
        if exclude_scenario_hash and str(row.get("source_scenario_hash") or "") == exclude_scenario_hash:
            continue
        candidates.append({"score": score, "row": row})
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[:top_k]


def tool_path_preview(row: dict[str, Any], limit: int = 10) -> str:
    parts: list[str] = []
    for trajectory in row.get("trajectories") or []:
        tools = trajectory.get("tool_path") or []
        if tools:
            parts.append(" -> ".join(str(tool) for tool in tools[:limit]))
    return " | ".join(parts[:3])


def build_markdown(previews: list[dict[str, Any]]) -> str:
    lines = [
        "# Raw Compact Trajectory Retrieval Preview",
        "",
        "This preview uses current reference tasks as queries and excludes the same source scenario.",
        "",
    ]
    for idx, preview in enumerate(previews, start=1):
        lines.append(f"## Query {idx}")
        lines.append("")
        lines.append(f"Task: {compact(preview.get('query_task'), 500)}")
        lines.append("")
        for rank, item in enumerate(preview.get("retrieved") or [], start=1):
            row = item.get("row") or {}
            lines.append(f"{rank}. score={item.get('score'):.3f}")
            lines.append(f"   Prior task: {compact(row.get('prior_task'), 420)}")
            lines.append(f"   Outcomes: {', '.join(str(t.get('outcome')) for t in row.get('trajectories') or [])}")
            lines.append(f"   Tool path preview: {compact(tool_path_preview(row), 420)}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview raw compact trajectory retrieval.")
    parser.add_argument("--bank", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--output-md", required=True)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--sample", type=int, default=12)
    args = parser.parse_args()

    bank = read_jsonl(Path(args.bank))
    previews = []
    for row in bank[: args.sample]:
        query = str(row.get("prior_task") or "")
        retrieved = retrieve(
            query,
            bank,
            exclude_scenario_hash=str(row.get("source_scenario_hash") or ""),
            top_k=args.top_k,
        )
        previews.append(
            {
                "query_row_id": row.get("row_id"),
                "query_scenario_hash": row.get("source_scenario_hash"),
                "query_task": query,
                "retrieved": [
                    {
                        "score": round(float(item.get("score") or 0.0), 4),
                        "row_id": (item.get("row") or {}).get("row_id"),
                        "source_scenario_hash": (item.get("row") or {}).get("source_scenario_hash"),
                        "prior_task": (item.get("row") or {}).get("prior_task"),
                        "outcomes": [t.get("outcome") for t in ((item.get("row") or {}).get("trajectories") or [])],
                        "tool_path_preview": tool_path_preview(item.get("row") or {}),
                        "row": item.get("row"),
                    }
                    for item in retrieved
                ],
            }
        )
    write_jsonl(Path(args.output_jsonl), previews)
    Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_md).write_text(build_markdown(previews), encoding="utf-8")
    print(json.dumps({"bank": args.bank, "preview_count": len(previews), "output_jsonl": args.output_jsonl, "output_md": args.output_md}, indent=2))


if __name__ == "__main__":
    main()
