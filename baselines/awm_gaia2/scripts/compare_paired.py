#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        scenario_id = str(row.get("scenario_id") or "")
        if not scenario_id or scenario_id in rows:
            raise ValueError(f"{path}:{line_number}: missing or duplicate scenario_id")
        rows[scenario_id] = row
    return rows


def _two_sided_exact_binomial(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired no-memory vs AWM comparison.")
    parser.add_argument("--no-memory", type=Path, required=True)
    parser.add_argument("--awm", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    baseline = _load(args.no_memory)
    awm = _load(args.awm)
    if set(baseline) != set(awm):
        raise ValueError("paired result files do not contain the same scenario IDs")
    pairs = [(bool(baseline[key].get("success")), bool(awm[key].get("success"))) for key in sorted(awm)]
    fail_to_pass = sum((not before) and after for before, after in pairs)
    pass_to_fail = sum(before and (not after) for before, after in pairs)
    n = len(pairs)
    result = {
        "schema_version": "awm_gaia2_paired_comparison_v1",
        "n": n,
        "no_memory_passes": sum(before for before, _ in pairs),
        "awm_passes": sum(after for _, after in pairs),
        "no_memory_accuracy": sum(before for before, _ in pairs) / n,
        "awm_accuracy": sum(after for _, after in pairs) / n,
        "delta_percentage_points": 100
        * (sum(after for _, after in pairs) - sum(before for before, _ in pairs))
        / n,
        "fail_to_pass": fail_to_pass,
        "pass_to_fail": pass_to_fail,
        "mcnemar_exact_p": _two_sided_exact_binomial(
            min(fail_to_pass, pass_to_fail), fail_to_pass + pass_to_fail
        ),
    }
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
