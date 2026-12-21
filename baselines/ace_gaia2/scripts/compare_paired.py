#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


BASELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE_ROOT / "src"))

from ace_gaia2.io import read_jsonl, write_json  # noqa: E402


def _load(path: Path) -> dict[str, bool]:
    result: dict[str, bool] = {}
    for row in read_jsonl(path):
        scenario_id = str(row.get("scenario_id") or "")
        if not scenario_id or not isinstance(row.get("success"), bool):
            raise ValueError(f"{path}: every row needs scenario_id and boolean success")
        if scenario_id in result:
            raise ValueError(f"{path}: duplicate scenario_id {scenario_id}")
        result[scenario_id] = row["success"]
    return result


def _exact_mcnemar_pvalue(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired pass/fail comparison on the same scenarios.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--ace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baseline = _load(args.baseline)
    ace = _load(args.ace)
    if set(baseline) != set(ace):
        missing_in_ace = sorted(set(baseline) - set(ace))
        missing_in_baseline = sorted(set(ace) - set(baseline))
        raise SystemExit(
            f"Paired scenario sets differ; missing_in_ace={missing_in_ace[:5]}, "
            f"missing_in_baseline={missing_in_baseline[:5]}"
        )
    f_to_p = sum(not baseline[key] and ace[key] for key in baseline)
    p_to_f = sum(baseline[key] and not ace[key] for key in baseline)
    both_pass = sum(baseline[key] and ace[key] for key in baseline)
    both_fail = sum(not baseline[key] and not ace[key] for key in baseline)
    n = len(baseline)
    baseline_passes = sum(baseline.values())
    ace_passes = sum(ace.values())
    report = {
        "schema_version": "ace_gaia2_paired_comparison_v1",
        "n": n,
        "baseline_passes": baseline_passes,
        "ace_passes": ace_passes,
        "baseline_accuracy": baseline_passes / n if n else math.nan,
        "ace_accuracy": ace_passes / n if n else math.nan,
        "absolute_gain": (ace_passes - baseline_passes) / n if n else math.nan,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "converted_f_to_p": f_to_p,
        "worsened_p_to_f": p_to_f,
        "mcnemar_exact_two_sided_p": _exact_mcnemar_pvalue(f_to_p, p_to_f),
    }
    write_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
