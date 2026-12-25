#!/usr/bin/env python3
"""Read-only Phase 2 comparison of paired H2 and H3 clean-protocol branches.

Reads a combined fixed-panel output produced by ``eval_hopper_fixed_panel.py``
with labels such as ``H2-0k``, ``H2-5k``, ..., ``H3-50k``.  It writes
per-checkpoint summaries, branch-level gain/retention metrics and paired
seed comparisons under the fixed evaluation seeds.  It does not train models
or modify any run directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from cmorl.mo_hopper import OBJECTIVES


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, restval="")
        writer.writeheader()
        writer.writerows(rows)


def parse_policy(label: str) -> tuple[str, int]:
    if "-" not in label:
        raise ValueError(f"unexpected policy label: {label}")
    branch, suffix = label.split("-", 1)
    if not branch or not branch.replace("_", "").isalnum() or not suffix.endswith("k"):
        raise ValueError(f"unexpected policy label: {label}")
    try:
        step = int(suffix[:-1]) * 1000
    except ValueError as error:
        raise ValueError(f"unexpected policy label: {label}") from error
    if step < 0:
        raise ValueError(f"unexpected policy label: {label}")
    return branch, step


def trapezoid(points: list[tuple[float, float]]) -> float:
    if len(points) < 2:
        raise ValueError("need at least two integration points")
    total = 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        total += (x1 - x0) * (y0 + y1) / 2.0
    span = points[-1][0] - points[0][0]
    if span <= 0:
        raise ValueError("non-positive integration span")
    return total / span


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True,
                        help="fixed-panel directory or its fixed-panel.csv file")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jump-gate", type=float, default=0.0)
    parser.add_argument("--length-gate", type=float, default=400.0)
    parser.add_argument("--baseline", default="H2",
                        help="first branch label in the fixed panel")
    parser.add_argument("--candidate", default="H3",
                        help="second branch label in the fixed panel")
    args = parser.parse_args()
    if args.baseline == args.candidate:
        parser.error("--baseline and --candidate must differ")
    source = args.panel / "fixed-panel.csv" if args.panel.is_dir() else args.panel
    if args.out.exists():
        parser.error("--out must be a new directory")
    if args.panel.resolve().is_relative_to(args.out.resolve()) or args.out.resolve().is_relative_to(args.panel.resolve()):
        parser.error("input and output directories must be independent")
    started = perf_counter()
    with source.open() as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("empty fixed panel")
    allowed_branches = {args.baseline, args.candidate}
    for row in rows:
        branch, step = parse_policy(row["policy"])
        if branch not in allowed_branches:
            raise ValueError(
                f"unexpected branch {branch!r}; expected {sorted(allowed_branches)}"
            )
        row["branch"] = branch
        row["step"] = step
        for key in ("length", "mean_height", "mean_effort", "weighted_return", *OBJECTIVES):
            row[key] = float(row[key])

    groups: dict[tuple[str, int, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["branch"], row["step"], row["preference"]), []).append(row)
    checkpoints = []
    for (branch, step, preference), group in sorted(groups.items()):
        checkpoints.append({
            "branch": branch,
            "step": step,
            "preference": preference,
            "episodes": len(group),
            "seeds": len({row["reset_seed"] for row in group}),
            "mean_length": mean(row["length"] for row in group),
            "mean_height": mean(row["mean_height"] for row in group),
            "mean_effort": mean(row["mean_effort"] for row in group),
            "weighted_return": mean(row["weighted_return"] for row in group),
            **{f"mean_{name}": mean(row[name] for row in group) for name in OBJECTIVES},
        })
    by_key = {(row["branch"], row["step"], row["preference"]): row for row in checkpoints}
    steps = sorted({row["step"] for row in checkpoints})
    max_step = max(steps)

    branch_rows = []
    for branch in (args.baseline, args.candidate):
        ej = [by_key[(branch, step, "energy_jump")] for step in steps
              if (branch, step, "energy_jump") in by_key]
        if not ej:
            raise ValueError(f"missing energy_jump rows for {branch}")
        initial = ej[0]
        gate_step = next((row["step"] for row in ej
                          if row["mean_jump"] > args.jump_gate
                          and row["mean_length"] >= args.length_gate), None)
        jump_points = [(row["step"], row["mean_jump"] - initial["mean_jump"]) for row in ej]
        summary = {
            "branch": branch,
            "initial_step": initial["step"],
            "final_step": ej[-1]["step"],
            "initial_jump": initial["mean_jump"],
            "final_jump": ej[-1]["mean_jump"],
            "delta_jump": ej[-1]["mean_jump"] - initial["mean_jump"],
            "jump_gain_auc_per_step": trapezoid(jump_points),
            "final_length": ej[-1]["mean_length"],
            "final_energy": ej[-1]["mean_energy"],
            "final_height": ej[-1]["mean_height"],
            "gate_step": gate_step,
            "gate_reached": gate_step is not None,
            "gate_definition": f"mean_jump>{args.jump_gate} and mean_length>={args.length_gate}",
        }
        for preference in ("forward_energy_w50", "forward_energy_w70", "energy_low", "low_forward"):
            first = by_key[(branch, 0, preference)]
            last = by_key[(branch, max_step, preference)]
            prefix = preference.replace("forward_energy", "forward_energy")
            summary[f"{prefix}_initial_length"] = first["mean_length"]
            summary[f"{prefix}_final_length"] = last["mean_length"]
            summary[f"{prefix}_delta_length"] = last["mean_length"] - first["mean_length"]
            summary[f"{prefix}_final_low"] = last["mean_low"]
            summary[f"{prefix}_delta_low"] = last["mean_low"] - first["mean_low"]
        branch_rows.append(summary)

    # Paired seed-level comparison at the final common checkpoint.
    final_preferences = sorted({row["preference"] for row in rows})
    paired_rows = []
    for preference in final_preferences:
        a = {(row["branch"], row["step"], row["preference"], row["reset_seed"]): row
             for row in rows}
        seeds = sorted({row["reset_seed"] for row in rows
                        if row["preference"] == preference and row["step"] == 0
                        and row["branch"] == args.baseline})
        for metric in ("length", "mean_height", "mean_effort", *OBJECTIVES):
            baseline_values, candidate_values = [], []
            for seed in seeds:
                baseline = a.get((args.baseline, max_step, preference, seed))
                candidate = a.get((args.candidate, max_step, preference, seed))
                if baseline is None or candidate is None:
                    continue
                baseline_values.append(baseline[metric])
                candidate_values.append(candidate[metric])
            if not baseline_values:
                continue
            diffs = [b - x for x, b in zip(baseline_values, candidate_values)]
            paired_rows.append({
                "preference": preference,
                "metric": metric,
                "step": max_step,
                "seeds": len(diffs),
                "baseline": args.baseline,
                "candidate": args.candidate,
                "baseline_mean": mean(baseline_values),
                "candidate_mean": mean(candidate_values),
                "candidate_minus_baseline_mean": mean(diffs),
                "candidate_gt_baseline_count": sum(1 for value in diffs if value > 0),
                "baseline_gt_candidate_count": sum(1 for value in diffs if value < 0),
                "paired_diffs": ";".join(f"{value:.6g}" for value in diffs),
            })

    args.out.mkdir(parents=True)
    write_csv(args.out / "checkpoints.csv", checkpoints)
    write_csv(args.out / "branch-summary.csv", branch_rows)
    write_csv(args.out / "paired-final.csv", paired_rows)
    audit = {
        "panel": str(source),
        "panel_sha256": digest(source),
        "script": digest(Path(__file__)),
        "behaviour_policy": "matched branch steps on fixed evaluation seeds",
        "baseline": args.baseline,
        "candidate": args.candidate,
        "steps": steps,
        "final_step": max_step,
        "jump_gate": args.jump_gate,
        "length_gate": args.length_gate,
        "rows": len(rows),
        "seconds": perf_counter() - started,
    }
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(branch_rows, indent=2))


if __name__ == "__main__":
    main()
