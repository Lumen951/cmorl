#!/usr/bin/env python3
"""Summarize a SPEC-023 history scan and check the candidate old-mastery plateau.

The scan is read-only.  Only old-task history metrics are used; no adaptation
curve or unseen new-objective result is read.  The thresholds below are the
draft SPEC-023 candidates and must be frozen by development seeds before any
extended-age adaptation result is interpreted.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import csv
import json
from pathlib import Path

OLD_IDS = ("protein", "carbs", "fats", "vitamins")
DRAFT_THRESHOLDS = {
    "old_pure_mean_regret_max": 1.0,
    "old_trained_pair_mean_regret_max": 0.5,
    "old_pure_worst_regret_max": 2.0,
    "adjacent_change_max": 0.1,
}


def _read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def _float(value):
    if value is None or value == "" or value == "None":
        return None
    return float(value)


def _verify_run(run_dir: Path):
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "completed":
        raise ValueError(f"Run is not completed: {run_dir}")
    expected = manifest.get("artifacts", {})
    for name, meta in expected.items():
        path = run_dir / name
        if not path.is_file():
            raise ValueError(f"Missing artifact: {path}")
        if (path.stat().st_size != meta["bytes"]
                or sha256(path.read_bytes()).hexdigest() != meta["sha256"]):
            raise ValueError(f"Artifact hash mismatch: {path}")
    actual = {
        str(path.relative_to(run_dir))
        for path in run_dir.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    if actual != set(expected):
        raise ValueError(f"Artifact set mismatch in {run_dir}")
    return manifest


def summarize(run_dir: Path, thresholds=None):
    thresholds = dict(DRAFT_THRESHOLDS if thresholds is None else thresholds)
    manifest = _verify_run(run_dir)
    metrics = _read_csv(run_dir / "history-metrics.csv")
    cycle_rows = [row for row in metrics if row["stage_index"] == "4"]
    cycle_rows.sort(key=lambda row: int(row["cycle"]))
    summary_rows = []
    previous = None
    for row in cycle_rows:
        cycle = int(row["cycle"])
        old_pure_mean = _float(row["old_pure_mean_regret"])
        old_pure_worst = _float(row["old_pure_worst_regret"])
        old_pair_mean = _float(row["old_trained_pair_mean_regret"])
        old_pair_worst = _float(row["old_trained_pair_worst_regret"])
        pure_change = (None if previous is None or old_pure_mean is None
                       or previous["old_pure_mean_regret"] is None
                       else old_pure_mean - previous["old_pure_mean_regret"])
        pair_change = (None if previous is None or old_pair_mean is None
                       or previous["old_trained_pair_mean_regret"] is None
                       else old_pair_mean - previous["old_trained_pair_mean_regret"])
        mastery = (
            old_pure_mean is not None
            and old_pure_worst is not None
            and old_pair_mean is not None
            and old_pure_mean <= thresholds["old_pure_mean_regret_max"]
            and old_pure_worst <= thresholds["old_pure_worst_regret_max"]
            and old_pair_mean <= thresholds["old_trained_pair_mean_regret_max"]
        )
        stable = (
            previous is not None
            and pure_change is not None
            and pair_change is not None
            and abs(pure_change) <= thresholds["adjacent_change_max"]
            and abs(pair_change) <= thresholds["adjacent_change_max"]
        )
        entry = {
            "cycle": cycle,
            "age_update": int(row["update_count"]),
            "old_pure_mean_regret": old_pure_mean,
            "old_pure_worst_regret": old_pure_worst,
            "old_trained_pair_mean_regret": old_pair_mean,
            "old_trained_pair_worst_regret": old_pair_worst,
            "old_untrained_pair_mean_regret": _float(row["old_untrained_pair_mean_regret"]),
            **{f"pure_{name}_regret": _float(row[f"pure_{name}_regret"]) for name in OLD_IDS},
            "old_pure_mean_change": pure_change,
            "old_trained_pair_mean_change": pair_change,
            "mastery_threshold_met": bool(mastery),
            "stable_threshold_met": bool(stable),
            "platform_candidate": bool(mastery and stable),
        }
        summary_rows.append(entry)
        previous = {
            "old_pure_mean_regret": old_pure_mean,
            "old_trained_pair_mean_regret": old_pair_mean,
        }
    optimizer_rows = []
    optimizer_path = run_dir / "optimizer-snapshot.csv"
    if optimizer_path.exists():
        grouped = {}
        for row in _read_csv(optimizer_path):
            grouped.setdefault((int(row["cycle"]), int(row["age_update"])), []).append(row)
        for (cycle, age), rows in sorted(grouped.items()):
            variances = [(_float(row["exp_avg_sq_abs_mean"]), _float(row["exp_avg_abs_mean"]))
                         for row in rows
                         if _float(row["exp_avg_sq_abs_mean"]) not in (None, 0.0)]
            ratios = [m / (v ** 0.5) for v, m in variances if m is not None]
            optimizer_rows.append({
                "cycle": cycle, "age_update": age,
                "mean_exp_avg_abs": (sum(m for _, m in variances) / len(variances)
                                     if variances else None),
                "mean_exp_avg_sq_abs": (sum(v for v, _ in variances) / len(variances)
                                        if variances else None),
                "mean_m_over_sqrt_v": (sum(ratios) / len(ratios) if ratios else None),
            })
    platform_cycles = [row["cycle"] for row in summary_rows
                       if row["platform_candidate"]]
    document = {
        "run": str(run_dir),
        "seed": manifest.get("options", {}).get("seed"),
        "history_only": bool(manifest.get("options", {}).get("history_only", False)),
        "cycles_completed": summary_rows[-1]["cycle"] if summary_rows else 0,
        "updates_completed": summary_rows[-1]["age_update"] if summary_rows else 0,
        "thresholds": thresholds,
        "platform_candidate_cycles": platform_cycles,
        "last_cycle": summary_rows[-1] if summary_rows else None,
    }
    return summary_rows, optimizer_rows, document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output}")
    summary_rows, optimizer_rows, document = summarize(args.run)
    output.mkdir(parents=True)
    if summary_rows:
        with (output / "scan-summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
    if optimizer_rows:
        with (output / "optimizer-summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(optimizer_rows[0].keys()))
            writer.writeheader()
            writer.writerows(optimizer_rows)
    (output / "analysis.json").write_text(
        json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(document, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
