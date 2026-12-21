#!/usr/bin/env python3
"""Audit and summarize SPEC-022 age-retention probe runs.

The script only reads frozen run directories.  It reports descriptive paired
differences; three seeds are not treated as a confirmatory sample.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import csv
import json
from pathlib import Path

DEFAULT_THRESHOLDS = (0.05, 0.10, 0.20)
OLD_IDS = ("protein", "carbs", "fats", "vitamins")
OLD_PAIRS = (("protein", "carbs"), ("carbs", "fats"), ("fats", "vitamins"),
             ("protein", "vitamins"))


def _read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def _float(value):
    if value is None or value == "" or value == "None":
        return None
    return float(value)


def _int(value):
    if value is None or value == "":
        return None
    return int(float(value))


def _trapezoid(xs, ys):
    if len(xs) < 2:
        return None
    total = 0.0
    for index in range(1, len(xs)):
        total += (xs[index] - xs[index - 1]) * (ys[index] + ys[index - 1]) / 2.0
    return total


def _verify_run(run_dir: Path):
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "completed":
        raise ValueError(f"Run is not completed: {run_dir} status={manifest.get('status')}")
    expected = manifest.get("artifacts", {})
    actual = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            actual[str(path.relative_to(run_dir))] = {
                "bytes": path.stat().st_size,
                "sha256": sha256(path.read_bytes()).hexdigest(),
            }
    if set(expected) != set(actual):
        raise ValueError(f"Artifact set mismatch in {run_dir}: "
                         f"missing={sorted(set(expected) - set(actual))} "
                         f"extra={sorted(set(actual) - set(expected))}")
    for name, meta in expected.items():
        if actual[name] != meta:
            raise ValueError(f"Artifact hash mismatch: {run_dir / name}")
    summary = json.loads((run_dir / "summary.json").read_text())
    audits = summary.get("completion_audits", {})
    if not audits or not all(value.get("completion_exact_equal") for value in audits.values()):
        raise ValueError(f"Completion audit is not exact in {run_dir}")
    if any(value.get("unseen_present_in_table") for value in audits.values()):
        raise ValueError(f"Unseen objective appeared in reward table in {run_dir}")
    for age, document in summary.get("branch_summaries", {}).items():
        label = document.get("_label_snapshot", {})
        if not label.get("table_truth_exact", False):
            raise ValueError(f"History table truth audit failed in {run_dir} age {age}")
        for branch in ("retain", "reset_optimizer"):
            if branch in document:
                if _int(document[branch]["age_update"]) != int(age):
                    raise ValueError("Age mismatch in branch summary")
    for key, check in summary.get("branch_initial_checks", {}).items():
        for field in ("q_equal", "target_equal", "reward_table_equal", "replay_equal", "rng_equal"):
            if not check.get(field):
                raise ValueError(f"Branch initial check failed: {key} {field}")
        if "optimizer_reset_empty" in check and not check["optimizer_reset_empty"]:
            raise ValueError(f"Reset optimizer branch is not empty: {key}")
    options = manifest.get("options", {})
    protocol = manifest.get("protocol", {})
    return manifest, summary, options, protocol


def _proto_equal(left, right):
    keys = ("schema_ids", "old_objective_ids", "new_objective", "cycle_active_pairs",
            "snapshot_cycle_updates", "observation_mode", "record_steps", "pair_grid",
            "trained_old_pairs", "untrained_old_pairs", "new_old_pairs",
            "preference_sampling")
    return all(left.get(key) == right.get(key) for key in keys)


def _summarize_run(run_dir: Path, manifest, summary):
    seed = int(manifest["options"]["seed"])
    budget = int(manifest["options"]["adaptation_updates"])
    metrics = _read_csv(run_dir / "adaptation-metrics.csv")
    by_branch = {}
    for row in metrics:
        if row["branch"] == "pre_switch":
            continue
        key = (int(row["age_update"]), int(row["cycle"]), row["branch"])
        by_branch.setdefault(key, []).append(row)
    curve_rows = []
    for key, rows in sorted(by_branch.items()):
        age, cycle, branch = key
        rows.sort(key=lambda item: int(item["local_update"]))
        steps = [int(item["local_update"]) for item in rows]
        regrets = [_float(item["pure_new_regret"]) for item in rows]
        q_mses = [_float(item["pure_new_q_mse"]) for item in rows]
        pre = next((item for item in metrics
                    if item["branch"] == "pre_switch"
                    and int(item["age_update"]) == age), {})
        if any(value is None for value in regrets):
            raise ValueError(f"Missing pure_new_regret for seed {seed} age {age} {branch}")
        if steps[0] != 0 or steps[-1] != budget:
            raise ValueError("Curve does not cover local steps 0 and adaptation budget")
        if steps != sorted(set(steps)):
            raise ValueError("Duplicate or unsorted evaluation steps")
        thresholds = {}
        for threshold in DEFAULT_THRESHOLDS:
            reached = next((step for step, value in zip(steps, regrets) if value <= threshold), None)
            thresholds[f"steps_to_{threshold:g}"] = reached
            thresholds[f"censored_{threshold:g}"] = reached is None
        row = {
            "seed": seed, "age_update": age, "cycle": cycle, "branch": branch,
            "initial_pure_new_regret": regrets[0],
            "final_pure_new_regret": regrets[-1],
            "best_pure_new_regret": min(regrets),
            "pure_new_regret_change": regrets[-1] - regrets[0],
            "pure_new_regret_auc": _trapezoid(steps, regrets) / budget,
            "initial_pure_new_q_mse": q_mses[0],
            "final_pure_new_q_mse": q_mses[-1],
            "pure_new_q_mse_auc": _trapezoid(steps, q_mses) / budget,
            **thresholds,
            "pre_switch_old_pure_mean_regret": _float(pre.get("old_pure_mean_regret")),
            "pre_switch_old_pure_worst_regret": _float(pre.get("old_pure_worst_regret")),
            "pre_switch_old_trained_pair_mean_regret": _float(pre.get("old_trained_pair_mean_regret")),
            "pre_switch_old_trained_pair_worst_regret": _float(pre.get("old_trained_pair_worst_regret")),
            "pre_switch_old_untrained_pair_mean_regret": _float(pre.get("old_untrained_pair_mean_regret")),
            "pre_switch_old_untrained_pair_worst_regret": _float(pre.get("old_untrained_pair_worst_regret")),
        }
        last = rows[-1]
        for metric in ("old_pure_mean_regret", "old_pure_worst_regret",
                       "old_trained_pair_mean_regret", "old_trained_pair_worst_regret",
                       "old_untrained_pair_mean_regret", "old_untrained_pair_worst_regret",
                       "new_old_pair_mean_regret", "new_old_pair_worst_regret"):
            row[f"final_{metric}"] = _float(last.get(metric))
        for metric in ("old_pure_mean_regret", "old_pure_worst_regret",
                       "old_trained_pair_mean_regret", "old_trained_pair_worst_regret",
                       "old_untrained_pair_mean_regret", "old_untrained_pair_worst_regret"):
            pre_value = row[f"pre_switch_{metric}"]
            final_value = row[f"final_{metric}"]
            row[f"delta_{metric}"] = (None if pre_value is None or final_value is None
                                      else final_value - pre_value)
        row["initial_new_old_pair_mean_regret"] = _float(rows[0].get("new_old_pair_mean_regret"))
        row["initial_new_old_pair_worst_regret"] = _float(rows[0].get("new_old_pair_worst_regret"))
        row["new_old_mean_change"] = (None if row["initial_new_old_pair_mean_regret"] is None
                                      else row["final_new_old_pair_mean_regret"]
                                      - row["initial_new_old_pair_mean_regret"])
        curve_rows.append(row)
    return curve_rows


def _paired_rows(curve_rows):
    rows = []
    by_seed = {}
    for row in curve_rows:
        by_seed.setdefault(row["seed"], []).append(row)
    for seed, entries in sorted(by_seed.items()):
        ages = sorted({entry["age_update"] for entry in entries})
        branches = sorted({entry["branch"] for entry in entries})
        cycles = sorted({entry["cycle"] for entry in entries})
        if not cycles:
            continue
        old_cycle = min(cycles)
        new_cycle = max(cycles)
        if old_cycle == new_cycle:
            continue
        for branch in branches:
            old = next(entry for entry in entries
                       if entry["cycle"] == old_cycle and entry["branch"] == branch)
            new = next(entry for entry in entries
                       if entry["cycle"] == new_cycle and entry["branch"] == branch)
            for metric in ("pure_new_regret_auc", "final_pure_new_regret",
                           "pure_new_q_mse_auc", "final_pure_new_q_mse",
                           "delta_old_trained_pair_mean_regret",
                           "delta_old_trained_pair_worst_regret",
                           "delta_old_pure_mean_regret", "delta_old_pure_worst_regret",
                           "delta_old_untrained_pair_mean_regret",
                           "new_old_mean_change",
                           "final_new_old_pair_mean_regret"):
                rows.append({
                    "seed": seed, "comparison": f"cycle{new_cycle}-cycle{old_cycle}",
                    "branch": branch, "metric": metric,
                    "value": (None if old.get(metric) is None or new.get(metric) is None
                              else new[metric] - old[metric]),
                })
        for age in ages:
            retain = next((entry for entry in entries
                           if entry["age_update"] == age and entry["branch"] == "retain"), None)
            reset = next((entry for entry in entries
                          if entry["age_update"] == age and entry["branch"] == "reset_optimizer"), None)
            if retain is None or reset is None:
                continue
            for metric in ("pure_new_regret_auc", "final_pure_new_regret",
                           "pure_new_q_mse_auc", "final_pure_new_q_mse",
                           "delta_old_trained_pair_mean_regret",
                           "delta_old_trained_pair_worst_regret",
                           "delta_old_pure_mean_regret", "delta_old_pure_worst_regret"):
                rows.append({
                    "seed": seed, "comparison": "reset_optimizer-retain",
                    "branch": f"age{age}", "metric": metric,
                    "value": (None if retain.get(metric) is None or reset.get(metric) is None
                              else reset[metric] - retain[metric]),
                })
    return rows


def _aggregate(rows):
    grouped = {}
    for row in rows:
        if row["value"] is None:
            continue
        key = (row["comparison"], row["branch"], row["metric"])
        grouped.setdefault(key, []).append(row["value"])
    output = []
    for (comparison, branch, metric), values in sorted(grouped.items()):
        output.append({"comparison": comparison, "branch": branch, "metric": metric,
                       "n_seeds": len(values), "mean": sum(values) / len(values),
                       "min": min(values), "max": max(values)})
    return output


def _history_revisit(run_dir: Path, seed: int):
    """Before/after each history stage for old pure targets and pair grids."""
    pairs = _read_csv(run_dir / "history-pair-summary.csv")
    metrics = _read_csv(run_dir / "history-metrics.csv")
    by_stage = {}
    for row in metrics:
        by_stage[(int(row["cycle"]), int(row["stage_index"]))] = row
    ordered = sorted(by_stage)
    output = []
    for index, key in enumerate(ordered):
        cycle, stage_index = key
        current = by_stage[key]
        previous = by_stage[ordered[index - 1]] if index > 0 else None
        active_ids = current.get("active_ids", "").split("|")
        for target in OLD_IDS:
            column = f"pure_{target}_regret"
            after = _float(current.get(column))
            if after is None:
                continue
            before = _float(previous.get(column)) if previous else None
            output.append({
                "seed": seed, "cycle": cycle, "stage_index": stage_index,
                "stage_name": current.get("stage_name"), "task": target,
                "task_type": "pure", "active_pair": current.get("active_ids"),
                "active_in_stage": target in active_ids,
                "before_regret": before, "after_regret": after,
                "change": None if before is None or after is None else after - before,
            })
    pair_lookup = {}
    for row in pairs:
        key = (int(row["cycle"]), int(row["stage_index"]))
        pair_lookup.setdefault(key, {})[(row["group"], row["pair"])] = row
    for index, key in enumerate(ordered):
        cycle, stage_index = key
        previous_key = ordered[index - 1] if index > 0 else None
        for (group, pair), row in sorted(pair_lookup.get(key, {}).items()):
            if group != "trained_old_pair":
                continue
            after = _float(row["interior_mean_regret"])
            before = None
            if previous_key is not None:
                prev = pair_lookup.get(previous_key, {}).get((group, pair))
                before = _float(prev["interior_mean_regret"]) if prev else None
            active_ids = current.get("active_ids", "").split("|")
            output.append({
                "seed": seed, "cycle": cycle, "stage_index": stage_index,
                "stage_name": current.get("stage_name"), "task": pair,
                "task_type": "trained_old_pair", "active_pair": current.get("active_ids"),
                "active_in_stage": set(pair.split("|")) <= set(active_ids),
                "before_regret": before, "after_regret": after,
                "change": None if before is None or after is None else after - before,
            })
    return output


def _learned_reference(run_dir: Path, seed: int):
    """Earliest cycle-1 stage end where each trained old pair was active."""
    metrics = _read_csv(run_dir / "history-metrics.csv")
    active = {(int(row["cycle"]), int(row["stage_index"])): row.get("active_ids", "")
              for row in metrics}
    pairs = _read_csv(run_dir / "history-pair-summary.csv")
    learned = {}
    for row in pairs:
        if row["group"] != "trained_old_pair":
            continue
        if int(row["cycle"]) != 1:
            continue
        pair = row["pair"]
        if pair in learned:
            continue
        stage = int(row["stage_index"])
        if set(pair.split("|")) <= set(active.get((1, stage), "").split("|")):
            learned[pair] = {"seed": seed, "pair": pair, "cycle": 1,
                             "stage_index": stage,
                             "learned_regret": _float(row["interior_mean_regret"])}
    return list(learned.values())


def _write_csv(path, rows, fieldnames=None):
    if not rows:
        return
    fields = fieldnames or list(rows[0])
    with Path(path).open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True,
                        help="New directory for analysis outputs")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite analysis output: {args.output}")
    args.output.mkdir(parents=True, exist_ok=False)
    manifests = []
    summaries = {}
    protocols = []
    curve_all = []
    revisit_all = []
    learned_all = []
    verified = []
    for run_dir in args.run_dirs:
        manifest, summary, options, protocol = _verify_run(run_dir)
        manifests.append(manifest)
        summaries[str(run_dir)] = summary
        protocols.append(protocol)
        verified.append({"run": str(run_dir), "seed": options["seed"],
                         "artifacts": len(manifest["artifacts"]),
                         "code_commit": manifest["code"]["commit"],
                         "dirty": manifest["code"]["dirty"]})
        curve_all.extend(_summarize_run(run_dir, manifest, summary))
        revisit_all.extend(_history_revisit(run_dir, int(options["seed"])))
        learned_all.extend(_learned_reference(run_dir, int(options["seed"])))
    if len(protocols) > 1:
        for protocol in protocols[1:]:
            if not _proto_equal(protocols[0], protocol):
                raise ValueError("Run protocols differ; refusing mixed analysis")
    seeds = [manifest["options"]["seed"] for manifest in manifests]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate seeds across run directories")
    paired = _paired_rows(curve_all)
    aggregate = _aggregate(paired)
    _write_csv(args.output / "curve-summary.csv", curve_all)
    _write_csv(args.output / "paired-differences.csv", paired)
    _write_csv(args.output / "seed-summary.csv", aggregate)
    _write_csv(args.output / "history-revisit.csv", revisit_all)
    _write_csv(args.output / "learned-reference.csv", learned_all)
    report = {
        "runs": verified,
        "protocol": {
            "keys": ["schema_ids", "old_objective_ids", "new_objective",
                     "snapshot_cycle_updates", "observation_mode", "record_steps",
                     "trained_old_pairs", "untrained_old_pairs", "new_old_pairs"],
            "first_run": protocols[0],
        },
        "n_seeds": len(seeds),
        "seeds": seeds,
        "thresholds_frozen": list(DEFAULT_THRESHOLDS),
        "all_audits_passed": True,
        "limitations": [
            "descriptive development analysis; three seeds are not confirmatory",
            "fixed full-path library; no online environment or unseen-state generalization claim",
            "main and full_reference conditions are identical only because the complete fixed "
            "library fills every old-target edge; this is not a general reward-completion claim",
        ],
    }
    (args.output / "analysis.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "n_seeds": len(seeds),
                      "curve_rows": len(curve_all), "paired_rows": len(paired)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
