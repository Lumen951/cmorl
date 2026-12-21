"""Audit and summarize SPEC-019 CBP maturity-gate runs.

Reads completed run directories, verifies manifests/configs/artifact hashes,
checks that source hashes and non-arm settings match, and writes streaming
CSV summaries for policy endpoints, learning AUC, recycling dose, candidate
pool sizes, gate exclusions, recovery histograms and repeated-selection gaps.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import tomllib

from cmorl.tracking import config_digest

ARMS = ("cbp20", "cbp20_retain", "outgoing_gate", "adam_gate",
        "both_gate", "both_gate_retain")
ARM_SWITCHES = {
    "cbp20": (False, False, False),
    "cbp20_retain": (False, False, True),
    "outgoing_gate": (True, False, False),
    "adam_gate": (False, True, False),
    "both_gate": (True, True, False),
    "both_gate_retain": (True, True, True),
}
LAYERS = 4


def sha256_file(path):
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    position = p * (len(ordered) - 1)
    left = int(position)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def audit(run, arm, seed, expected_steps, expected_updates, verify_artifacts):
    manifest = json.loads((run / "manifest.json").read_text())
    config = tomllib.loads((run / "config.resolved.toml").read_text())
    if manifest.get("status") != "completed":
        raise ValueError(f"Incomplete run: {run}")
    if config_digest(config) != manifest.get("config_sha256"):
        raise ValueError(f"Config digest mismatch: {run}")
    if manifest.get("progress", {}).get("environment_step") != expected_steps:
        raise ValueError(f"Unexpected environment steps: {run}")
    if manifest.get("progress", {}).get("update") != expected_updates:
        raise ValueError(f"Unexpected updates: {run}")
    if config.get("seed") != seed:
        raise ValueError(f"Seed mismatch: {run}")
    recycling = config["recycling"]
    actual = (recycling.get("outgoing_maturity", False), recycling.get("adam_maturity", False),
              recycling.get("retain_moments", False))
    if actual != ARM_SWITCHES[arm]:
        raise ValueError(f"Arm switch mismatch: {run}: {actual}")
    if recycling.get("method") != "cbp" or recycling.get("maturity") != 20:
        raise ValueError(f"Unexpected CBP identity: {run}")
    if (recycling.get("outgoing_fraction") != .25 or recycling.get("adam_fraction") != .1
            or recycling.get("replacement_rate") != .005 or recycling.get("decay") != .99):
        raise ValueError(f"Unexpected CBP settings: {run}")
    if manifest.get("code", {}).get("dirty") is not False:
        raise ValueError(f"Run is from a dirty checkout: {run}")
    if verify_artifacts:
        for item in manifest.get("artifacts", []):
            path = run / item["path"]
            if not path.is_file() or sha256_file(path) != item["sha256"]:
                raise ValueError(f"Artifact hash mismatch: {path}")
    return manifest, config


def stable_config(config):
    cleaned = json.loads(json.dumps(config))
    cleaned["seed"] = None
    for key in ("outgoing_maturity", "adam_maturity", "retain_moments"):
        cleaned["recycling"].pop(key, None)
    return cleaned


def load_runs(runs_root, batch, arms, seeds, verify_artifacts):
    provenance, policies, stages = [], {}, {}
    reference_sources, reference_config = None, None
    expected_steps = expected_updates = stage_steps = None
    for arm in arms:
        for seed in seeds:
            name = f"{batch}-{arm}-s{seed}"
            run = runs_root / name
            config = tomllib.loads((run / "config.resolved.toml").read_text())
            stage_steps = config["steps_per_stage"]
            expected_steps = stage_steps * 5
            expected_updates = 5 * (stage_steps - max(config["warmup"], config["batch_size"]) + 1)
            manifest, config = audit(run, arm, seed, expected_steps, expected_updates, verify_artifacts)
            source_hashes = {item["path"]: item["sha256"] for item in manifest["source_files"]}
            if reference_sources is None:
                reference_sources = source_hashes
            elif source_hashes != reference_sources:
                raise ValueError(f"Source hashes differ: {run}")
            if reference_config is None:
                reference_config = stable_config(config)
            elif stable_config(config) != reference_config:
                raise ValueError(f"Non-arm settings differ: {run}")
            provenance.append({
                "arm": arm, "seed": seed, "run": name,
                "commit": manifest["code"].get("commit"),
                "source_files_sha256": sha256(
                    json.dumps(manifest["source_files"], sort_keys=True).encode()).hexdigest(),
                "wall_seconds": manifest.get("wall_seconds"),
            })
            points = defaultdict(dict)
            with (run / "evaluation/scalars.csv").open(newline="") as stream:
                for row in csv.DictReader(stream):
                    stage = int(row["stage_index"]) + 1
                    step = int(row["stage_step"])
                    metric = row["metric"]
                    if metric not in ("all_seen/mean_regret", "phase-1/mean_regret",
                                      f"phase-{stage}/mean_regret"):
                        continue
                    points[(stage, step)][metric] = float(row["value"])
            for stage in range(5):
                task_metric = f"phase-{stage + 1}/mean_regret"
                stage_points = {step: metrics[task_metric]
                                for (st, step), metrics in points.items()
                                if st == stage + 1 and task_metric in metrics}
                if not stage_points:
                    raise ValueError(f"Missing stage evaluation: {run}, stage {stage + 1}")
                ordered = sorted(stage_points)
                end = stage_steps
                for metric in ("current", "old_phase1", "all_seen"):
                    source = {"current": task_metric, "old_phase1": "phase-1/mean_regret",
                              "all_seen": "all_seen/mean_regret"}[metric]
                    curve = [points[(stage + 1, step)][source] for step in ordered]
                    if any(not math.isfinite(value) for value in curve):
                        raise ValueError(f"Non-finite evaluation: {run}, stage {stage + 1}")
                    auc = sum((left + right) * (right_step - left_step) / 2
                              for left, right, left_step, right_step in zip(
                                  curve, curve[1:], ordered, ordered[1:])) / end if len(curve) > 1 else curve[0]
                    stages[(arm, seed, stage + 1, metric)] = {
                        "start": curve[0], "endpoint": curve[-1],
                        "sampled_auc_average": auc, "sampled_min": min(curve),
                        "sampled_max": max(curve), "n_evaluations": len(curve),
                    }
                policies[(arm, seed, stage + 1)] = {
                    task: points[(stage + 1, step)].get(f"phase-{task}/mean_regret")
                    for step in ordered for task in range(1, stage + 2)
                    if f"phase-{task}/mean_regret" in points[(stage + 1, step)]
                }
    return provenance, stages, policies, expected_steps, stage_steps


def event_stats(run, arm, seed, maturity):
    counts = [defaultdict(int) for _ in range(LAYERS)]
    last = [dict() for _ in range(LAYERS)]
    gaps = [[] for _ in range(LAYERS)]
    with (run / "train/events.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            if event.get("type") != "neuron_recycling":
                continue
            update = event["update"]
            for label, indices in event["layers"].items():
                layer = int(label)
                for index in indices:
                    counts[layer][index] += 1
                    previous = last[layer].get(index)
                    if previous is not None:
                        gaps[layer].append(update - previous)
                    last[layer][index] = update
    rows = []
    for layer in range(LAYERS):
        gaps_layer = gaps[layer]
        rows.append({
            "arm": arm, "seed": seed, "layer": layer + 1,
            "replacements": sum(counts[layer].values()),
            "unique_indices": sum(value > 0 for value in counts[layer].values()),
            "max_replacements_per_index": max(counts[layer].values(), default=0),
            "n_repeat_intervals": len(gaps_layer),
            "interval_p10": quantile(gaps_layer, .10),
            "interval_median": quantile(gaps_layer, .50),
            "interval_p90": quantile(gaps_layer, .90),
            "fraction_interval_le_maturity_plus_2": (
                mean(gap <= maturity + 2 for gap in gaps_layer) if gaps_layer else None),
        })
    return rows


def recycling_rows(summary, arm, seed, updates):
    recycling = summary["recycling"]
    rows = []
    for layer in range(LAYERS):
        row = {
            "arm": arm, "seed": seed, "layer": layer + 1, "updates": updates,
            "replaced": recycling["replaced_per_layer"][layer],
            "gate_excluded": recycling.get("gate_excluded_per_layer", [0] * LAYERS)[layer],
            "age_eligible": recycling.get("age_eligible_per_layer", [0] * LAYERS)[layer],
            "candidate_pool": recycling.get("candidate_pool_per_layer", [0] * LAYERS)[layer],
            "budget_shortfall": recycling.get("budget_shortfall_per_layer", [0] * LAYERS)[layer],
            "budget_shortfall_updates": recycling.get("budget_shortfall_updates_per_layer", [0] * LAYERS)[layer],
        }
        histogram = recycling.get("recovery_age_histogram", {}).get("categories", {})
        for category, layers in histogram.items():
            row[f"recovery_{category}_count"] = sum(layers[layer]) if layer < len(layers) else 0
        rows.append(row)
    return rows


def aggregate(rows, keys, numeric):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    for group_key, items in sorted(groups.items()):
        row = dict(zip(keys, group_key))
        row["n_seeds"] = len(items)
        for name in numeric:
            values = [item[name] for item in items if item.get(name) is not None]
            if not values:
                continue
            row[f"{name}_mean"] = mean(values)
            row[f"{name}_min"] = min(values)
            row[f"{name}_max"] = max(values)
        output.append(row)
    return output


def write_csv(path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--batch-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--no-events", action="store_true")
    parser.add_argument("--no-verify-artifacts", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Output exists: {args.output}")
    provenance, stages, policies, expected_steps, stage_steps = load_runs(
        args.runs_root, args.batch_name, args.arms, args.seeds,
        verify_artifacts=not args.no_verify_artifacts)
    updates = 5 * (stage_steps - 63)
    stage_rows = []
    for (arm, seed, stage, metric), values in sorted(stages.items()):
        stage_rows.append({"arm": arm, "seed": seed, "stage": stage, "metric": metric, **values})
    dose_rows, event_rows = [], []
    for arm in args.arms:
        for seed in args.seeds:
            run = args.runs_root / f"{args.batch_name}-{arm}-s{seed}"
            summary = json.loads((run / "summary.json").read_text())
            if summary["gradient_updates"] != updates:
                raise ValueError(f"Summary update mismatch: {run}")
            dose_rows.extend(recycling_rows(summary, arm, seed, updates))
            if not args.no_events:
                event_rows.extend(event_stats(run, arm, seed, 20))
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "stage-summary.csv", stage_rows)
    metric_keys = ("endpoint", "sampled_auc_average", "sampled_min", "sampled_max")
    write_csv(args.output / "arm-summary.csv",
              aggregate(stage_rows, ["arm", "stage", "metric"], metric_keys))
    write_csv(args.output / "dose-summary.csv",
              aggregate(dose_rows, ["arm", "layer"], [
                  "replaced", "gate_excluded", "age_eligible", "candidate_pool",
                  "budget_shortfall", "budget_shortfall_updates", "updates"]))
    if event_rows:
        write_csv(args.output / "event-summary.csv", event_rows)
    pairs = []
    index = {(row["arm"], row["seed"], row["stage"], row["metric"]): row for row in stage_rows}
    for arm in args.arms:
        if arm == "cbp20":
            continue
        for seed in args.seeds:
            for stage in range(1, 6):
                for metric in ("current", "old_phase1", "all_seen"):
                    base = index.get(("cbp20", seed, stage, metric))
                    candidate = index.get((arm, seed, stage, metric))
                    if base is None or candidate is None:
                        continue
                    pairs.append({
                        "arm": arm, "seed": seed, "stage": stage, "metric": metric,
                        "endpoint_delta_vs_cbp20": candidate["endpoint"] - base["endpoint"],
                        "auc_delta_vs_cbp20": candidate["sampled_auc_average"] - base["sampled_auc_average"],
                    })
    write_csv(args.output / "paired-differences-vs-cbp20.csv", pairs)
    report = {
        "purpose": "SPEC-019_gate_run_audit", "batch": args.batch_name,
        "expected_environment_steps": expected_steps, "stage_steps": stage_steps,
        "arms": list(args.arms), "seeds": list(args.seeds), "runs": provenance,
        "analysis_source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (args.output / "provenance.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Audited {len(provenance)} runs and wrote {args.output}")


if __name__ == "__main__":
    main()
