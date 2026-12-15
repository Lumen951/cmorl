"""Read existing recycling events and audit recurrence, perturbation and forgetting.

No model fitting or environment interaction; outputs never overwrite old results.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

from cmorl.analysis import write_table
from hashlib import sha256


def sha256_file(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantile(values, p):
    ordered = sorted(values)
    if not ordered:
        return None
    position = p * (len(ordered) - 1)
    left = int(position)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def event_statistics(path):
    """Intervals are exact repeated-index gaps, not inverse average counts."""
    layers = defaultdict(lambda: {"counts": Counter(), "intervals": [], "n_events": 0,
                                   "consecutive_repeat": 0, "consecutive_denominator": 0})
    perturbations = defaultdict(list)
    last_update, previous = {}, {}
    with path.open() as stream:
        for line in stream:
            event = json.loads(line)
            if event.get("type") != "neuron_recycling":
                continue
            stage = event["stage_index"] + 1
            update = event["update"]
            perturbations[stage].append((event["mean_abs_q_change"], event["max_abs_q_change"]))
            for label, indices in event["layers"].items():
                layer = int(label) + 1
                key = (stage, layer)
                row = layers[key]
                row["n_events"] += 1
                row["counts"].update(indices)
                previous_indices = previous.get(layer, set())
                row["consecutive_repeat"] += len(set(indices) & previous_indices)
                row["consecutive_denominator"] += len(indices)
                for index in indices:
                    old = last_update.get((layer, index))
                    if old is not None:
                        row["intervals"].append(update - old)
                    last_update[(layer, index)] = update
                previous[layer] = set(indices)
    layer_rows = []
    for (stage, layer), value in sorted(layers.items()):
        gaps = value["intervals"]
        counts = [value["counts"][index] for index in range(512)]
        layer_rows.append({
            "stage": stage, "layer": layer, "layer_events": value["n_events"],
            "replacements": sum(counts), "unique_indices": sum(n > 0 for n in counts),
            "min_replacements_per_index": min(counts), "median_replacements_per_index": quantile(counts, .5),
            "max_replacements_per_index": max(counts),
            "n_repeat_intervals": len(gaps), "interval_p10": quantile(gaps, .1),
            "interval_median": quantile(gaps, .5), "interval_p90": quantile(gaps, .9),
            "fraction_intervals_le25": mean(gap <= 25 for gap in gaps) if gaps else None,
            "fraction_selected_again_next_layer_event": value["consecutive_repeat"] / value["consecutive_denominator"],
        })
    q_rows = []
    for stage, values in sorted(perturbations.items()):
        means, maxima = zip(*values)
        q_rows.append({"stage": stage, "events": len(values),
                       "fraction_exact_zero_q_change": mean(value == 0 for value in maxima),
                       "mean_abs_q_change_average": mean(means),
                       "mean_abs_q_change_median": quantile(means, .5),
                       "mean_abs_q_change_p90": quantile(means, .9),
                       "max_abs_q_change_p99": quantile(maxima, .99),
                       "max_abs_q_change_largest": max(maxima)})
    return layer_rows, q_rows


def retention_rows(run):
    endpoints = {}
    with (run / "evaluation/scalars.csv").open() as stream:
        for row in csv.DictReader(stream):
            if int(row["stage_step"]) != 100002:
                continue
            metric = row["metric"]
            if metric.startswith("phase-") and metric.endswith("/mean_regret"):
                task = int(metric.split("/")[0].split("-")[1])
                endpoints[(int(row["stage_index"]) + 1, task)] = float(row["value"])
    rows = []
    for (stage, task), regret in sorted(endpoints.items()):
        if task >= stage:
            continue
        initial = endpoints[(task, task)]
        best = min(endpoints[(age, task)] for age in range(task, stage + 1))
        rows.append({"stage": stage, "old_task": task, "regret": regret,
                     "own_stage_endpoint": initial,
                     "regret_increase_from_own_stage": regret - initial,
                     "regret_increase_from_best_endpoint": regret - best})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    layers, perturbations, retention, sources = [], [], [], []
    for method in ("none", "redo", "cbp"):
        for seed in (1, 2, 3):
            run = args.parent / f"ftn7-wide-recycling-20261215-{method}-s{seed}"
            summary = json.loads((run / "summary.json").read_text())
            manifest = json.loads((run / "manifest.json").read_text())
            if manifest["status"] != "completed":
                raise ValueError(f"Incomplete source: {run}")
            artifacts = {item["path"]: item["sha256"] for item in manifest["artifacts"]}
            hashes = {}
            for relative in ("train/events.jsonl", "evaluation/scalars.csv", "summary.json"):
                actual_hash = sha256_file(run / relative)
                if actual_hash != artifacts.get(relative):
                    raise ValueError(f"Changed input: {run / relative}")
                hashes[relative] = actual_hash
            sources.append({"run": str(run), "inputs": hashes})
            layer_rows, q_rows = event_statistics(run / "train/events.jsonl")
            for layer, total in enumerate(summary["recycling"]["replaced_per_layer"], 1):
                actual = sum(row["replacements"] for row in layer_rows if row["layer"] == layer)
                if actual != total:
                    raise ValueError(f"Event totals disagree for {run}, layer {layer}: {actual} != {total}")
            meta = {"method": method, "seed": seed}
            layers.extend({**meta, **row} for row in layer_rows)
            perturbations.extend({**meta, **row} for row in q_rows)
            retention.extend({**meta, **row} for row in retention_rows(run))
            print(f"Read {method} seed {seed}", flush=True)
    write_table(args.output / "event-recurrence.csv", layers)
    write_table(args.output / "event-q-change.csv", perturbations)
    write_table(args.output / "old-task-retention.csv", retention)
    provenance = {"status": "completed", "sources": sources,
                  "analysis_source_sha256": sha256_file(Path(__file__)),
                  "outputs": {p.name: sha256_file(p) for p in args.output.iterdir() if p.is_file()}}
    (args.output / "manifest.json").write_text(json.dumps(provenance, indent=2, allow_nan=False))
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
