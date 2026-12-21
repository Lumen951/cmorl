"""Read-only snapshot audit of CBP unit maturity signals.

This script does not train, modify checkpoints, or evaluate policies. It reads
trusted stage snapshots from the FTN-7 maturity sweep and reports per-unit
outgoing recovery, incoming-weight Adam second-moment mass, and how several
candidate maturity gates would narrow the native CBP candidate pool.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import tomllib

import torch

from cmorl.core3_probe import restore_agent
from cmorl.plasticity import relative_gate
from cmorl.tracking import config_digest

MATURITIES = (20, 100, 500, 1000, 5000)
SEEDS = (1, 2, 3)
STAGES = (4, 5)
AGE_BINS = ((0, 0), (1, 5), (6, 20), (21, 50), (51, 100), (101, 500),
            (501, 2000), (2001, 10000), (10001, 10**12))
OUTGOING_FRACTIONS = (0.1, 0.25)
ADAM_FRACTIONS = (0.01, 0.1)


def run_name(maturity, seed):
    return f"ftn7-wide-maturity-20261216-mat{maturity}-s{seed}"


def load_snapshot(run, maturity, seed, stage):
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest.get("status") != "completed":
        raise ValueError(f"Incomplete run: {run}")
    config = tomllib.loads((run / "config.resolved.toml").read_text())
    if config_digest(config) != manifest["config_sha256"]:
        raise ValueError(f"Changed resolved config: {run}")
    recycling = config["recycling"]
    if (recycling["method"] != "cbp" or config["seed"] != seed
            or recycling["maturity"] != maturity or recycling.get("age_correction", False)):
        raise ValueError(f"Unexpected run identity: {run}")
    path = run / f"checkpoints/stage-{stage - 1:02d}.pt"
    record = next(item for item in manifest["artifacts"]
                  if item["path"] == str(path.relative_to(run)))
    if sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Changed checkpoint: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["stage_count"] != stage:
        raise ValueError(f"Checkpoint stage mismatch: {path}")
    agent = restore_agent(state, device="cpu")
    return agent, path, record["sha256"]


def positive_median(values):
    positive = values[values > 0]
    return float(positive.median()) if len(positive) else None


def ratios(values, reference):
    if reference is None:
        return [float("nan")] * len(values)
    return [float(value) / reference for value in values]


def unit_signals(agent, layer_index):
    layer = agent.q.shared.layers[layer_index]
    age = agent.recycler.ages[layer_index].cpu()
    utility = agent.recycler.utilities[layer_index].cpu()
    outgoing = sum(consumer.weight.abs().sum(0) for consumer in agent.q.consumers(layer_index)).cpu()
    moments = agent.q_optimizer.state.get(layer.weight, {}).get("exp_avg_sq")
    adam_v = (moments.detach().float().norm(dim=1).cpu()
              if moments is not None else torch.zeros_like(outgoing))
    return {"age": age, "utility": utility, "outgoing": outgoing, "adam_v": adam_v}


def gate_rows(agent, maturity, seed, stage, run):
    rows = []
    for layer_index in range(len(agent.q.shared.layers)):
        signals = unit_signals(agent, layer_index)
        age, outgoing, adam_v = signals["age"], signals["outgoing"], signals["adam_v"]
        age_eligible = age > maturity
        out_masks = {fraction: relative_gate(outgoing, fraction) for fraction in OUTGOING_FRACTIONS}
        adam_masks = {fraction: relative_gate(adam_v, fraction) for fraction in ADAM_FRACTIONS}
        row = {"run": run, "maturity": maturity, "seed": seed, "stage": stage,
               "layer": layer_index, "n_units": int(len(age)),
               "age_eligible": int(age_eligible.sum()),
               "replaced_until_snapshot": int(agent.recycler.replaced[layer_index])}
        for fraction, mask in out_masks.items():
            row[f"pass_out_{fraction}"] = int((age_eligible & mask).sum())
            row[f"excluded_out_{fraction}"] = int((age_eligible & ~mask).sum())
        for fraction, mask in adam_masks.items():
            row[f"pass_adam_{fraction}"] = int((age_eligible & mask).sum())
            row[f"excluded_adam_{fraction}"] = int((age_eligible & ~mask).sum())
        both = out_masks[0.25] & adam_masks[0.1]
        row["pass_both_out0.25_adam0.1"] = int((age_eligible & both).sum())
        row["excluded_both_out0.25_adam0.1"] = int((age_eligible & ~both).sum())
        rows.append(row)
    return rows


def bucket_rows(agent, maturity, seed, stage, run):
    rows = []
    for layer_index in range(len(agent.q.shared.layers)):
        signals = unit_signals(agent, layer_index)
        age, utility = signals["age"], signals["utility"]
        out_ref = positive_median(signals["outgoing"])
        adam_ref = positive_median(signals["adam_v"])
        out_ratio = ratios(signals["outgoing"], out_ref)
        adam_ratio = ratios(signals["adam_v"], adam_ref)
        for low, high in AGE_BINS:
            indices = [i for i, value in enumerate(age.tolist()) if low <= value <= high]
            if not indices:
                continue
            out_values = [out_ratio[i] for i in indices if out_ratio[i] == out_ratio[i]]
            adam_values = [adam_ratio[i] for i in indices if adam_ratio[i] == adam_ratio[i]]
            utility_values = [float(utility[i]) for i in indices]
            row = {"run": run, "maturity": maturity, "seed": seed, "stage": stage,
                   "layer": layer_index, "age_low": low, "age_high": high,
                   "n_units": len(indices),
                   "median_age": float(age[indices].float().median()),
                   "median_outgoing_ratio": median(out_values) if out_values else None,
                   "median_adam_v_ratio": median(adam_values) if adam_values else None,
                   "median_utility": median(utility_values),
                   "zero_outgoing_fraction": sum(1 for i in indices
                                                 if float(signals["outgoing"][i]) == 0) / len(indices)}
            rows.append(row)
    return rows


def summarize_buckets(rows):
    groups = {}
    for row in rows:
        key = (row["maturity"], row["layer"], row["age_low"], row["age_high"])
        groups.setdefault(key, []).append(row)
    summary = []
    for (maturity, layer, low, high), items in sorted(groups.items()):
        n = sum(item["n_units"] for item in items)
        def weighted(metric):
            values = [(item[metric], item["n_units"]) for item in items if item[metric] is not None]
            if not values:
                return None
            return sum(value * size for value, size in values) / sum(size for _, size in values)
        summary.append({"maturity": maturity, "layer": layer, "age_low": low, "age_high": high,
                        "runs": len(items), "n_units": n,
                        "mean_of_run_medians_outgoing_ratio": weighted("median_outgoing_ratio"),
                        "mean_of_run_medians_adam_v_ratio": weighted("median_adam_v_ratio"),
                        "mean_of_run_medians_utility": weighted("median_utility"),
                        "mean_zero_outgoing_fraction": weighted("zero_outgoing_fraction")})
    return summary


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Output exists: {args.output}")
    args.output.mkdir(parents=True)
    gates, buckets, provenance = [], [], []
    for maturity in MATURITIES:
        for seed in SEEDS:
            for stage in STAGES:
                name = run_name(maturity, seed)
                agent, path, digest = load_snapshot(args.runs_root / name, maturity, seed, stage)
                gates.extend(gate_rows(agent, maturity, seed, stage, name))
                buckets.extend(bucket_rows(agent, maturity, seed, stage, name))
                provenance.append({"run": name, "seed": seed, "maturity": maturity,
                                   "stage": stage,
                                   "checkpoint": f"{name}/checkpoints/stage-{stage - 1:02d}.pt",
                                   "checkpoint_sha256": digest})
                print(f"Audited {name} stage {stage}", flush=True)
    write_csv(args.output / "gate-summary.csv", gates)
    write_csv(args.output / "age-buckets.csv", buckets)
    write_csv(args.output / "age-buckets-summary.csv", summarize_buckets(buckets))
    (args.output / "provenance.json").write_text(
        json.dumps({"purpose": "read_only_snapshot_maturity_signal_audit",
                    "source_files": {"scripts/analyze_cbp_maturity_signals.py":
                                     sha256(Path(__file__).read_bytes()).hexdigest()},
                    "checkpoints": provenance}, indent=2, allow_nan=False))
    print(f"Wrote audit outputs to {args.output}")


if __name__ == "__main__":
    main()
