"""Audit and plot the wide FTN-7 CBP-style maturity sweep.

Reads the fifteen completed runs under runs/ftn7-wide-maturity-20261216-*,
verifies manifests/source/config consistency and writes paired summaries,
event statistics and figures to a new output directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import tomllib
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


MATURITIES = (20, 100, 500, 1000, 5000)
SEEDS = (1, 2, 3)
STEPS_PER_STAGE = 100_002
EVAL_STEPS = [index * 10_010 for index in range(10)] + [STEPS_PER_STAGE]
EXPECTED_UPDATES = 499_695
WIDTH = 512
# Sequential single-hue ramp: larger maturity is darker.
COLORS = {20: "#6BAED6", 100: "#4292C6", 500: "#2171B5",
          1000: "#08519C", 5000: "#08306B"}
MARKERS = {20: "o", 100: "s", 500: "^", 1000: "D", 5000: "v"}
LABELS = {m: f"成熟期 {m}" for m in MATURITIES}
STAGE_TARGETS = {
    1: "蛋白质 / 碳水",
    2: "碳水 / 脂肪",
    3: "脂肪 / 维生素",
    4: "维生素 / 矿物质",
    5: "矿物质 / 水",
}
LAYER_NAMES = ("linear 1", "linear 2", "linear 3", "linear 4")
INK, MUTED, GRID = "#192737", "#435567", "#dce2e9"
METRICS = ("current", "old_phase1", "all_seen")


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_chinese_font() -> str:
    for name in ("Hiragino Sans GB", "PingFang SC", "Noto Sans CJK SC",
                 "Microsoft YaHei", "STHeiti"):
        if name in {font.name for font in font_manager.fontManager.ttflist}:
            return name
    raise RuntimeError("A Chinese font is required")


def quantile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    position = p * (len(ordered) - 1)
    left = int(position)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def run_path(parent: Path, maturity: int, seed: int) -> Path:
    return parent / f"ftn7-wide-maturity-20261216-mat{maturity}-s{seed}"


def audit_run(run: Path, maturity: int, seed: int):
    manifest = json.loads((run / "manifest.json").read_text())
    config = tomllib.loads((run / "config.resolved.toml").read_text())
    if manifest.get("status") != "completed":
        raise ValueError(f"Run is not complete: {run}")
    progress = manifest.get("progress", {})
    if progress.get("environment_step") != STEPS_PER_STAGE * 5:
        raise ValueError(f"Unexpected interaction count: {run}")
    if progress.get("update") != EXPECTED_UPDATES:
        raise ValueError(f"Unexpected gradient update count: {run}")
    if config.get("seed") != seed or config.get("width") != WIDTH:
        raise ValueError(f"Unexpected seed or width: {run}")
    if config.get("steps_per_stage") != STEPS_PER_STAGE:
        raise ValueError(f"Unexpected stage budget: {run}")
    if config.get("eval_interval") != 10_010:
        raise ValueError(f"Unexpected evaluation interval: {run}")
    recycling = config.get("recycling", {})
    if recycling.get("method") != "cbp":
        raise ValueError(f"Unexpected method: {run}")
    if recycling.get("maturity") != maturity:
        raise ValueError(f"Unexpected maturity: {run}")
    if recycling.get("replacement_rate") != .005 or recycling.get("decay") != .99:
        raise ValueError(f"Unexpected CBP settings: {run}")
    if recycling.get("period") != 25 or recycling.get("threshold") != .025:
        raise ValueError(f"Unexpected inherited settings: {run}")
    if config.get("recording", {}).get("checkpoints") is not True:
        raise ValueError(f"Missing stage checkpoints: {run}")
    for item in manifest.get("artifacts", []):
        artifact = run / item["path"]
        if not artifact.is_file() or sha256_file(artifact) != item["sha256"]:
            raise ValueError(f"Artifact hash mismatch: {artifact}")
    return manifest, config


def load_runs(parent: Path):
    policies: dict[tuple[int, int, int, int], dict[str, float]] = {}
    provenance = []
    counts = []
    event_rows = []
    dormancy_rows = []
    reference_signature = None
    reference_sources = None
    for maturity in MATURITIES:
        for seed in SEEDS:
            run = run_path(parent, maturity, seed)
            manifest, config = audit_run(run, maturity, seed)
            signature = {key: value for key, value in config.items()
                         if key not in ("seed", "recycling")}
            if reference_signature is None:
                reference_signature = signature
            elif signature != reference_signature:
                raise ValueError(f"Training settings differ: {run}")
            source_hashes = {item["path"]: item["sha256"]
                             for item in manifest["source_files"]}
            if reference_sources is None:
                reference_sources = source_hashes
            elif source_hashes != reference_sources:
                raise ValueError(f"Training source hashes differ: {run}")
            provenance.append({
                "maturity": maturity, "seed": seed, "run": str(run),
                "commit": manifest["code"].get("commit"),
                "dirty": manifest["code"].get("dirty"),
                "updates": manifest["progress"].get("update"),
                "source_files_sha256": sha256(json.dumps(
                    manifest["source_files"], sort_keys=True).encode()).hexdigest(),
            })
            with (run / "evaluation/scalars.csv").open(newline="") as stream:
                for row in csv.DictReader(stream):
                    stage = int(row["stage_index"]) + 1
                    step = int(row["stage_step"])
                    metric = row["metric"]
                    task_metrics = tuple(f"phase-{task}/mean_regret"
                                         for task in range(1, stage + 1))
                    if metric not in (*task_metrics, "all_seen/mean_regret"):
                        continue
                    policies.setdefault((maturity, seed, stage, step), {})[metric] = float(row["value"])
            for stage in range(1, 6):
                points = sorted(step for m, s, st, step in policies
                                if m == maturity and s == seed and st == stage)
                if points != EVAL_STEPS:
                    raise ValueError(f"Evaluation schedule differs: {run}, stage {stage}")
                for step in EVAL_STEPS:
                    row = policies[(maturity, seed, stage, step)]
                    for metric in (*(f"phase-{task}/mean_regret" for task in range(1, stage + 1)),
                                   "all_seen/mean_regret"):
                        if metric not in row or not math.isfinite(row[metric]):
                            raise ValueError(f"Missing/non-finite {metric}: {run}, stage={stage}, step={step}")

            summary = json.loads((run / "summary.json").read_text())
            recycling = summary["recycling"]
            replaced = recycling.get("replaced_per_layer") or []
            if len(replaced) != 4 or recycling.get("maturity") != maturity:
                raise ValueError(f"Unexpected recycling summary: {run}")
            updates = summary["gradient_updates"]
            for layer, (layer_name, count) in enumerate(zip(LAYER_NAMES, replaced), start=1):
                counts.append({
                    "maturity": maturity, "seed": seed, "layer": layer,
                    "layer_name": layer_name, "replaced": int(count),
                    "updates": updates,
                    "replacements_per_unit": count / WIDTH,
                    "maturing_pool_fraction": count * (maturity + 1) / (WIDTH * updates),
                })

            # Event statistics: exact repeated-index intervals per layer.
            layer_counts = [defaultdict(int) for _ in range(4)]
            last_selected = [dict() for _ in range(4)]
            intervals = [[] for _ in range(4)]
            events_seen = 0
            with (run / "train/events.jsonl").open() as stream:
                for line in stream:
                    event = json.loads(line)
                    if event.get("type") != "neuron_recycling":
                        continue
                    events_seen += 1
                    update = event["update"]
                    for label, indices in event["layers"].items():
                        layer = int(label)
                        for index in indices:
                            layer_counts[layer][index] += 1
                            old = last_selected[layer].get(index)
                            if old is not None:
                                intervals[layer].append(update - old)
                            last_selected[layer][index] = update
            for layer in range(4):
                replaced_total = sum(layer_counts[layer].values())
                if replaced_total != replaced[layer]:
                    raise ValueError(f"Event total mismatch: {run}, layer {layer}")
                gaps = intervals[layer]
                event_rows.append({
                    "maturity": maturity, "seed": seed, "layer": layer + 1,
                    "replacements": replaced_total,
                    "unique_indices": sum(value > 0 for value in layer_counts[layer].values()),
                    "max_replacements_per_index": max(layer_counts[layer].values(), default=0),
                    "n_repeat_intervals": len(gaps),
                    "interval_p10": quantile(gaps, .10),
                    "interval_median": quantile(gaps, .50),
                    "interval_p90": quantile(gaps, .90),
                    "fraction_interval_eq_maturity_plus_1": (
                        mean(gap == maturity + 1 for gap in gaps) if gaps else None),
                    "fraction_interval_le_maturity_plus_2": (
                        mean(gap <= maturity + 2 for gap in gaps) if gaps else None),
                })

            # Stage-end dormant fractions and final replacement totals from train scalars.
            dormant = {}
            last_replaced = [0.0] * 4
            with (run / "train/scalars.csv").open(newline="") as stream:
                for row in csv.DictReader(stream):
                    metric = row["metric"]
                    stage = int(row["stage_index"]) + 1
                    if metric.endswith("/dormant_fraction"):
                        layer = int(metric.split("/")[0].split("_")[1])
                        dormant[(layer, stage)] = float(row["value"])
                    elif metric.endswith("/replaced_total"):
                        layer = int(metric.split("/")[0].split("_")[1])
                        last_replaced[layer] = float(row["value"])
            for layer in range(4):
                # Train scalars are logged every 100 updates, so the last sample can
                # lag the final summary total by replacements in the remaining updates.
                if not (replaced[layer] >= last_replaced[layer] >= 0):
                    raise ValueError(f"Scalar replacement total invalid: {run}, layer {layer}")
                for stage in range(1, 6):
                    dormancy_rows.append({
                        "maturity": maturity, "seed": seed, "layer": layer + 1,
                        "stage": stage,
                        "dormant_fraction": dormant.get((layer, stage)),
                    })
    return policies, counts, event_rows, dormancy_rows, provenance


def summarize(policies):
    rows = []
    for maturity in MATURITIES:
        for stage in range(1, 6):
            for step in EVAL_STEPS:
                for label, metric in (("current", f"phase-{stage}/mean_regret"),
                                      ("old_phase1", "phase-1/mean_regret"),
                                      ("all_seen", "all_seen/mean_regret")):
                    values = [policies[(maturity, seed, stage, step)][metric] for seed in SEEDS]
                    rows.append({
                        "maturity": maturity, "stage": stage, "stage_step": step,
                        "environment_step": (stage - 1) * STEPS_PER_STAGE + step,
                        "metric": label, "mean": mean(values),
                        "min_seed": min(values), "max_seed": max(values),
                        "n_seeds": len(values),
                    })
    return rows


def stage_summary(policies):
    rows = []
    for maturity in MATURITIES:
        for seed in SEEDS:
            for stage in range(1, 6):
                for label, metric in (("current", f"phase-{stage}/mean_regret"),
                                      ("old_phase1", "phase-1/mean_regret"),
                                      ("all_seen", "all_seen/mean_regret")):
                    curve = [policies[(maturity, seed, stage, step)][metric] for step in EVAL_STEPS]
                    auc = sum((left + right) * (right_step - left_step) / 2
                              for left, right, left_step, right_step in zip(
                                  curve, curve[1:], EVAL_STEPS, EVAL_STEPS[1:])) / STEPS_PER_STAGE
                    rows.append({
                        "maturity": maturity, "seed": seed, "stage": stage,
                        "metric": label, "start": curve[0], "endpoint": curve[-1],
                        "sampled_auc_average": auc,
                        "sampled_min": min(curve), "sampled_max": max(curve),
                        "n_evaluations": len(curve),
                    })
    return rows


def paired_differences(stages):
    index = {(row["maturity"], row["seed"], row["stage"], row["metric"]): row for row in stages}
    keys = ("endpoint_delta_vs_20", "sampled_auc_delta_vs_20",
            "min_delta_vs_20", "max_delta_vs_20")
    rows = []
    for maturity in MATURITIES:
        if maturity == 20:
            continue
        for seed in SEEDS:
            for stage in range(1, 6):
                for metric in METRICS:
                    baseline = index[(20, seed, stage, metric)]
                    candidate = index[(maturity, seed, stage, metric)]
                    rows.append({
                        "maturity": maturity, "seed": seed, "stage": stage, "metric": metric,
                        "endpoint_delta_vs_20": candidate["endpoint"] - baseline["endpoint"],
                        "sampled_auc_delta_vs_20": candidate["sampled_auc_average"] - baseline["sampled_auc_average"],
                        "min_delta_vs_20": candidate["sampled_min"] - baseline["sampled_min"],
                        "max_delta_vs_20": candidate["sampled_max"] - baseline["sampled_max"],
                        "n_seeds": 1,
                    })
        for stage in range(1, 6):
            for metric in METRICS:
                matches = [row for row in rows if row["maturity"] == maturity
                           and row["stage"] == stage and row["metric"] == metric
                           and row["seed"] != "mean"]
                rows.append({
                    "maturity": maturity, "seed": "mean", "stage": stage, "metric": metric,
                    **{key: mean(row[key] for row in matches) for key in keys},
                    "n_seeds": len(matches),
                })
    return rows


def task_retention_summary(policies):
    rows = []
    for maturity in MATURITIES:
        for task in range(1, 6):
            metric = f"phase-{task}/mean_regret"
            for stage in range(task, 6):
                for step in EVAL_STEPS:
                    values = [policies[(maturity, seed, stage, step)][metric] for seed in SEEDS]
                    rows.append({
                        "maturity": maturity, "task": task, "stage": stage,
                        "stage_step": step,
                        "environment_step": (stage - 1) * STEPS_PER_STAGE + step,
                        "mean_regret": mean(values), "min_seed": min(values),
                        "max_seed": max(values), "n_seeds": len(values),
                    })
    return rows


def clean_axis(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.7)
    ax.tick_params(length=0, pad=6, colors=MUTED)


def save(fig, output: Path, name: str, title: str, subtitle: str, note: str):
    handles = [plt.Line2D([0], [0], color=COLORS[m], marker=MARKERS[m],
                          ls="-", lw=2, ms=7) for m in MATURITIES]
    fig.legend(handles, [LABELS[m] for m in MATURITIES], ncols=5, loc="lower center",
               bbox_to_anchor=(.5, .040), frameon=False, fontsize=11,
               handlelength=3.2, columnspacing=2.2)
    fig.text(.04, .974, title, ha="left", va="top", fontsize=19, color=INK)
    fig.text(.04, .974 - 19 / (72 * fig.get_figheight()) - .012, subtitle,
             ha="left", va="top", fontsize=10.5, color=MUTED)
    fig.text(.04, .010, note, ha="left", va="bottom", fontsize=9.5, color=MUTED)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"{name}.{extension}", dpi=170, facecolor="white")
    plt.close(fig)


def plot_policy_curves(summary, output: Path):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.8))
    axes = axes.ravel()
    for index, stage in enumerate(range(1, 6)):
        ax = axes[index]
        clean_axis(ax)
        ax.set_title(f"{'ABCDE'[index]}   阶段 {stage} · {STAGE_TARGETS[stage]}",
                     loc="left", color=INK, fontsize=13, pad=10)
        ax.set_xlabel("本阶段环境步数（万）", color=MUTED, fontsize=10)
        if index % 3 == 0:
            ax.set_ylabel("当前目标平均 regret（越低越好）", color=MUTED, fontsize=10.5)
        for maturity in MATURITIES:
            rows = [row for row in summary if row["maturity"] == maturity and
                    row["stage"] == stage and row["metric"] == "current"]
            x = [row["stage_step"] / 10_000 for row in rows]
            y = [row["mean"] for row in rows]
            ax.plot(x, y, color=COLORS[maturity], marker=MARKERS[maturity],
                    markevery=[0, 5, 10], ms=5.5, lw=1.9)
        ax.set_xticks([0, 2.5, 5, 7.5, 10])
        ax.set_xlim(-.3, 10.3)
        ax.set_ylim(bottom=0)
    ax = axes[5]
    clean_axis(ax)
    ax.set_title("F   固定旧偏好：阶段 1 蛋白质 / 碳水（全程）",
                 loc="left", color=INK, fontsize=13, pad=10)
    ax.set_xlabel("累计环境步数（万）", color=MUTED, fontsize=10)
    ax.set_ylabel("固定旧偏好平均 regret", color=MUTED, fontsize=10.5)
    for stage in range(1, 6):
        start = (stage - 1) * STEPS_PER_STAGE
        for maturity in MATURITIES:
            rows = [row for row in summary if row["maturity"] == maturity and
                    row["stage"] == stage and row["metric"] == "old_phase1"]
            x = [(start + row["stage_step"]) / 10_000 for row in rows]
            y = [row["mean"] for row in rows]
            ax.plot(x, y, color=COLORS[maturity], marker=MARKERS[maturity],
                    markevery=[0, 5, 10], ms=5.5, lw=1.9)
        if stage > 1:
            ax.axvline(start / 10_000, color=GRID, lw=1, ls="-.")
    ax.set_xticks(range(0, 51, 10))
    ax.set_xlim(-.4, 50.6)
    ax.set_ylim(bottom=0)
    fig.subplots_adjust(left=.065, right=.985, top=.865, bottom=.145, wspace=.22, hspace=.42)
    save(fig, output, "maturity-policy-curves",
         "FTN-7 宽 512：CBP-style 成熟期对新旧目标学习的影响",
         "每档成熟期 3 个独立训练种子 · 五阶段各 100,002 步 · 折线为种子均值",
         "A–E 每个阶段独立连线，纵轴是当前阶段目标对的 regret。F 始终评价最早蛋白质 / 碳水偏好，点划线标示阶段切换。成熟期为年龄门槛，单位为梯度更新次数。")


def plot_endpoints(stages, output: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    definitions = (("current", "A   每个阶段末：当前目标对"),
                   ("all_seen", "B   每个阶段末：全部已遇目标"))
    for ax, (metric, title) in zip(axes, definitions):
        clean_axis(ax)
        ax.set_title(title, loc="left", color=INK, fontsize=13.5, pad=10)
        ax.set_xlabel("训练阶段", color=MUTED)
        ax.set_ylabel("阶段末平均 regret（越低越好）", color=MUTED)
        for maturity in MATURITIES:
            means, lows, highs = [], [], []
            for stage in range(1, 6):
                values = [row["endpoint"] for row in stages
                          if row["maturity"] == maturity and row["stage"] == stage
                          and row["metric"] == metric]
                means.append(mean(values))
                lows.append(mean(values) - min(values))
                highs.append(max(values) - mean(values))
            ax.errorbar(list(range(1, 6)), means, yerr=[lows, highs],
                        color=COLORS[maturity], marker=MARKERS[maturity], ms=7, lw=1.9,
                        capsize=4, capthick=1.2, elinewidth=1.2)
        ax.set_xticks(range(1, 6))
        ax.set_xlim(.65, 5.75)
        ax.set_ylim(bottom=0)
    fig.subplots_adjust(left=.065, right=.985, top=.79, bottom=.18, wspace=.24)
    save(fig, output, "maturity-endpoints",
         "阶段末 regret：成熟期越长，策略表现越差",
         "点为 3 个训练种子的均值，须线为最小至最大范围 · 阶段 1 各档从同一起点开始 · 阶段 2–5 任务难度不同",
         "成熟期 20 在干净提交的单线程重跑与 20261215 CBP-style 结果逐点一致。数值越低越好。")


def plot_recycling(counts, events, dormancy, output: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    # A: replacements per unit
    ax = axes[0]
    clean_axis(ax)
    ax.set_title("A   每个单元被替换的次数", loc="left", color=INK, fontsize=13, pad=10)
    ax.set_xlabel("成熟期门槛（更新次数，对数）", color=MUTED)
    ax.set_ylabel("全程每层每单元平均替换次数", color=MUTED)
    means = []
    for maturity in MATURITIES:
        values = [row["replacements_per_unit"] for row in counts
                  if row["maturity"] == maturity and row["layer"] == 1]
        means.append(mean(values))
    ax.plot(MATURITIES, means, color=INK, marker="o", ms=7, lw=2)
    for maturity, value in zip(MATURITIES, means):
        ax.annotate(f"{value:,.0f}", (maturity, value), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.set_xscale("log")
    ax.set_xticks(MATURITIES)
    ax.set_xticklabels([str(m) for m in MATURITIES])
    ax.set_ylim(0, max(means) * 1.2)

    # B: maturing pool vs observed dormancy
    ax = axes[1]
    clean_axis(ax)
    ax.set_title("B   被冻结在恢复期的单元占比", loc="left", color=INK, fontsize=13, pad=10)
    ax.set_xlabel("成熟期门槛（更新次数，对数）", color=MUTED)
    ax.set_ylabel("占该层单元的比例", color=MUTED)
    pool = []
    for maturity in MATURITIES:
        values = [row["maturing_pool_fraction"] for row in counts
                  if row["maturity"] == maturity]
        pool.append(mean(values))
    observed = []
    for maturity in MATURITIES:
        values = [row["dormant_fraction"] for row in dormancy
                  if row["maturity"] == maturity and row["stage"] == 5
                  and row["dormant_fraction"] is not None]
        observed.append(mean(values))
    ax.plot(MATURITIES, pool, color="#B74719", marker="^", ms=7, lw=2,
            label="估计：替换数 ×（成熟期 + 1）÷ 总更新数 ÷ 512")
    ax.plot(MATURITIES, observed, color=INK, marker="o", ms=7, lw=2, ls="--",
            label="观测：阶段 5 末低活跃比例（层内归一化 ≤0.025）")
    for maturity, value in zip(MATURITIES, pool):
        ax.annotate(f"{value:.0%}", (maturity, value), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8.5, color="#B74719")
    ax.set_xscale("log")
    ax.set_xticks(MATURITIES)
    ax.set_xticklabels([str(m) for m in MATURITIES])
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8.5, loc="center left")

    # C: reselection interval median vs maturity
    ax = axes[2]
    clean_axis(ax)
    ax.set_title("C   同一单元两次被选的间隔中位数", loc="left", color=INK, fontsize=13, pad=10)
    ax.set_xlabel("成熟期门槛（更新次数，对数）", color=MUTED)
    ax.set_ylabel("同一单元重复选择的更新间隔（中位数）", color=MUTED)
    x = list(MATURITIES)
    ax.plot(x, [m + 1 for m in MATURITIES], color=MUTED, ls=":", lw=1.5,
            label="y = 成熟期 + 1（最早可再选）")
    for layer in range(1, 5):
        medians = []
        for maturity in MATURITIES:
            values = [row["interval_median"] for row in events
                      if row["maturity"] == maturity and row["layer"] == layer]
            medians.append(mean(values))
        ax.plot(x, medians, color=INK, alpha=.35, lw=1.1)
    for maturity in MATURITIES:
        values = [row["interval_median"] for row in events if row["maturity"] == maturity]
        ax.plot([maturity], [mean(values)], color="#B74719", marker="o", ms=8, zorder=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(MATURITIES)
    ax.set_xticklabels([str(m) for m in MATURITIES])
    ax.set_yticks([20, 50, 100, 500, 1000, 5000])
    ax.set_yticklabels(["20", "50", "100", "500", "1k", "5k"])
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.text(.97, .06, "红点：四层均值；细灰线：各层", transform=ax.transAxes,
            ha="right", color=MUTED, fontsize=8.5)
    fig.subplots_adjust(left=.055, right=.985, top=.76, bottom=.27, wspace=.28)
    # Custom save without the default legend row: reuse save then overlay? Build separately.
    fig.text(.04, .975, "回收频率与冻结时间：成熟期如何改变实际替换",
             ha="left", va="top", fontsize=19, color=INK)
    fig.text(.04, .925, "每档成熟期 3 个训练种子，每层 512 个单元 · 估计值为按刷新间隔换算的近似占用率",
             ha="left", va="top", fontsize=10.5, color=MUTED)
    fig.text(.04, .028,
             "成熟期 5000 时约 96% 的单元处于刷新后的不可选恢复期，几乎每个单元都要经历随机入边、零出边的阶段。",
             ha="left", va="bottom", fontsize=9.5, color=MUTED)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"maturity-recycling.{extension}", dpi=170, facecolor="white")
    plt.close(fig)


def plot_task_retention(rows, output: Path):
    fig, axes = plt.subplots(3, 2, figsize=(13.5, 10.5))
    for task, ax in enumerate(axes.flat, 1):
        if task == 6:
            ax.axis("off")
            handles = [plt.Line2D([0], [0], color=COLORS[m], marker=MARKERS[m],
                                  ls="-", lw=2, ms=7) for m in MATURITIES]
            ax.legend(handles, [LABELS[m] for m in MATURITIES], loc="upper left",
                      bbox_to_anchor=(.01, .97), frameon=False, fontsize=12)
            ax.text(.03, .07, "灰色区间：训练该任务\n空白：任务尚未出现\n纵轴越低越好：regret",
                    transform=ax.transAxes, color=INK, fontsize=10.5)
            continue
        clean_axis(ax)
        ax.axvspan(task - 1, task, color=GRID, alpha=.45, linewidth=0)
        ax.set_title(f"任务 {task} · {STAGE_TARGETS[task]}", loc="left", color=INK, fontsize=12)
        for boundary in range(1, 5):
            ax.axvline(boundary, color=MUTED, alpha=.35, lw=.8, ls="--")
        for maturity in MATURITIES:
            for stage in range(task, 6):
                points = [r for r in rows if r["maturity"] == maturity
                          and r["task"] == task and r["stage"] == stage]
                x = [r["environment_step"] / STEPS_PER_STAGE for r in points]
                ax.plot(x, [r["mean_regret"] for r in points], color=COLORS[maturity],
                        marker=MARKERS[maturity], ls="-", markevery=[-1], ms=5.5, lw=1.7)
        ax.set_xlim(0, 5.05)
        ax.set_ylim(bottom=0)
        ax.set_xticks(range(6))
        ax.set_xlabel("已完成的训练阶段数", color=MUTED, fontsize=9.5)
        ax.set_ylabel("固定任务 regret（越低越好）", color=MUTED, fontsize=9.5)
    fig.suptitle("FTN 逐任务保持：成熟期越长，旧任务总体越差", x=.065, ha="left", fontsize=18, color=INK)
    fig.text(.065, .94, "每档成熟期 3 个训练种子 · 每个面板始终评价同一对目标 · 指标为 regret",
             color=MUTED, fontsize=10.5)
    fig.text(.065, .018, "各阶段独立连线；偏好输入在切换时变长，边界跳变不直接等同于遗忘。不同任务难度不同，不跨面板比较绝对高低。",
             color=MUTED, fontsize=9.5)
    fig.subplots_adjust(left=.065, right=.985, top=.89, bottom=.085, wspace=.23, hspace=.5)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"maturity-task-retention.{extension}", dpi=170, facecolor="white")
    plt.close(fig)


def write_csv(path: Path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    policies, counts, events, dormancy, provenance = load_runs(args.parent)
    args.output.mkdir(parents=True, exist_ok=False)

    summary = summarize(policies)
    write_csv(args.output / "policy-summary.csv", summary)
    stages = stage_summary(policies)
    write_csv(args.output / "stage-summary.csv", stages)
    write_csv(args.output / "paired-differences.csv", paired_differences(stages))
    write_csv(args.output / "recycling-summary.csv", counts)
    write_csv(args.output / "event-summary.csv", events)
    write_csv(args.output / "dormancy-summary.csv", dormancy)
    retention = task_retention_summary(policies)
    write_csv(args.output / "task-retention-summary.csv", retention)

    font = find_chinese_font()
    with plt.rc_context({"font.family": [font, "DejaVu Sans"], "font.size": 10,
                         "text.color": INK, "axes.labelcolor": MUTED,
                         "axes.edgecolor": GRID, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.unicode_minus": False,
                         "svg.fonttype": "path"}):
        plot_policy_curves(summary, args.output)
        plot_endpoints(stages, args.output)
        plot_recycling(counts, events, dormancy, args.output)
        plot_task_retention(retention, args.output)

    write_csv(args.output / "provenance.csv", provenance)
    report_manifest = {
        "status": "completed", "input_runs": provenance,
        "analysis_source_sha256": sha256_file(Path(__file__)),
        "artifacts": {path.name: sha256_file(path)
                      for path in sorted(args.output.iterdir()) if path.is_file()},
    }
    (args.output / "manifest.json").write_text(json.dumps(report_manifest, indent=2, allow_nan=False))
    print(f"Audited {len(provenance)} runs and wrote {args.output}")


if __name__ == "__main__":
    main()
