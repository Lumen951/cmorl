"""Audit and plot paired wide FTN baseline/ReDo/CBP policy runs."""
from __future__ import annotations

import argparse
import csv
import json
import math
import tomllib
from hashlib import sha256
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


METHODS = ("none", "redo", "cbp")
COLORS = {"none": "#435567", "redo": "#146BB1", "cbp": "#B74719"}
MARKERS = {"none": "o", "redo": "s", "cbp": "^"}
STYLES = {"none": "-", "redo": "--", "cbp": ":"}
LABELS = {"none": "无回收", "redo": "ReDo", "cbp": "CBP-style"}
STAGE_TARGETS = {
    1: "蛋白质 / 碳水",
    2: "碳水 / 脂肪",
    3: "脂肪 / 维生素",
    4: "维生素 / 矿物质",
    5: "矿物质 / 水",
}
STEPS_PER_STAGE = 100_002
EXPECTED_SEEDS = (1, 2, 3)
INK, MUTED, GRID = "#192737", "#435567", "#dce2e9"
EXCLUDED_SOURCE = "scripts/plot_ftn_recycling.py"
LAYER_NAMES = ("linear 1", "linear 2", "linear 3", "linear 4")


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


def audit_run(path: Path, method: str, seed: int):
    manifest = json.loads((path / "manifest.json").read_text())
    config = tomllib.loads((path / "config.resolved.toml").read_text())
    if manifest.get("status") != "completed":
        raise ValueError(f"Run is not complete: {path}")
    if manifest.get("progress", {}).get("environment_step") != STEPS_PER_STAGE * 5:
        raise ValueError(f"Unexpected interaction count: {path}")
    if config.get("seed") != seed or config.get("width") != 512:
        raise ValueError(f"Unexpected seed or width: {path}")
    if config.get("steps_per_stage") != STEPS_PER_STAGE:
        raise ValueError(f"Unexpected stage budget: {path}")
    if config.get("recycling", {}).get("method") != method:
        raise ValueError(f"Unexpected method: {path}")
    if config.get("recording", {}).get("checkpoints") is not True:
        raise ValueError(f"Missing boundary checkpoints: {path}")
    for item in manifest.get("artifacts", []):
        artifact = path / item["path"]
        if not artifact.is_file() or sha256_file(artifact) != item["sha256"]:
            raise ValueError(f"Artifact hash mismatch: {artifact}")
    return manifest, config


def load_runs(parent: Path):
    policies: dict[tuple[str, int, int, int], dict[str, float]] = {}
    provenance = []
    reference_signature = None
    reference_sources = None
    for seed in EXPECTED_SEEDS:
        for method in METHODS:
            run = parent / f"ftn7-wide-recycling-20261215-{method}-s{seed}"
            manifest, config = audit_run(run, method, seed)
            signature = {key: value for key, value in config.items() if key not in ("seed", "recycling")}
            if reference_signature is None:
                reference_signature = signature
            elif signature != reference_signature:
                raise ValueError(f"Training settings differ: {run}")
            source_hashes = {item["path"]: item["sha256"] for item in manifest["source_files"]
                             if item["path"] != EXCLUDED_SOURCE}
            if reference_sources is None:
                reference_sources = source_hashes
            elif source_hashes != reference_sources:
                raise ValueError(f"Training source hashes differ: {run}")
            provenance.append({"method": method, "seed": seed,
                               "run": str(run), "commit": manifest["code"].get("commit"),
                               "dirty": manifest["code"].get("dirty"),
                               "updates": manifest["progress"].get("update"),
                               "source_files_sha256": sha256(json.dumps(
                                   manifest["source_files"], sort_keys=True).encode()).hexdigest()})
            with (run / "evaluation/scalars.csv").open(newline="") as stream:
                for row in csv.DictReader(stream):
                    stage = int(row["stage_index"]) + 1
                    step = int(row["stage_step"])
                    metric = row["metric"]
                    task_metrics = tuple(f"phase-{task}/mean_regret" for task in range(1, stage + 1))
                    if metric not in (*task_metrics, "all_seen/mean_regret"):
                        continue
                    key = (method, seed, stage, step)
                    policies.setdefault(key, {})[metric] = float(row["value"])
            for stage in range(1, 6):
                points = sorted(step for m, s, st, step in policies if m == method and s == seed and st == stage)
                expected = [index * 10_010 for index in range(10)] + [STEPS_PER_STAGE]
                if points != expected:
                    raise ValueError(f"Evaluation schedule differs: {run}, stage {stage}: {points}")
                for step in expected:
                    row = policies[(method, seed, stage, step)]
                    for metric in (*(f"phase-{task}/mean_regret" for task in range(1, stage + 1)),
                                   "all_seen/mean_regret"):
                        if metric not in row or not math.isfinite(row[metric]):
                            raise ValueError(f"Missing/non-finite {metric}: {run}, stage={stage}, step={step}")
    return policies, provenance


def summarize(policies):
    rows = []
    for method in METHODS:
        for stage in range(1, 6):
            points = sorted({step for m, _seed, st, step in policies if m == method and st == stage})
            for step in points:
                for label, metric in (("current", f"phase-{stage}/mean_regret"),
                                      ("old_phase1", "phase-1/mean_regret"),
                                      ("all_seen", "all_seen/mean_regret")):
                    values = [policies[(method, seed, stage, step)][metric] for seed in EXPECTED_SEEDS]
                    rows.append({"method": method, "stage": stage, "stage_step": step,
                                 "environment_step": (stage - 1) * STEPS_PER_STAGE + step,
                                 "metric": label, "mean": mean(values),
                                 "min_seed": min(values), "max_seed": max(values),
                                 "n_seeds": len(values)})
    return rows


def stage_summary(policies):
    rows = []
    for method in METHODS:
        for seed in EXPECTED_SEEDS:
            for stage in range(1, 6):
                steps = sorted(step for m, s, st, step in policies
                               if m == method and s == seed and st == stage)
                for label, metric in (("current", f"phase-{stage}/mean_regret"),
                                      ("old_phase1", "phase-1/mean_regret"),
                                      ("all_seen", "all_seen/mean_regret")):
                    curve = [policies[(method, seed, stage, step)][metric] for step in steps]
                    auc = sum((left + right) * (right_step - left_step) / 2
                              for left, right, left_step, right_step in zip(
                                  curve, curve[1:], steps, steps[1:])) / STEPS_PER_STAGE
                    rows.append({"method": method, "seed": seed, "stage": stage,
                                 "metric": label, "start": curve[0], "endpoint": curve[-1],
                                 "sampled_auc_average": auc,
                                 "sampled_min": min(curve), "sampled_max": max(curve),
                                 "n_evaluations": len(curve)})
    return rows


def paired_differences(stages):
    index = {(row["method"], row["seed"], row["stage"], row["metric"]): row
             for row in stages}
    keys = ("endpoint_delta_vs_none", "sampled_auc_delta_vs_none",
            "min_delta_vs_none", "max_delta_vs_none")
    rows = []
    for method in ("redo", "cbp"):
        for seed in EXPECTED_SEEDS:
            for stage in range(1, 6):
                for metric in ("current", "old_phase1", "all_seen"):
                    baseline = index[("none", seed, stage, metric)]
                    candidate = index[(method, seed, stage, metric)]
                    rows.append({"method": method, "seed": seed, "stage": stage,
                                 "metric": metric,
                                 "endpoint_delta_vs_none": candidate["endpoint"]-baseline["endpoint"],
                                 "sampled_auc_delta_vs_none": candidate["sampled_auc_average"]-baseline["sampled_auc_average"],
                                 "min_delta_vs_none": candidate["sampled_min"]-baseline["sampled_min"],
                                 "max_delta_vs_none": candidate["sampled_max"]-baseline["sampled_max"],
                                 "n_seeds": 1})
    for method in ("redo", "cbp"):
        for stage in range(1, 6):
            for metric in ("current", "old_phase1", "all_seen"):
                matches = [row for row in rows if row["method"] == method and
                           row["stage"] == stage and row["metric"] == metric and
                           row["seed"] != "mean"]
                rows.append({"method": method, "seed": "mean", "stage": stage,
                             "metric": metric,
                             **{key: mean(row[key] for row in matches) for key in keys},
                             "n_seeds": len(matches)})
    return rows


def recycling_summary(parent: Path):
    rows = []
    for seed in EXPECTED_SEEDS:
        for method in METHODS:
            run = parent / f"ftn7-wide-recycling-20261215-{method}-s{seed}"
            config = tomllib.loads((run / "config.resolved.toml").read_text())
            summary = json.loads((run / "summary.json").read_text())
            recycling = summary["recycling"]
            replaced = recycling.get("replaced_per_layer") or []
            if len(replaced) != 4:
                raise ValueError(f"Unexpected layer count in recycling summary: {run}")
            updates = summary["gradient_updates"]
            for layer, (layer_name, count) in enumerate(zip(LAYER_NAMES, replaced), start=1):
                rows.append({"method": method, "seed": seed, "layer": layer,
                             "layer_name": layer_name, "replaced": count,
                             "updates": updates,
                             "replacements_per_unit": count / 512,
                             "inverse_replacement_rate_updates": updates * 512 / count if count else None,
                             "config_method": config["recycling"]["method"]})
    return rows


def clean_axis(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.7)
    ax.tick_params(length=0, pad=6, colors=MUTED)


def save(fig, output: Path, name: str, title: str, subtitle: str, note: str):
    handles = [plt.Line2D([0], [0], color=COLORS[m], marker=MARKERS[m],
                          ls=STYLES[m], lw=2, ms=7) for m in METHODS]
    fig.legend(handles, [LABELS[m] for m in METHODS], ncols=3, loc="lower center",
               bbox_to_anchor=(.5, .040), frameon=False, fontsize=11,
               handlelength=3.2, columnspacing=2.6)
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
        for method in METHODS:
            rows = [row for row in summary if row["method"] == method and
                    row["stage"] == stage and row["metric"] == "current"]
            x = [row["stage_step"] / 10_000 for row in rows]
            y = [row["mean"] for row in rows]
            ax.fill_between(x, [row["min_seed"] for row in rows],
                            [row["max_seed"] for row in rows],
                            color=COLORS[method], alpha=.10, linewidth=0)
            ax.plot(x, y, color=COLORS[method], marker=MARKERS[method],
                    markevery=[0, 5, 10], ms=5.5, lw=1.9, ls=STYLES[method])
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
        for method in METHODS:
            rows = [row for row in summary if row["method"] == method and
                    row["stage"] == stage and row["metric"] == "old_phase1"]
            x = [(start + row["stage_step"]) / 10_000 for row in rows]
            y = [row["mean"] for row in rows]
            ax.fill_between(x, [row["min_seed"] for row in rows],
                            [row["max_seed"] for row in rows],
                            color=COLORS[method], alpha=.10, linewidth=0)
            ax.plot(x, y, color=COLORS[method], marker=MARKERS[method],
                    markevery=[0, 5, 10], ms=5.5, lw=1.9, ls=STYLES[method])
        if stage > 1:
            ax.axvline(start / 10_000, color=GRID, lw=1, ls="-.")
    ax.set_xticks(range(0, 51, 10))
    ax.set_xlim(-.4, 50.6)
    ax.set_ylim(bottom=0)
    fig.subplots_adjust(left=.065, right=.985, top=.865, bottom=.145, wspace=.22, hspace=.42)
    save(fig, output, "policy-curves",
         "FTN-7 宽 512 长程训练：神经元回收对新旧目标的影响",
         "每方法 3 个独立训练种子 · 五阶段各 100,002 步 · 线为种子均值，阴影为最小至最大范围",
         "A–E 每个阶段独立连线，纵轴是当前阶段目标对的 regret。F 始终评价最早的蛋白质 / 碳水偏好，点划线标示阶段切换；切换时偏好输入变长，曲线会跳升。CBP 为本项目的 CBP-style 实现。")


def plot_endpoints(stages, output: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    definitions = (("current", "A   每个阶段末：当前目标对"), ("old_phase1", "B   每个阶段末：固定旧偏好"))
    for ax, (metric, title) in zip(axes, definitions):
        clean_axis(ax)
        ax.set_title(title, loc="left", color=INK, fontsize=13.5, pad=10)
        ax.set_xlabel("训练阶段", color=MUTED)
        ax.set_ylabel("阶段末平均 regret（越低越好）", color=MUTED)
        for method in METHODS:
            means, lows, highs = [], [], []
            for stage in range(1, 6):
                values = [row["endpoint"] for row in stages
                          if row["method"] == method and row["stage"] == stage and row["metric"] == metric]
                means.append(mean(values))
                lows.append(mean(values) - min(values))
                highs.append(max(values) - mean(values))
            x = list(range(1, 6))
            ax.errorbar(x, means, yerr=[lows, highs], color=COLORS[method],
                        marker=MARKERS[method], ms=7, lw=1.9, ls=STYLES[method],
                        capsize=4, capthick=1.2, elinewidth=1.2, label=LABELS[method])
        ax.set_xticks(range(1, 6))
        ax.set_xlim(.65, 5.75)
        ax.set_ylim(bottom=0)
    for method in METHODS:
        rows = [row for row in stages if row["method"] == method and row["stage"] == 5 and row["metric"] == "current"]
        value = mean(row["endpoint"] for row in rows)
        axes[0].annotate(f"{value:.3f}", (5, value), xytext=(10, 0),
                         textcoords="offset points", va="center", ha="left",
                         fontsize=9.5, color=INK)
    fig.subplots_adjust(left=.065, right=.985, top=.79, bottom=.18, wspace=.24)
    save(fig, output, "policy-endpoints",
         "阶段末 regret 对比：三种方法的最终效果",
         "点为 3 个训练种子的均值，须线为最小至最大范围 · 阶段 1 三种方法相同 · 阶段 2–5 任务难度不同，不跨阶段比较",
         "旧偏好指阶段 1 的蛋白质 / 碳水五组偏好。数值越低越好。")


def task_retention_summary(policies):
    """Keep each task's preferences fixed after it first becomes evaluable."""
    rows = []
    for method in METHODS:
        for task in range(1, 6):
            metric = f"phase-{task}/mean_regret"
            for stage in range(task, 6):
                steps = sorted({step for m, _seed, st, step in policies
                                if m == method and st == stage})
                for step in steps:
                    values = [policies[(method, seed, stage, step)][metric] for seed in EXPECTED_SEEDS]
                    rows.append({"method": method, "task": task, "stage": stage,
                                 "stage_step": step,
                                 "environment_step": (stage - 1) * STEPS_PER_STAGE + step,
                                 "mean_regret": mean(values), "min_seed": min(values),
                                 "max_seed": max(values), "n_seeds": len(values)})
    return rows


def plot_task_retention(rows, output: Path):
    fig, axes = plt.subplots(3, 2, figsize=(13.5, 10.5))
    for task, ax in enumerate(axes.flat, 1):
        if task == 6:
            ax.axis("off")
            handles = [plt.Line2D([0], [0], color=COLORS[m], marker=MARKERS[m],
                                 ls=STYLES[m], lw=2, ms=8) for m in METHODS]
            ax.legend(handles, [LABELS[m] for m in METHODS], loc="upper left",
                      bbox_to_anchor=(.01, .97), frameon=False, fontsize=12)
            ax.text(.03, .07, "灰色区间：训练该任务\n空白：任务尚未出现\n阴影：三个种子的最小至最大范围",
                    transform=ax.transAxes, color=INK, fontsize=10.5)
            continue
        clean_axis(ax)
        ax.axvspan(task - 1, task, color=GRID, alpha=.45, linewidth=0)
        ax.set_title(f"任务 {task} · {STAGE_TARGETS[task]}", loc="left", color=INK, fontsize=12)
        for boundary in range(1, 5):
            ax.axvline(boundary, color=MUTED, alpha=.35, lw=.8, ls="--")
        for method in METHODS:
            for stage in range(task, 6):
                points = [r for r in rows if r["method"] == method
                          and r["task"] == task and r["stage"] == stage]
                x = [r["environment_step"] / STEPS_PER_STAGE for r in points]
                ax.fill_between(x, [r["min_seed"] for r in points],
                                [r["max_seed"] for r in points],
                                color=COLORS[method], alpha=.10, linewidth=0)
                ax.plot(x, [r["mean_regret"] for r in points], color=COLORS[method],
                        marker=MARKERS[method], ls=STYLES[method], markevery=[-1], ms=6, lw=1.8)
        ax.set_xlim(0, 5.05)
        ax.set_ylim(bottom=0)
        ax.set_xticks(range(6))
        ax.set_xlabel("已完成的训练阶段数", color=MUTED, fontsize=9.5)
        ax.set_ylabel("固定任务 regret（越低越好）", color=MUTED, fontsize=9.5)
    fig.suptitle("FTN 逐任务保持：沿用 CORE3 图 3 的评价思路", x=.065, ha="left", fontsize=18, color=INK)
    fig.text(.065, .94, "本项目实验结果 · 每方法 3 个训练种子 · 每个面板始终评价同一对目标 · 指标为 regret，非论文 HV",
             color=MUTED, fontsize=10.5)
    fig.text(.065, .018, "各阶段独立连线；偏好输入在切换时变长，边界跳变不直接等同于遗忘。不同任务难度不同，不跨面板比较绝对高低。",
             color=MUTED, fontsize=9.5)
    fig.subplots_adjust(left=.065, right=.985, top=.89, bottom=.085, wspace=.23, hspace=.5)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"task-retention-curves.{extension}", dpi=170, facecolor="white")
    plt.close(fig)


def plot_recycling(counts, output: Path):
    fig, ax = plt.subplots(figsize=(11, 5.6))
    clean_axis(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=.7)
    ax.set_axisbelow(True)
    methods = ("redo", "cbp")
    height = .36
    for slot, method in enumerate(methods):
        offset = (slot - .5) * height
        means, lows, highs = [], [], []
        for layer in range(1, 5):
            values = [row["replacements_per_unit"] for row in counts
                      if row["method"] == method and row["layer"] == layer]
            means.append(mean(values))
            lows.append(mean(values) - min(values))
            highs.append(max(values) - mean(values))
        y = [layer + offset for layer in range(1, 5)]
        ax.barh(y, means, height=height * .88, color=COLORS[method], alpha=.9,
                label=LABELS[method], xerr=[lows, highs],
                error_kw={"ecolor": INK, "elinewidth": 1.0, "capsize": 3})
        for yy, value in zip(y, means):
            ax.annotate(f"{value:,.0f}", (value, yy), xytext=(7, 0),
                        textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_xscale("log")
    ax.set_yticks(range(1, 5))
    ax.set_yticklabels([f"第 {i} 层 · {name}" for i, name in enumerate(LAYER_NAMES, start=1)])
    ax.invert_yaxis()
    ax.set_xlim(10, 60000)
    ax.set_xlabel("训练全程每个神经元平均被替换次数（对数刻度）", color=MUTED)
    fig.subplots_adjust(left=.22, right=.975, top=.78, bottom=.2)
    fig.text(.04, .975, "回收强度：每个神经元平均被替换多少次", ha="left", va="top",
             fontsize=19, color=INK)
    fig.text(.04, .925, "各层 512 个单元 · 每方法 3 个训练种子，柱为均值，须线为最小至最大",
             ha="left", va="top", fontsize=10.5, color=MUTED)
    fig.text(.04, .028,
             "数值 = 该层总替换次数 ÷ 512，仅反映总频率；不能据此推算真实寿命。重复选择同一索引的间隔须查事件日志。",
             ha="left", va="bottom", fontsize=9.5, color=MUTED)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in methods]
    fig.legend(handles, [LABELS[m] for m in methods], ncols=2, loc="lower center",
               bbox_to_anchor=(.5, .055), frameon=False, fontsize=10.5)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"recycling-intensity.{extension}", dpi=170, facecolor="white")
    plt.close(fig)


def plot(policies, counts, output: Path):
    output.mkdir(parents=True, exist_ok=False)
    summary = summarize(policies)
    with (output / "policy-summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    stages = stage_summary(policies)
    with (output / "stage-summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(stages[0]))
        writer.writeheader()
        writer.writerows(stages)
    differences = paired_differences(stages)
    difference_fields = ["method", "seed", "stage", "metric", "endpoint_delta_vs_none",
                         "sampled_auc_delta_vs_none", "min_delta_vs_none",
                         "max_delta_vs_none", "n_seeds"]
    with (output / "paired-differences.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=difference_fields)
        writer.writeheader()
        writer.writerows(differences)
    with (output / "recycling-summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(counts[0]))
        writer.writeheader()
        writer.writerows(counts)
    retention = task_retention_summary(policies)
    with (output / "task-retention-summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(retention[0]))
        writer.writeheader()
        writer.writerows(retention)
    font = find_chinese_font()
    with plt.rc_context({"font.family": [font, "DejaVu Sans"], "font.size": 10,
                         "text.color": INK, "axes.labelcolor": MUTED,
                         "axes.edgecolor": GRID, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.unicode_minus": False,
                         "svg.fonttype": "path"}):
        plot_policy_curves(summary, output)
        plot_endpoints(stages, output)
        plot_recycling(counts, output)
        plot_task_retention(retention, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    policies, provenance = load_runs(args.parent)
    counts = recycling_summary(args.parent)
    plot(policies, counts, args.output)
    with (args.output / "provenance.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(provenance[0]))
        writer.writeheader()
        writer.writerows(provenance)
    report_manifest = {
        "status": "completed", "input_runs": provenance,
        "analysis_source_sha256": sha256_file(Path(__file__)),
        "artifacts": {path.name: sha256_file(path) for path in sorted(args.output.iterdir()) if path.is_file()},
    }
    (args.output / "manifest.json").write_text(json.dumps(report_manifest, indent=2, allow_nan=False))
    print(f"Audited {len(provenance)} runs and wrote {args.output}")


if __name__ == "__main__":
    main()
