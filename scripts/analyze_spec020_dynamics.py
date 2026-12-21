"""Extract common change points, per-task policy changes, and comparison figures for SPEC-020."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from analyze_cbp_decoupled import audit_and_load

SURFACE = "#ffffff"
INK = "#191919"
SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SERIES_LIGHT = ["#257de0", "#f47230"]
SELECTION_ARMS = ["utility", "random_eligible", "outgoing_gate_utility", "adam_gate_utility"]
OPERATION_ARMS = ["none", "parameters_only", "state_only", "both"]
SELECTION_COLORS = dict(zip(SELECTION_ARMS, PALETTE))
OPERATION_COLORS = dict(zip(OPERATION_ARMS, PALETTE))
LABELS = {
    "utility": "效用", "random_eligible": "合格池随机",
    "outgoing_gate_utility": "出边门槛", "adam_gate_utility": "Adam 门槛",
    "none": "不干预", "parameters_only": "仅参数", "state_only": "仅状态", "both": "参数+状态",
}
METRICS = [
    "train_mse", "heldout_mse", "old_preference_output_mse",
    "old_preference_max_abs_shift", "heldout_terminal_mse",
    "heldout_nonterminal_mse", "heldout_observed_label_mse",
    "heldout_completed_label_mse",
]
CURVE_METRICS = METRICS


def read_csv(path):
    opener = gzip_open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


import gzip
gzip_open = gzip.open


def write_csv(path, rows):
    if not rows:
        return
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    lower = int(pos)
    upper = min(lower + 1, len(values) - 1)
    frac = pos - lower
    return values[lower] * (1 - frac) + values[upper] * frac


def load_curves(run):
    rows = []
    for path in sorted(run.glob("curves-*.csv.gz")):
        for row in read_csv(path):
            item = {k: row[k] for k in ("phase", "seed", "stage", "layer", "arm")}
            item["fit_update"] = int(row["fit_update"])
            for metric in CURVE_METRICS:
                if row[metric] not in ("", None):
                    item[metric] = float(row[metric])
                else:
                    item[metric] = None
            rows.append(item)
    if not rows:
        raise ValueError("No curve rows")
    return rows


def load_policy(run):
    rows = []
    for path in sorted(run.glob("policy-*.csv")):
        for row in read_csv(path):
            item = {k: row[k] for k in ("phase", "seed", "stage", "layer", "arm")}
            item.update(task=int(row["task"]), fit_update=int(row["fit_update"]),
                        source_regret=float(row["source_regret"]),
                        regret=float(row["regret"]), delta_regret=float(row["delta_regret"]))
            rows.append(item)
    if not rows:
        raise ValueError("No policy rows")
    return rows


def change_points(curves):
    cases = defaultdict(dict)
    for row in curves:
        cases[(row["phase"], int(row["seed"]), int(row["stage"]), int(row["layer"]), row["arm"])][row["fit_update"]] = row
    records = []
    for key, updates in sorted(cases.items()):
        phase, seed, stage, layer, arm = key
        if -1 not in updates:
            raise ValueError(f"Missing pre update for {key}")
        steps = sorted(u for u in updates if u >= 0)
        if steps != list(range(101)):
            raise ValueError(f"Missing fitting updates for {key}")
        def first(metric, predicate):
            return next((u for u in steps if predicate(updates[u][metric])), None)
        start_train = updates[0]["train_mse"]
        start_held = updates[0]["heldout_mse"]
        min_update = min(steps, key=lambda u: updates[u]["heldout_mse"])
        final = updates[100]
        rec = dict(
            phase=phase, seed=seed, stage=stage, layer=layer, arm=arm,
            pre_heldout_mse=updates[-1]["heldout_mse"],
            step0_heldout_mse=start_held, final_heldout_mse=final["heldout_mse"],
            heldout_min_update=min_update,
            heldout_min_mse=updates[min_update]["heldout_mse"],
            heldout_rebound=final["heldout_mse"] - updates[min_update]["heldout_mse"],
            train_step0_mse=start_train, train_final_mse=final["train_mse"],
            train_half_update=first("train_mse", lambda v: v <= start_train * .5),
            train_90_update=first("train_mse", lambda v: v <= start_train * .1),
            train_99_update=first("train_mse", lambda v: v <= start_train * .01),
            heldout_5pct_update=first("heldout_mse", lambda v: v >= start_held * 1.05),
            heldout_10pct_update=first("heldout_mse", lambda v: v >= start_held * 1.10),
            old_01_update=first("old_preference_output_mse", lambda v: v >= .01),
            old_05_update=first("old_preference_output_mse", lambda v: v >= .05),
            old_10_update=first("old_preference_output_mse", lambda v: v >= .10),
            terminal_overtake_update=next(
                (u for u in steps if updates[u]["heldout_terminal_mse"] > updates[u]["heldout_nonterminal_mse"]), None),
            final_terminal_mse=final["heldout_terminal_mse"],
            final_nonterminal_mse=final["heldout_nonterminal_mse"],
            delta_terminal_mse=final["heldout_terminal_mse"] - updates[0]["heldout_terminal_mse"],
            delta_nonterminal_mse=final["heldout_nonterminal_mse"] - updates[0]["heldout_nonterminal_mse"],
            delta_observed_label_mse=final["heldout_observed_label_mse"] - updates[0]["heldout_observed_label_mse"],
            delta_completed_label_mse=final["heldout_completed_label_mse"] - updates[0]["heldout_completed_label_mse"],
            final_old_preference_output_mse=final["old_preference_output_mse"],
            final_old_preference_max_abs_shift=final["old_preference_max_abs_shift"],
        )
        records.append(rec)
    return records


def summarize_change_points(records):
    fields = [
        ("train_half_update", "train_mse <= 50% of step 0"),
        ("train_90_update", "train_mse <= 10% of step 0"),
        ("train_99_update", "train_mse <= 1% of step 0"),
        ("heldout_min_update", "argmin heldout_mse"),
        ("heldout_rebound", "final - min heldout_mse"),
        ("heldout_5pct_update", "heldout_mse >= 105% of step 0"),
        ("heldout_10pct_update", "heldout_mse >= 110% of step 0"),
        ("old_01_update", "old_preference_output_mse >= 0.01"),
        ("old_05_update", "old_preference_output_mse >= 0.05"),
        ("old_10_update", "old_preference_output_mse >= 0.10"),
        ("terminal_overtake_update", "terminal heldout > nonterminal heldout"),
        ("delta_terminal_mse", "final - step0 terminal heldout"),
        ("delta_nonterminal_mse", "final - step0 nonterminal heldout"),
        ("delta_observed_label_mse", "final - step0 observed-label heldout"),
        ("delta_completed_label_mse", "final - step0 completed-label heldout"),
        ("final_old_preference_output_mse", "final old preference output MSE"),
        ("final_old_preference_max_abs_shift", "final old preference max abs shift"),
    ]
    rows = []
    for phase in ("selection", "operation", "all"):
        subset = records if phase == "all" else [r for r in records if r["phase"] == phase]
        for field, description in fields:
            values = [float(r[field]) for r in subset if r[field] is not None]
            missing = len(subset) - len(values)
            rows.append(dict(
                phase=phase, metric=field, description=description, n=len(subset),
                available=len(values), missing=missing,
                p25=quantile(values, .25) if values else None,
                median=quantile(values, .50) if values else None,
                p75=quantile(values, .75) if values else None,
                minimum=min(values) if values else None,
                maximum=max(values) if values else None,
            ))
    return rows


def build_trajectories(curves):
    # One seed-level mean per (phase, arm, seed, update), averaging 8 snapshot-layer cases.
    cells = defaultdict(list)
    for row in curves:
        if row["fit_update"] < 0:
            continue
        cells[(row["phase"], row["arm"], int(row["seed"]), row["fit_update"])].append(row)
    seed_means = {}
    for key, items in cells.items():
        if len(items) != 8:
            raise ValueError(f"Expected 8 stage-layer cases per seed: {key}, got {len(items)}")
        seed_means[key] = {m: mean(item[m] for item in items) for m in METRICS}
    rows = []
    for phase, arms in (("selection", SELECTION_ARMS), ("operation", OPERATION_ARMS)):
        for arm in arms:
            for update in range(101):
                for metric in METRICS:
                    by_seed = {seed: seed_means[(phase, arm, seed, update)][metric] for seed in (1, 2, 3)}
                    values = list(by_seed.values())
                    rows.append(dict(phase=phase, arm=arm, fit_update=update, metric=metric,
                                     mean=mean(values), min_seed=min(values), max_seed=max(values),
                                     seed1_mean=by_seed[1], seed2_mean=by_seed[2], seed3_mean=by_seed[3],
                                     n_seed=3, n_cases_per_seed=8))
    return rows


def build_differences(curves):
    # Seed-level mean paired deltas per phase/arm/reference/update.
    refs = {"selection": "utility", "operation": "none"}
    arms = {"selection": ["random_eligible", "outgoing_gate_utility", "adam_gate_utility"],
            "operation": ["parameters_only", "state_only", "both"]}
    cases = defaultdict(dict)
    for row in curves:
        if row["fit_update"] >= 0:
            cases[(row["phase"], row["seed"], row["stage"], row["layer"], row["arm"])][row["fit_update"]] = row
    rows = []
    for phase, phase_arms in arms.items():
        for arm in phase_arms:
            for update in range(101):
                for metric in METRICS:
                    by_seed = {}
                    for seed in (1, 2, 3):
                        deltas = []
                        for stage in (4, 5):
                            for layer in range(4):
                                a = cases[(phase, str(seed), str(stage), str(layer), arm)][update]
                                b = cases[(phase, str(seed), str(stage), str(layer), refs[phase])][update]
                                deltas.append(a[metric] - b[metric])
                        by_seed[seed] = mean(deltas)
                    values = list(by_seed.values())
                    rows.append(dict(phase=phase, arm=arm, reference=refs[phase], fit_update=update,
                                     metric=metric, mean_delta=mean(values), min_seed=min(values),
                                     max_seed=max(values), seed1_delta=by_seed[1],
                                     seed2_delta=by_seed[2], seed3_delta=by_seed[3],
                                     n_seed=3, n_cases_per_seed=8))
    return rows


def build_policy_tables(raw_policy):
    rows100 = [r for r in raw_policy if r["fit_update"] == 100]
    rows0 = [r for r in raw_policy if r["fit_update"] == 0]
    if len(rows0) != len(rows100):
        raise ValueError("Policy update-zero records are incomplete")
    zero_map = {(r["phase"], int(r["seed"]), int(r["stage"]), int(r["layer"]), r["arm"], int(r["task"])):
                float(r["delta_regret"]) for r in rows0}
    long_rows = []
    for r in rows100:
        key = (r["phase"], int(r["seed"]), int(r["stage"]), int(r["layer"]), r["arm"], int(r["task"]))
        if key not in zero_map:
            raise ValueError(f"Missing policy step-zero record for {key}")
        long_rows.append(dict(
            phase=r["phase"], seed=int(r["seed"]), stage=int(r["stage"]), layer=int(r["layer"]),
            arm=r["arm"], task=int(r["task"]),
            task_kind="current" if int(r["task"]) == int(r["stage"]) else "old",
            source_regret=float(r["source_regret"]), final_regret=float(r["regret"]),
            immediate_delta_regret=zero_map[key], delta_regret=float(r["delta_regret"]),
        ))
    # Seed-level table: mean over layers for each seed/stage/arm/task.
    grouped = defaultdict(list)
    for r in long_rows:
        grouped[(r["phase"], r["stage"], r["seed"], r["arm"], r["task"])].append(r)
    seed_rows = []
    for key, items in sorted(grouped.items()):
        phase, stage, seed, arm, task = key
        if len(items) != 4:
            raise ValueError(f"Expected four layers for {key}")
        seed_rows.append(dict(
            phase=phase, stage=stage, seed=seed, arm=arm, task=task,
            task_kind="current" if task == stage else "old",
            source_regret=mean(x["source_regret"] for x in items),
            delta_mean=mean(x["delta_regret"] for x in items),
            immediate_delta_mean=mean(x["immediate_delta_regret"] for x in items),
            delta_min=min(x["delta_regret"] for x in items),
            delta_max=max(x["delta_regret"] for x in items),
            n_layers=len(items),
        ))
    # Task summary: equal-weight seed means, plus seed sign counts.
    by_task = defaultdict(list)
    for r in seed_rows:
        by_task[(r["phase"], r["stage"], r["arm"], r["task"], r["task_kind"])].append(r)
    task_rows = []
    for key, items in sorted(by_task.items()):
        phase, stage, arm, task, kind = key
        vals = [x["delta_mean"] for x in items]
        case_vals = [x["delta_regret"] for x in long_rows
                     if x["phase"] == phase and x["stage"] == stage and x["arm"] == arm and x["task"] == task]
        task_rows.append(dict(
            phase=phase, stage=stage, arm=arm, task=task, task_kind=kind,
            n_seed=len(vals), seed_mean_delta=mean(vals), seed_min_delta=min(vals), seed_max_delta=max(vals),
            seed_positive_count=sum(v > 1e-9 for v in vals),
            seed_degraded_count=sum(v > 0.01 for v in vals),
            seed_negative_count=sum(v < -1e-9 for v in vals),
            case_mean_delta=mean(case_vals), case_positive_count=sum(v > 1e-9 for v in case_vals),
            case_degraded_count=sum(v > 0.01 for v in case_vals), case_count=len(case_vals),
            immediate_delta_mean=mean(x["immediate_delta_mean"] for x in items),
            mean_source_regret=mean(x["source_regret"] for x in items),
        ))
    # Per-seed old/current summary.
    old_current = []
    for phase in ("selection", "operation"):
        for stage in (4, 5):
            for seed in (1, 2, 3):
                for arm in (SELECTION_ARMS if phase == "selection" else OPERATION_ARMS):
                    old_cells = [x for x in long_rows if x["phase"] == phase and x["stage"] == stage
                                 and x["seed"] == seed and x["arm"] == arm and x["task_kind"] == "old"]
                    cur_cells = [x for x in long_rows if x["phase"] == phase and x["stage"] == stage
                                 and x["seed"] == seed and x["arm"] == arm and x["task_kind"] == "current"]
                    old_current.append(dict(
                        phase=phase, stage=stage, seed=seed, arm=arm,
                        old_cell_count=len(old_cells),
                        old_mean_delta=mean(x["delta_regret"] for x in old_cells),
                        old_worst_delta=max(x["delta_regret"] for x in old_cells),
                        old_degraded_count=sum(x["delta_regret"] > 0.01 for x in old_cells),
                        old_positive_count=sum(x["delta_regret"] > 1e-9 for x in old_cells),
                        current_mean_delta=mean(x["delta_regret"] for x in cur_cells),
                        current_positive_count=sum(x["delta_regret"] > 1e-9 for x in cur_cells),
                        current_degraded_count=sum(x["delta_regret"] > 0.01 for x in cur_cells),
                        current_cell_count=len(cur_cells),
                    ))
    return long_rows, seed_rows, task_rows, old_current


def setup_style():
    for name in ("Hiragino Sans GB", "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", "STHeiti"):
        if name in {f.name for f in font_manager.fontManager.ttflist}:
            break
    else:
        raise RuntimeError("A Chinese font is required")
    return {"font.family": [name, "DejaVu Sans"], "font.size": 10,
            "axes.unicode_minus": False, "svg.fonttype": "path",
            "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
            "xtick.color": SECONDARY, "ytick.color": SECONDARY,
            "axes.edgecolor": AXIS, "axes.facecolor": SURFACE,
            "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE}


def style_axis(ax, title, ylabel, xlabel=None):
    ax.set_title(title, loc="left", fontsize=11, pad=8)
    ax.set_ylabel(ylabel)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=.7)


def save_figure(fig, output, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(output / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def label_line_ends(ax, entries):
    # entries: (label, x, y, color). Uses fixed data-x label area and vertical offsets.
    y_values = sorted(entries, key=lambda z: z[2])
    ylim = ax.get_ylim()
    span = ylim[1] - ylim[0] if ylim[1] != ylim[0] else 1.0
    min_sep = span * .08
    adjusted = []
    last = None
    for label, x, y, color in y_values:
        y_text = y if last is None else max(y, last + min_sep)
        adjusted.append((label, x, y, y_text, color))
        last = y_text
    x_text = 103
    for label, x, y, y_text, color in adjusted:
        ax.annotate(label, xy=(x, y), xytext=(x_text, y_text), textcoords="data",
                    fontsize=9, color=INK, va="center", ha="left", clip_on=False,
                    arrowprops=dict(arrowstyle="-", color=color, linewidth=.8, shrinkA=0, shrinkB=0))


def plot_common_change_points(curves, cp_summary, output):
    # All case-arms pooled for common trajectory shape.
    by_update = defaultdict(list)
    for row in curves:
        if row["fit_update"] >= 0:
            by_update[row["fit_update"]].append(row)
    steps = sorted(by_update)
    def band(metric):
        med = [median(r[metric] for r in by_update[u]) for u in steps]
        lo = [quantile([r[metric] for r in by_update[u]], .25) for u in steps]
        hi = [quantile([r[metric] for r in by_update[u]], .75) for u in steps]
        return med, lo, hi
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6))
    panels = [
        (axes[0, 0], "A   训练与留出误差的典型轨迹", "Bellman 目标 MSE",
         [("train_mse", "训练", SERIES_LIGHT[0]), ("heldout_mse", "留出", SERIES_LIGHT[1])]),
        (axes[0, 1], "B   留出误差按 terminal 分层", "留出 Bellman 目标 MSE",
         [("heldout_terminal_mse", "terminal 行", SERIES_LIGHT[0]),
          ("heldout_nonterminal_mse", "非 terminal 行", SERIES_LIGHT[1])]),
        (axes[1, 0], "C   固定旧偏好输出漂移", "旧偏好输出 MSE",
         [("old_preference_output_mse", "旧偏好输出", SERIES_LIGHT[0])]),
        (axes[1, 1], "D   固定旧偏好输出最大绝对偏移", "最大绝对 Q 偏移",
         [("old_preference_max_abs_shift", "最大绝对偏移", SERIES_LIGHT[0])]),
    ]
    for ax, title, ylabel, series in panels:
        style_axis(ax, title, ylabel, "固定全批更新次数")
        entries = []
        for metric, label, color in series:
            med, lo, hi = band(metric)
            ax.fill_between(steps, lo, hi, color=color, alpha=.12, linewidth=0)
            ax.plot(steps, med, color=color, linewidth=2, label=label)
            entries.append((label, steps[-1], med[-1], color))
        ax.set_xlim(0, 115)
        ax.set_xticks([0, 10, 20, 50, 75, 100])
        if ax is axes[0, 0]:
            ax.set_ylim(bottom=0)
            summary = {r["metric"]: r["median"] for r in cp_summary if r["phase"] == "all"}
            ax.annotate("训练减半：中位第 7 步", xy=(7, .13), xytext=(26, .18),
                        fontsize=9, color=SECONDARY, arrowprops=dict(arrowstyle="->", color=SECONDARY, lw=.8))
            ax.annotate("留出最低点：中位第 2 步", xy=(2, .252), xytext=(29, .245),
                        fontsize=9, color=SECONDARY, arrowprops=dict(arrowstyle="->", color=SECONDARY, lw=.8))
            ax.annotate("留出 +10%：中位第 9 步", xy=(9, .278), xytext=(34, .29),
                        fontsize=9, color=SECONDARY, arrowprops=dict(arrowstyle="->", color=SECONDARY, lw=.8))
        elif ax is axes[0, 1]:
            ax.annotate("terminal 反超：96/192 例\n反超中位第 2 步", xy=(8, .235), xytext=(30, .16),
                        fontsize=9, color=SECONDARY, arrowprops=dict(arrowstyle="->", color=SECONDARY, lw=.8))
        elif ax is axes[1, 0]:
            ax.set_ylim(bottom=0)
            ax.annotate("≥0.05：中位第 7 步", xy=(7, .05), xytext=(25, .035),
                        fontsize=9, color=SECONDARY, arrowprops=dict(arrowstyle="->", color=SECONDARY, lw=.8))
            ax.annotate("≥0.10：160/192 例，中位第 12 步", xy=(12, .10), xytext=(25, .075),
                        fontsize=9, color=SECONDARY, arrowprops=dict(arrowstyle="->", color=SECONDARY, lw=.8))
        else:
            ax.set_ylim(bottom=0)
            ax.annotate("末步中位约 2.0", xy=(100, 2.0), xytext=(62, 1.3),
                        fontsize=9, color=SECONDARY, arrowprops=dict(arrowstyle="->", color=SECONDARY, lw=.8))
        label_line_ends(ax, entries)
        if len(series) == 2:
            ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle("共同变化点：前 10 步训练误差快速下降，留出误差与旧输出同时转向", x=.05, ha="left", fontsize=15)
    fig.text(.05, .935, "192 条曲线（阶段 A/B × 4 臂 × 3 种子 × 2 个快照阶段 × 4 层）；实线为跨案例中位数，浅带为四分位范围。", fontsize=10, color=SECONDARY)
    fig.text(.05, .015, "固定面板拟合不是闭环训练：训练误差降到接近零不表示新目标学会，留出与旧偏好变化是诊断信号。", fontsize=9, color=SECONDARY)
    fig.subplots_adjust(left=.08, right=.92, top=.87, bottom=.10, hspace=.32, wspace=.42)
    save_figure(fig, output, "common-change-points")


def plot_arm_differences(diffs, output):
    rows = {("selection", "heldout_mse"): "选择臂 · 留出 MSE",
            ("selection", "old_preference_output_mse"): "选择臂 · 旧偏好输出 MSE",
            ("selection", "train_mse"): "选择臂 · 训练 MSE",
            ("operation", "heldout_mse"): "操作臂 · 留出 MSE",
            ("operation", "old_preference_output_mse"): "操作臂 · 旧偏好输出 MSE",
            ("operation", "train_mse"): "操作臂 · 训练 MSE"}
    arms = {"selection": ["random_eligible", "outgoing_gate_utility", "adam_gate_utility"],
            "operation": ["parameters_only", "state_only", "both"]}
    colors = {"selection": SELECTION_COLORS, "operation": OPERATION_COLORS}
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    for row, phase in enumerate(("selection", "operation")):
        for col, metric in enumerate(("heldout_mse", "old_preference_output_mse", "train_mse")):
            ax = axes[row, col]
            ref = "utility" if phase == "selection" else "none"
            style_axis(ax, rows[(phase, metric)], f"Δ MSE（臂 − {LABELS[ref]}）", "固定全批更新次数")
            ax.axhline(0, color=AXIS, linewidth=1)
            entries = []
            for arm in arms[phase]:
                vals = [r for r in diffs if r["phase"] == phase and r["arm"] == arm and r["metric"] == metric]
                vals.sort(key=lambda r: r["fit_update"])
                steps = [r["fit_update"] for r in vals]
                y = [r["mean_delta"] for r in vals]
                color = colors[phase][arm]
                ax.fill_between(steps, [r["min_seed"] for r in vals], [r["max_seed"] for r in vals],
                                color=color, alpha=.10, linewidth=0)
                ax.plot(steps, y, color=color, linewidth=1.8, label=LABELS[arm])
                entries.append((LABELS[arm], steps[-1], y[-1], color))
            ax.set_xlim(0, 118)
            ax.set_xticks([0, 10, 20, 50, 75, 100])
            label_line_ends(ax, entries)
            if row == 0 and col == 0:
                ax.legend(frameon=False, loc="upper left", fontsize=8, ncol=1)
    fig.suptitle("差异如何出现：选择差量在第 0 步已存在，纯状态操作从更新过程中才分化", x=.04, ha="left", fontsize=15)
    fig.text(.04, .93, "实线为三种子均值配对差量，浅带为种子最小—最大范围；正 = 该臂比参照更差。参照臂不画线。", fontsize=10, color=SECONDARY)
    fig.text(.04, .015, "每条差量先在种子内对 8 个阶段×层案例平均，再等权三种子；数据表见 arm-difference-trajectory.csv。", fontsize=9, color=SECONDARY)
    fig.subplots_adjust(left=.07, right=.94, top=.86, bottom=.10, hspace=.36, wspace=.38)
    save_figure(fig, output, "arm-difference-dynamics")


def plot_task_heatmap(task_rows, output):
    cmap = LinearSegmentedColormap.from_list("blue_gray_red", ["#257de0", "#efefef", "#ec4647"])
    max_abs = max(abs(float(r["seed_mean_delta"])) for r in task_rows)
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0))
    for row, phase in enumerate(("selection", "operation")):
        arms = SELECTION_ARMS if phase == "selection" else OPERATION_ARMS
        for col, stage in enumerate((4, 5)):
            ax = axes[row, col]
            tasks = list(range(1, stage + 1))
            matrix = []
            for task in tasks:
                values = []
                for arm in arms:
                    found = next(r for r in task_rows if r["phase"] == phase and r["stage"] == stage
                                 and r["arm"] == arm and r["task"] == task)
                    values.append(float(found["seed_mean_delta"]))
                matrix.append(values)
            im = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")
            ax.set_title(f"{'阶段 A · 选择信息' if phase == 'selection' else '阶段 B · 刷新操作'} · 阶段 {stage} 快照",
                         loc="left", fontsize=11, pad=8)
            ax.set_yticks(range(len(tasks)), [f"任务 {t}" + ("（当前）" if t == stage else "") for t in tasks])
            ax.set_xticks(range(len(arms)), [LABELS[a].replace(" ", "\n") for a in arms], fontsize=8)
            ax.tick_params(length=0)
            ax.spines[:].set_visible(False)
            ax.set_xticks([x - .5 for x in range(1, len(arms))], minor=True)
            ax.set_yticks([y - .5 for y in range(1, len(tasks))], minor=True)
            ax.grid(which="minor", color=SURFACE, linewidth=2)
            ax.tick_params(which="minor", length=0)
            for i, task in enumerate(tasks):
                for j, arm in enumerate(arms):
                    value = matrix[i][j]
                    color = INK if abs(value) < max_abs * .63 else SURFACE
                    ax.text(j, i, f"{value:+.3f}", ha="center", va="center", fontsize=8.5, color=color)
    cbar = fig.colorbar(im, ax=axes, fraction=.025, pad=.03)
    cbar.set_label("Δ regret = 拟合后 − 快照原值（正 = 变差）")
    cbar.ax.tick_params(labelsize=8, color=SECONDARY)
    cbar.outline.set_visible(False)
    fig.suptitle("同一任务在新数据拟合后的策略 regret 变化：当前任务与部分旧任务变差", x=.04, ha="left", fontsize=15)
    fig.text(.04, .935, "每格先按 seed 内 4 层平均，再等权 3 个种子；蓝色为 regret 降低，红色为 regret 升高。", fontsize=10, color=SECONDARY)
    fig.text(.04, .015, "只发生在固定 replay 面板上的 100 次全批拟合后；regret 变化是策略评价，不是未见新目标训练。", fontsize=9, color=SECONDARY)
    fig.subplots_adjust(left=.10, right=.88, top=.86, bottom=.10, hspace=.34, wspace=.25)
    save_figure(fig, output, "task-regret-heatmap")


def plot_task_seed_points(seed_rows, phase, output):
    arms = SELECTION_ARMS if phase == "selection" else OPERATION_ARMS
    colors = SELECTION_COLORS if phase == "selection" else OPERATION_COLORS
    fig, axes = plt.subplots(2, 5, figsize=(15.5, 7.0), sharex=False)
    markers = {1: "o", 2: "s", 3: "^"}
    for row, stage in enumerate((4, 5)):
        for col, task in enumerate((1, 2, 3, 4, 5)):
            ax = axes[row, col]
            if task > stage:
                ax.axis("off"); continue
            data = [r for r in seed_rows if r["phase"] == phase and r["stage"] == stage and r["task"] == task]
            if not data:
                ax.axis("off"); continue
            all_vals = []
            for arm_index, arm in enumerate(arms):
                arm_rows = sorted([r for r in data if r["arm"] == arm], key=lambda r: r["seed"])
                for j, item in enumerate(arm_rows):
                    x = arm_index + (item["seed"] - 2) * .17
                    ax.scatter(x, item["delta_mean"], s=28, marker=markers[item["seed"]],
                               facecolor=colors[arm], edgecolor=SURFACE, linewidth=.4, zorder=3)
                    all_vals.append(item["delta_mean"])
                avg = mean(r["delta_mean"] for r in arm_rows)
                ax.plot([arm_index - .28, arm_index + .28], [avg, avg], color=INK, linewidth=1.6, zorder=4)
            ax.axhline(0, color=AXIS, linewidth=1)
            ax.set_ylim(min(all_vals + [0]) - .02, max(all_vals + [0]) + .02)
            style_axis(ax, f"阶段 {stage} · 任务 {task}" + ("（当前）" if task == stage else ""), "Δ regret")
            ax.set_xlim(-.55, len(arms) - .45)
            ax.set_xticks(range(len(arms)))
            if row == 0:
                ax.set_xticklabels([])
            else:
                ax.set_xticklabels([LABELS[a] for a in arms], rotation=25, ha="right", fontsize=8)
            for i, arm in enumerate(arms):
                ax.axvspan(i - .45, i + .45, color=colors[arm], alpha=.06, linewidth=0, zorder=0)
    fig.suptitle(f"按任务比较：{'选择信息' if phase == 'selection' else '刷新操作'}的逐种子 Δ regret", x=.04, ha="left", fontsize=15)
    fig.text(.04, .92, "点为各训练种子在 4 层上的均值，横线为三种子均值；横线上方为正表示拟合后该任务 regret 变差。", fontsize=10, color=SECONDARY)
    fig.text(.04, .02, "种子标记：圆=1，方=2，三角=3；每格纵轴独立，比较同一任务内各臂；完整数值见 policy-task-seed-table.csv。", fontsize=9, color=SECONDARY)
    fig.subplots_adjust(left=.06, right=.99, top=.86, bottom=.16, hspace=.45, wspace=.28)
    save_figure(fig, output, f"task-regret-{phase}")


def write_summary_json(records, cp_summary, task_rows, old_current, output):
    cp = {f"{r['phase']}|{r['metric']}": {k: r[k] for k in ("n", "available", "missing", "p25", "median", "p75", "minimum", "maximum")}
          for r in cp_summary}
    summary = dict(
        status="completed",
        curve_cases=len(records),
        change_points=cp,
        policy_task_cells=len(task_rows),
        old_current_cells=len(old_current),
        notes=[
            "Independent repeat is the training seed; layers, stages and tasks are within-seed measurements.",
            "Curves are fixed-panel full-batch fitting diagnostics, not online RL or unseen-objective performance.",
            "Policy regret changes are measured before vs after 100 fixed-data updates; positive delta means worse.",
        ],
    )
    with (output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-run", type=Path, default=Path("runs/spec020-selection-20261217"))
    parser.add_argument("--operation-run", type=Path, default=Path("runs/spec020-operation-20261217"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Audit both source runs before reading.
    _, _, selection_summary, _ = audit_and_load(args.selection_run)
    _, _, operation_summary, _ = audit_and_load(args.operation_run)
    if not selection_summary or not operation_summary:
        raise ValueError("Missing source summaries")
    selection_curves = load_curves(args.selection_run)
    operation_curves = load_curves(args.operation_run)
    curves = selection_curves + operation_curves
    records = change_points(curves)
    cp_summary = summarize_change_points(records)
    trajectories = build_trajectories(curves)
    differences = build_differences(curves)
    raw_policy = load_policy(args.selection_run) + load_policy(args.operation_run)
    policy_long, policy_seed, policy_task, old_current = build_policy_tables(raw_policy)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "curve-change-points.csv", records)
    write_csv(args.output / "change-point-summary.csv", cp_summary)
    write_csv(args.output / "arm-trajectory.csv", trajectories)
    write_csv(args.output / "arm-difference-trajectory.csv", differences)
    write_csv(args.output / "policy-task-deltas.csv", policy_long)
    write_csv(args.output / "policy-task-seed-table.csv", policy_seed)
    write_csv(args.output / "policy-task-summary.csv", policy_task)
    write_csv(args.output / "policy-old-current-summary.csv", old_current)
    write_summary_json(records, cp_summary, policy_task, old_current, args.output)
    with plt.rc_context(setup_style()):
        plot_common_change_points(curves, cp_summary, args.output)
        plot_arm_differences(differences, args.output)
        plot_task_heatmap(policy_task, args.output)
        plot_task_seed_points(policy_seed, "selection", args.output)
        plot_task_seed_points(policy_seed, "operation", args.output)
    print(f"Wrote dynamics analysis to {args.output}")


if __name__ == "__main__":
    main()
