"""Plot the SPEC-019 short pilot summaries.

Reads the audited `stage-summary.csv`, `event-summary.csv` and
`provenance.json` files from `scripts/analyze_cbp_gate.py` (or the files
attached to the issue comment) and renders three comparison figures. The
plots show three-seed means with min-max ranges; unit-level event counts stay
within each seed. No training is performed and no run directory is modified.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ARMS = (
    "cbp20",
    "cbp20_retain",
    "outgoing_gate",
    "adam_gate",
    "both_gate",
    "both_gate_retain",
)
COLORS = {
    "cbp20": "#2a78d6",
    "cbp20_retain": "#eb6834",
    "outgoing_gate": "#1baf7a",
    "adam_gate": "#eda100",
    "both_gate": "#e87ba4",
    "both_gate_retain": "#008300",
}
MARKERS = {
    "cbp20": "o",
    "cbp20_retain": "s",
    "outgoing_gate": "^",
    "adam_gate": "D",
    "both_gate": "v",
    "both_gate_retain": "P",
}
LINESTYLES = {
    "cbp20": "-",
    "cbp20_retain": "--",
    "outgoing_gate": "-.",
    "adam_gate": ":",
    "both_gate": (0, (5, 2)),
    "both_gate_retain": (0, (3, 1, 1, 1)),
}
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#fcfcfb"
STAGES = (1, 2, 3, 4, 5)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def mean_range(values):
    if not values:
        raise ValueError("Empty value list")
    return mean(values), min(values), max(values)


def style(ax, title, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=10)
    ax.set_ylabel(ylabel, color=SECONDARY)
    ax.set_xlabel("")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(BASELINE)
    ax.tick_params(colors=SECONDARY, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def save(fig, path):
    for extension in ("png", "pdf", "svg"):
        fig.savefig(path.with_suffix("." + extension), dpi=180, facecolor=SURFACE)
    plt.close(fig)


def validate(stage_rows, event_rows, provenance):
    if provenance.get("purpose") != "SPEC-019_gate_run_audit":
        raise ValueError("Unexpected provenance purpose")
    expected = {"arms": list(ARMS), "seeds": [1, 2, 3]}
    for key, value in expected.items():
        if provenance.get(key) != value:
            raise ValueError(f"Unexpected provenance {key}: {provenance.get(key)}")
    for arm in ARMS:
        for seed in (1, 2, 3):
            for stage in STAGES:
                for metric in ("all_seen", "current", "old_phase1"):
                    matches = [
                        row for row in stage_rows
                        if row["arm"] == arm and int(row["seed"]) == seed
                        and int(row["stage"]) == stage and row["metric"] == metric
                    ]
                    if len(matches) != 1:
                        raise ValueError(
                            f"Expected one stage row: {arm} seed={seed} stage={stage} {metric}"
                        )
            for layer in range(1, 5):
                matches = [
                    row for row in event_rows
                    if row["arm"] == arm and int(row["seed"]) == seed
                    and int(row["layer"]) == layer
                ]
                if len(matches) != 1:
                    raise ValueError(
                        f"Expected one event row: {arm} seed={seed} layer={layer}"
                    )


def stage_points(rows, arm, metric):
    points = []
    for stage in STAGES:
        values = [
            float(row["endpoint"]) for row in rows
            if row["arm"] == arm and int(row["stage"]) == stage
            and row["metric"] == metric
        ]
        if len(values) != 3:
            raise ValueError(f"Incomplete stage values: {arm}, {metric}, {stage}")
        points.append(mean_range(values))
    return points


def plot_policy(stage_rows, output):
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.5), sharey=True)
    panels = (
        ("all_seen", "A  全部已遇目标"),
        ("current", "B  当前目标"),
        ("old_phase1", "C  阶段 1 旧偏好"),
    )
    for index, (ax, (metric, title)) in enumerate(zip(axes, panels)):
        style(ax, title, "阶段末 mean regret（越低越好）" if index == 0 else "")
        for arm in ARMS:
            points = stage_points(stage_rows, arm, metric)
            values = [value[0] for value in points]
            lower = [value[0] - value[1] for value in points]
            upper = [value[2] - value[0] for value in points]
            ax.errorbar(
                STAGES, values, yerr=[lower, upper], color=COLORS[arm],
                marker=MARKERS[arm], linestyle=LINESTYLES[arm], linewidth=2,
                markersize=7, markeredgecolor=SURFACE, markeredgewidth=1,
                capsize=2.5, elinewidth=1, alpha=0.95, label=arm,
            )
        ax.set_xticks(STAGES, [f"阶段 {stage}" for stage in STAGES])
        ax.set_xlabel("训练阶段", color=SECONDARY, fontsize=9.5)
        ax.set_ylim(0, 7.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.025),
        ncols=6, frameon=False, fontsize=9.2, labelcolor=INK,
    )
    fig.suptitle(
        "短程 pilot：六组各阶段的 policy regret", x=0.055, ha="left",
        fontsize=15, color=INK, fontweight="semibold",
    )
    fig.text(
        0.055, 0.895,
        "FTN-7 宽 512 · 每阶段 2,002 步 · 每点 3 个训练种子均值 · 误差线为种子最小–最大范围",
        fontsize=9.5, color=SECONDARY,
    )
    fig.text(
        0.055, 0.845,
        "pilot 只占完整协议的 1/50，用于检查流程和剂量，不能据此判断长期方法优劣。",
        fontsize=9.2, color=MUTED,
    )
    fig.subplots_adjust(left=0.06, right=0.985, top=0.79, bottom=0.19, wspace=0.18)
    save(fig, output / "pilot-policy-by-stage")


def dose_values(event_rows, arm):
    totals, medians, fractions, unique = [], [], [], []
    for seed in (1, 2, 3):
        rows = [
            row for row in event_rows
            if row["arm"] == arm and int(row["seed"]) == seed
        ]
        by_layer = {int(row["layer"]): row for row in rows}
        totals.append(sum(float(row["replacements"]) for row in rows))
        medians.append(float(by_layer[1]["interval_median"]))
        fractions.append(float(by_layer[1]["fraction_interval_le_maturity_plus_2"]) * 100.0)
        unique.append(float(by_layer[1]["unique_indices"]))
    return totals, medians, fractions, unique


def bar_panel(ax, stats, title, ylabel, formatter, ylim=None, percent_of=None):
    style(ax, title, ylabel)
    means = [item[0] for item in stats]
    heights = stats
    x = list(range(len(ARMS)))
    ax.bar(
        x, means, width=0.68,
        color=[COLORS[arm] for arm in ARMS],
        edgecolor=SURFACE, linewidth=0.8, zorder=2,
    )
    lower = [item[0] - item[1] for item in heights]
    upper = [item[2] - item[0] for item in heights]
    ax.errorbar(
        x, means, yerr=[lower, upper], fmt="none", ecolor=INK,
        elinewidth=1.0, capsize=3, zorder=3,
    )
    ax.set_xticks(x, ARMS, rotation=22, ha="right", fontsize=8.4)
    if ylim:
        ax.set_ylim(*ylim)
    top = max(heights, key=lambda item: item[2])[2] * 1.18 if not ylim else ylim[1]
    for xi, value, height in zip(x, means, heights):
        label = formatter(value)
        if percent_of is not None:
            label += f"\n{100 * value / percent_of:.1f}%"
        ax.text(
            xi, height[2] + top * 0.025, label, ha="center", va="bottom",
            fontsize=8.1, color=INK, linespacing=1.15,
        )


def plot_mechanism(event_rows, output):
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.7))
    raw = {arm: dose_values(event_rows, arm) for arm in ARMS}
    values = {
        arm: tuple(mean_range(series) for series in raw[arm])
        for arm in ARMS
    }
    baseline_total = values["cbp20"][0][0]
    bar_panel(
        axes[0],
        [values[arm][0] for arm in ARMS],
        "A  每 run 替换总数（四层）",
        "替换次数（千）",
        lambda value: f"{value / 1000:.1f}k",
        ylim=(0, 112000),
        percent_of=baseline_total,
    )
    axes[0].set_yticks([0, 20000, 40000, 60000, 80000, 100000],
                       ["0", "20", "40", "60", "80", "100"])
    bar_panel(
        axes[1],
        [values[arm][1] for arm in ARMS],
        "B  第 1 层复选间隔中位数",
        "更新次数",
        lambda value: f"{value:.0f}",
        ylim=(0, max(values[arm][1][2] for arm in ARMS) * 1.25),
    )
    bar_panel(
        axes[2],
        [values[arm][2] for arm in ARMS],
        "C  第 1 层复选间隔 ≤ 22 的占比",
        "占重复事件的百分比（%）",
        lambda value: f"{value:.2f}%" if value < 1 else f"{value:.1f}%",
        ylim=(0, 118),
    )
    for ax in axes:
        ax.set_xlabel("分组", color=SECONDARY, fontsize=9.5)
    fig.suptitle(
        "短程 pilot：门槛改变替换剂量与复选间隔", x=0.055, ha="left",
        fontsize=15, color=INK, fontweight="semibold",
    )
    fig.text(
        0.055, 0.9,
        "柱为 3 个训练种子均值；误差线为种子最小–最大范围；复选间隔来自第 1 层事件日志，单元只在种子内统计。",
        fontsize=9.5, color=SECONDARY,
    )
    fig.text(
        0.055, 0.855,
        "替换预算每步按候选池累积；门槛缩小候选池后，实际替换次数随之下降，因此剂量与“选谁”在 pilot 中混杂。",
        fontsize=9.2, color=MUTED,
    )
    fig.subplots_adjust(left=0.065, right=0.985, top=0.78, bottom=0.25, wspace=0.28)
    save(fig, output / "pilot-dose-and-recurrence")


def stage5_tradeoff(rows, arm, metric):
    values = [
        float(row["endpoint"]) for row in rows
        if row["arm"] == arm and int(row["stage"]) == 5 and row["metric"] == metric
    ]
    if len(values) != 3:
        raise ValueError(f"Incomplete stage 5 values: {arm}, {metric}")
    return mean_range(values)


def plot_tradeoff(stage_rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.0))
    offsets = {
        "current": {
            "cbp20": (8, -16), "cbp20_retain": (8, 6),
            "outgoing_gate": (-8, 8), "adam_gate": (8, -17),
            "both_gate": (4, 15), "both_gate_retain": (9, 4),
        },
        "all_seen": {
            "cbp20": (8, -16), "cbp20_retain": (8, 6),
            "outgoing_gate": (8, 4), "adam_gate": (8, 5),
            "both_gate": (4, -17), "both_gate_retain": (9, -11),
        },
    }
    panels = (
        ("current", "A  阶段 5：当前目标 vs 旧偏好"),
        ("all_seen", "B  阶段 5：全部已遇目标 vs 旧偏好"),
    )
    for ax, (metric, title) in zip(axes, panels):
        style(ax, title, f"{'当前目标' if metric == 'current' else '全部已遇目标'} mean regret（越低越好）")
        x_limits, y_limits = [], []
        for arm in ARMS:
            old = stage5_tradeoff(stage_rows, arm, "old_phase1")
            new = stage5_tradeoff(stage_rows, arm, metric)
            x, x_low, x_high = old[0], old[1], old[2]
            y, y_low, y_high = new[0], new[1], new[2]
            ax.errorbar(
                [x], [y],
                xerr=[[x - x_low], [x_high - x]],
                yerr=[[y - y_low], [y_high - y]],
                fmt=MARKERS[arm], color=COLORS[arm], markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=1,
                capsize=2.5, elinewidth=1, zorder=3,
            )
            dx, dy = offsets[metric][arm]
            ax.annotate(
                arm, (x, y), xytext=(dx, dy), textcoords="offset points",
                fontsize=8, color=INK, ha="left" if dx >= 0 else "right",
                bbox={"boxstyle": "round,pad=0.16", "facecolor": SURFACE,
                      "edgecolor": "none", "alpha": 0.88},
            )
            x_limits.extend([x_low, x_high])
            y_limits.extend([y_low, y_high])
        ax.set_xlim(0, max(x_limits) * 1.2)
        ax.set_ylim(0, max(y_limits) * 1.2)
        ax.set_xlabel("阶段 1 旧偏好 mean regret（越低越好）", color=SECONDARY, fontsize=9.5)
        ax.text(
            0.02, 0.96, "左下更好", transform=ax.transAxes, fontsize=8.5,
            color=MUTED, ha="left", va="top",
        )
    fig.suptitle(
        "短程 pilot：阶段 5 的旧偏好保持与新目标 regret", x=0.055, ha="left",
        fontsize=15, color=INK, fontweight="semibold",
    )
    fig.text(
        0.055, 0.9,
        "点为 3 个训练种子均值，误差线为种子最小–最大范围；横纵轴均为 regret，越低越好。",
        fontsize=9.5, color=SECONDARY,
    )
    fig.text(
        0.055, 0.855,
        "pilot 只有完整协议的 1/50，且门槛组的替换剂量更低；这里的相对位置只用于提出下一轮对照。",
        fontsize=9.2, color=MUTED,
    )
    fig.subplots_adjust(left=0.065, right=0.985, top=0.79, bottom=0.12, wspace=0.24)
    save(fig, output / "pilot-stage5-tradeoff")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.summary_dir.is_dir():
        raise SystemExit(f"Missing summary directory: {args.summary_dir}")
    if args.output.exists():
        raise SystemExit(f"Output exists: {args.output}")
    stage_rows = read_csv(args.summary_dir / "stage-summary.csv")
    event_rows = read_csv(args.summary_dir / "event-summary.csv")
    provenance = json.loads((args.summary_dir / "provenance.json").read_text())
    validate(stage_rows, event_rows, provenance)
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ("Hiragino Sans GB", "PingFang SC", "Noto Sans CJK SC",
                 "Microsoft YaHei", "STHeiti"):
        if name in {font.name for font in font_manager.fontManager.ttflist}:
            break
    else:
        raise RuntimeError("A Chinese font is required")
    with plt.rc_context({
        "font.family": [name, "DejaVu Sans"],
        "font.size": 10,
        "axes.unicode_minus": False,
        "svg.fonttype": "path",
        "text.color": INK,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    }):
        plot_policy(stage_rows, args.output)
        plot_mechanism(event_rows, args.output)
        plot_tradeoff(stage_rows, args.output)
    print(f"Wrote figures to {args.output}")


if __name__ == "__main__":
    main()
