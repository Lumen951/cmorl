#!/usr/bin/env python3
"""Plot the diagnostic curves of runs/hopper-d2-jump-energy-500k-s101.

Produces two figures into ``runs/hopper-d2-stability-analysis-20261222``:

* ``eval-stability.png``: deterministic greedy evaluation returns for energy
  and jump, and the evaluation episode length, every 20k environment steps.
* ``train-stability.png``: training critic loss, actor loss and the mean
  training episode length derived from the cumulative episode count.

Reads only existing run artifacts; does not write into the run directory.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "hopper-d2-jump-energy-500k-s101"
OUT = ROOT / "runs" / "hopper-d2-stability-analysis-20261222"

ENERGY = "#1f6fb4"
JUMP = "#d97706"
LOSS = "#7c3aed"
LENGTH = "#0f766e"
SHADE = "#6b7280"
COLLAPSE_EARLY = (190, 250)
COLLAPSE_LATE = (330, 460)


def load_scalars(path: Path) -> dict[str, list[tuple[int, float]]]:
    data: dict[str, list[tuple[int, float]]] = defaultdict(list)
    with path.open() as handle:
        for row in csv.DictReader(handle):
            data[row["metric"]].append((int(float(row["environment_step"])), float(row["value"])))
    return data


def style(ax, ylabel: str) -> None:
    ax.set_ylabel(ylabel)
    ax.grid(True, color="#d1d5db", linewidth=0.6, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for start, end in (COLLAPSE_EARLY, COLLAPSE_LATE):
        ax.axvspan(start, end, color=SHADE, alpha=0.12, linewidth=0)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    evaluation = load_scalars(RUN / "evaluation" / "scalars.csv")
    training = load_scalars(RUN / "train" / "scalars.csv")

    steps = sorted({step for metric in evaluation.values() for step, _ in metric})
    ev = {metric: dict(series) for metric, series in evaluation.items()}
    energy = np.array([ev["return/energy"][step] for step in steps])
    jump = np.array([ev["return/jump"][step] for step in steps])
    length = np.array([ev["episode_length"][step] for step in steps])
    x_k = np.array(steps) / 1000.0

    # ------------------------------------------------------------ eval plot
    figure, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True,
                                gridspec_kw={"height_ratios": [1, 1, 0.8]})
    axis = axes[0]
    axis.plot(x_k, energy, marker="o", markersize=3.5, linewidth=2, color=ENERGY)
    axis.axhline(0, color="#9ca3af", linewidth=0.8)
    style(axis, "energy return")
    axis.set_title("MO-Hopper D2 jump/energy 500k run: deterministic greedy evaluation (pref 0.5/0.5)")
    axis.annotate("320k: energy 2488, jump +214\n(500 steps)", xy=(320, energy[steps.index(320_000)]),
                  xytext=(205, 1700), fontsize=8,
                  arrowprops=dict(arrowstyle="->", color="#374151", lw=0.9))

    axis = axes[1]
    axis.plot(x_k, jump, marker="o", markersize=3.5, linewidth=2, color=JUMP)
    axis.axhline(0, color="#9ca3af", linewidth=0.8)
    axis.axhline(14.1, color="#6b7280", linewidth=1.0, linestyle="--")
    axis.text(5, 26, "random baseline +14.1", fontsize=7.5, color="#4b5563")
    style(axis, "jump return")
    axis.annotate("jump peaks +153/+198/+214\nat 160k/180k/320k", xy=(180, jump[steps.index(180_000)]),
                  xytext=(30, 180), fontsize=8,
                  arrowprops=dict(arrowstyle="->", color="#374151", lw=0.9))
    axis.annotate("340k: returns to -3.2", xy=(340, jump[steps.index(340_000)]),
                  xytext=(355, 130), fontsize=8,
                  arrowprops=dict(arrowstyle="->", color="#374151", lw=0.9))

    axis = axes[2]
    axis.plot(x_k, length, marker="o", markersize=3.5, linewidth=2, color=LENGTH)
    style(axis, "episode length (steps)")
    axis.set_xlabel("environment steps (thousands)")
    axis.set_ylim(0, 520)
    axis.annotate("fall after 15 steps", xy=(355, 14), xytext=(235, 60), fontsize=8,
                  arrowprops=dict(arrowstyle="->", color="#374151", lw=0.9))
    axis.text(191, 470, "temporary collapse", fontsize=7.5, color="#4b5563")
    axis.text(331, 470, "final collapse", fontsize=7.5, color="#4b5563")
    figure.tight_layout()
    figure.savefig(OUT / "eval-stability.png", dpi=150)
    plt.close(figure)

    # ----------------------------------------------------------- train plot
    def series(metric: str) -> tuple[np.ndarray, np.ndarray]:
        points = sorted(training[metric])
        return np.array([p[0] for p in points]) / 1000.0, np.array([p[1] for p in points])

    step_x, critic_loss = series("loss/critic")
    _, actor_loss = series("loss/actor")

    episodes_steps = sorted(training["episodes"])
    episode_x, episode_count = np.array([p[0] for p in episodes_steps]), np.array([p[1] for p in episodes_steps])
    delta_steps = np.diff(episode_x)
    delta_episodes = np.maximum(np.diff(episode_count), 1.0)
    train_length = delta_steps / delta_episodes
    train_x = episode_x[1:] / 1000.0

    figure, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    axis = axes[0]
    axis.plot(step_x, critic_loss, linewidth=2, color=LOSS)
    style(axis, "critic loss (smooth L1)")
    axis.set_title("Training diagnostics: the 320k-340k Q blow-up and policy collapse")
    axis.annotate("loss climbs 18 -> 31\naround 310k-330k", xy=(325, critic_loss[np.argmin(abs(step_x - 325))]),
                  xytext=(180, 26), fontsize=8,
                  arrowprops=dict(arrowstyle="->", color="#374151", lw=0.9))

    axis = axes[1]
    axis.plot(step_x, actor_loss, linewidth=2, color=JUMP)
    axis.axhline(0, color="#9ca3af", linewidth=0.8)
    style(axis, "actor loss (-weighted Q)")
    axis.annotate("330k: -1097", xy=(330, actor_loss[np.argmin(abs(step_x - 330))]),
                  xytext=(180, -700), fontsize=8,
                  arrowprops=dict(arrowstyle="->", color="#374151", lw=0.9))
    axis.annotate("340k onward: positive", xy=(340, actor_loss[np.argmin(abs(step_x - 340))]),
                  xytext=(370, -500), fontsize=8,
                  arrowprops=dict(arrowstyle="->", color="#374151", lw=0.9))

    axis = axes[2]
    axis.plot(train_x, train_length, linewidth=2, color=LENGTH)
    style(axis, "training episode length")
    axis.set_xlabel("environment steps (thousands)")
    axis.annotate("episodes shorten to ~14 steps", xy=(360, train_length[np.argmin(abs(train_x - 360))]),
                  xytext=(180, 30), fontsize=8,
                  arrowprops=dict(arrowstyle="->", color="#374151", lw=0.9))
    figure.tight_layout()
    figure.savefig(OUT / "train-stability.png", dpi=150)
    plt.close(figure)

    print(f"wrote {OUT / 'eval-stability.png'}")
    print(f"wrote {OUT / 'train-stability.png'}")


if __name__ == "__main__":
    main()
