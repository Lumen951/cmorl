#!/usr/bin/env python3
"""Plot the SPEC-025 D3 1.5M multi-stage Hopper history run.

Reads ``runs/hopper-d3-history-s101`` artifacts only and writes into
``runs/hopper-d3-history-analysis-20261224``:

* ``eval-by-stage.png``: deterministic greedy evaluation returns of the two
  visible objectives per stage (top) and evaluation episode length (bottom).
* ``q-and-loss.png``: critic |Q| magnitude, critic loss and reward-model loss
  over the full 1.5M timeline, with stage boundaries marked.
* ``mechanism-snapshots.png``: dormant-unit fraction and effective rank of the
  actor after each completed stage (plus the latest live actor while stage 3
  is still running), measured on a fixed random-policy state batch.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from cmorl.hopper_policy import PreferenceActor, load_live_actor
from cmorl.mo_hopper import MOHopperEnv, OBJECTIVES, preference_vector

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "hopper-d3-history-s101"
OUT = ROOT / "runs" / "hopper-d3-history-analysis-20261224"

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e5e7eb"
STAGE_BAND = "#f3f5f8"
BOUNDARY = "#9aa3ad"

STAGES = [
    ("forward_energy", [0, 3], 0, 500_000),
    ("energy_low", [3, 4], 500_000, 1_000_000),
    ("low_forward", [4, 0], 1_000_000, 1_500_000),
]
OBJECTIVE_COLORS = {
    0: "#257de0",   # forward
    3: "#f47230",   # energy
    4: "#00b894",   # low
    1: "#f2a600",   # jump (not in this history)
    2: "#ee7fac",   # backward
}
STAGE_NAMES = {
    "forward_energy": "Stage 1 · forward + energy",
    "energy_low": "Stage 2 · energy + low",
    "low_forward": "Stage 3 · low + forward",
}


def load_scalars(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as handle:
        return list(csv.DictReader(handle))


def style_axis(axis, ylabel: str) -> None:
    axis.set_ylabel(ylabel, color=TEXT_MUTED, fontsize=9)
    axis.grid(True, color=GRID, linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color(GRID)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(colors=TEXT_MUTED, labelsize=8)


def stage_band(axis, axis_object, start: int, end: int) -> None:
    axis.axvspan(start / 1000.0, end / 1000.0, color=STAGE_BAND, linewidth=0, zorder=0)


def plot_eval_by_stage() -> None:
    rows = load_scalars(RUN / "evaluation" / "scalars.csv")
    data: dict[str, dict[str, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    steps_seen: dict[str, dict[int, int]] = defaultdict(dict)
    for row in rows:
        stage = row["stage"]
        step = int(float(row["environment_step"]))
        metric = row["metric"]
        data[stage][metric][step] = float(row["value"])
        steps_seen[stage][step] = int(row["stage_index"])

    figure, axes = plt.subplots(2, 3, figsize=(13.5, 6.6), sharey="row")
    for column, (stage, active, start, end) in enumerate(STAGES):
        top = axes[0, column]
        bottom = axes[1, column]
        if stage not in data:
            top.set_visible(False)
            bottom.set_visible(False)
            continue
        metrics = data[stage]
        for objective in active:
            key = f"return/{OBJECTIVES[objective]}"
            if key not in metrics:
                continue
            series = sorted(metrics[key].items())
            steps = np.array([(step - start) / 1000.0 for step, _ in series])
            values = np.array([value for _, value in series])
            top.plot(
                steps,
                values,
                linewidth=2.0,
                color=OBJECTIVE_COLORS[objective],
                label=OBJECTIVES[objective],
            )
        if "episode_length" in metrics:
            series = sorted(metrics["episode_length"].items())
            steps = np.array([(step - start) / 1000.0 for step, _ in series])
            lengths = np.array([value for _, value in series])
            bottom.plot(steps, lengths, linewidth=2.0, color=TEXT_MUTED)
            bottom.fill_between(steps, 0, lengths, color=GRID, alpha=0.35, linewidth=0)
        top.set_title(STAGE_NAMES[stage], color=TEXT, fontsize=11, loc="left")
        top.set_xlim(0, (end - start) / 1000.0)
        bottom.set_xlim(0, (end - start) / 1000.0)
        bottom.axhline(500, color=TEXT_MUTED, linewidth=0.8, linestyle=":")
        bottom.set_ylim(0, 530)
        bottom.set_xlabel("steps within stage (thousands)", color=TEXT_MUTED, fontsize=9)
        style_axis(top, "evaluation return" if column == 0 else "")
        style_axis(bottom, "episode length (steps)" if column == 0 else "")
        top.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=2)
    figure.suptitle(
        "D3 Hopper history (seed 101): deterministic greedy evaluation, 5 episodes, visible objectives only",
        color=TEXT,
        fontsize=12,
        x=0.01,
        ha="left",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    OUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT / "eval-by-stage.png", dpi=150, facecolor=SURFACE)
    plt.close(figure)


def plot_q_and_loss() -> None:
    rows = load_scalars(RUN / "train" / "scalars.csv")
    series: dict[str, dict[int, float]] = defaultdict(dict)
    for row in rows:
        series[row["metric"]][int(float(row["environment_step"]))] = float(row["value"])
    figure, axes = plt.subplots(3, 1, figsize=(11, 8.2), sharex=True)
    specs = [
        ("q/critic_abs_mean", "mean |Q| over encountered objectives (log scale)", True),
        ("loss/critic", "critic loss (smooth L1)", False),
        ("loss/reward", "reward-model loss (log scale)", True),
    ]
    for axis, (metric, label, log_scale) in zip(axes, specs):
        for start, _ in [(0, 0), (500_000, 0), (1_000_000, 0)]:
            axis.axvspan(start / 1000.0, (start + 500_000) / 1000.0, color=STAGE_BAND, linewidth=0, zorder=0)
        points = sorted(series.get(metric, {}).items())
        if points:
            steps = np.array([step / 1000.0 for step, _ in points])
            values = np.array([value for _, value in points])
            axis.plot(steps, values, linewidth=1.8, color="#257de0")
        for boundary in (500, 1000):
            axis.axvline(boundary, color=BOUNDARY, linewidth=1.0, linestyle="--")
        if log_scale:
            axis.set_yscale("log")
        style_axis(axis, label)
    axes[0].annotate(
        "stage switch: |Q| drops as newly visible heads start training",
        xy=(500, series["q/critic_abs_mean"][500_000]),
        xytext=(560, 120),
        color=TEXT_MUTED,
        fontsize=8,
        arrowprops={"arrowstyle": "-", "color": BOUNDARY, "linewidth": 0.8},
    )
    peak_step = max(series["q/critic_abs_mean"], key=series["q/critic_abs_mean"].get)
    peak_value = series["q/critic_abs_mean"][peak_step]
    axes[0].annotate(
        f"peak {peak_value:.0f} at {peak_step / 1000:.0f}k",
        xy=(peak_step / 1000.0, peak_value),
        xytext=(peak_step / 1000.0 - 420, peak_value * 0.82),
        color=TEXT_MUTED,
        fontsize=8,
    )
    for boundary, stage_label in [(0, "stage 1"), (500, "stage 2"), (1000, "stage 3")]:
        axes[0].text(
            (boundary + 10) / 1.0,
            axes[0].get_ylim()[1] * 0.55,
            stage_label,
            color=TEXT_MUTED,
            fontsize=8,
            va="top",
        )
    axes[2].set_xlabel("environment steps (thousands)", color=TEXT_MUTED, fontsize=9)
    axes[0].set_title(
        "D3 Hopper history: Q magnitude and training losses across stage switches",
        color=TEXT,
        fontsize=11,
        loc="left",
    )
    figure.tight_layout()
    figure.savefig(OUT / "q-and-loss.png", dpi=150, facecolor=SURFACE)
    plt.close(figure)


def collect_states(count: int = 1024, seed: int = 12345) -> np.ndarray:
    env = MOHopperEnv(seed=seed)
    rng = np.random.default_rng(seed)
    states: list[np.ndarray] = []
    observation = env.reset()
    while len(states) < count:
        action = rng.uniform(env.action_low, env.action_high)
        observation, _, terminated, truncated, _ = env.step(action)
        states.append(observation)
        if terminated or truncated:
            observation = env.reset()
    return np.stack(states[:count])


def mechanism_metrics(actor: PreferenceActor, states: np.ndarray, preference: np.ndarray) -> dict:
    obs = torch.as_tensor(states, dtype=torch.float32)
    pref = torch.as_tensor(preference, dtype=torch.float32).unsqueeze(0).repeat(len(states), 1)
    activations: list[torch.Tensor] = []
    with torch.no_grad():
        x = torch.cat([obs, pref], dim=-1)
        for module in actor.net:
            x = module(x)
            if isinstance(module, torch.nn.ReLU):
                activations.append(x)
    dormant, rank = [], []
    for index, layer in enumerate(activations):
        mean_abs = layer.abs().mean(0)
        dormant.append(float((mean_abs < 0.1 * mean_abs.mean()).float().mean()))
        weight = actor.net[index * 2].weight.detach()
        singular = torch.linalg.svdvals(weight)
        probability = singular / singular.sum().clamp_min(1e-12)
        entropy = -(probability * probability.clamp_min(1e-12).log()).sum()
        rank.append(float(entropy.exp()))
    return {"dormant": dormant, "rank": rank}


def load_snapshot_actor(path: Path) -> tuple[PreferenceActor, int, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    actor = PreferenceActor(
        obs_dim=11,
        preference_dim=5,
        action_dim=3,
        hidden_dim=256,
        layers=2,
    )
    actor.load_state_dict(payload["models"]["actor"])
    actor.eval()
    preference = preference_vector(payload["visible_objectives"])
    return actor, int(payload["stats"]["env_steps"]), {"preference": preference}


def plot_mechanism() -> None:
    states = collect_states()
    entries: list[tuple[str, PreferenceActor, int]] = []
    for filename, label in [
        ("stage_1_forward_energy.pt", "stage 1 end (0.5M)"),
        ("stage_2_energy_low.pt", "stage 2 end (1.0M)"),
        ("stage_3_low_forward.pt", "stage 3 end (1.5M)"),
    ]:
        path = RUN / "snapshots" / filename
        if path.exists():
            actor, step, _ = load_snapshot_actor(path)
            entries.append((label, actor, step))
    if not (RUN / "snapshots" / "stage_3_low_forward.pt").exists():
        live_path = RUN / "live" / "actor.pt"
        if live_path.exists():
            actor, payload = load_live_actor(live_path)
            entries.append((f"latest live ({payload.get('step', 0) / 1000:.0f}k)", actor, int(payload.get("step", 0))))
    if not entries:
        return

    results = []
    for label, actor, step in entries:
        # Use each policy's own evaluation preference (its operating context).
        if label.startswith("stage 1"):
            preference = preference_vector([0, 3])
        elif label.startswith("stage 2"):
            preference = preference_vector([3, 4])
        else:
            preference = preference_vector([4, 0])
        results.append((label, mechanism_metrics(actor, states, preference)))

    labels = [label for label, _ in results]
    positions = np.arange(len(labels))
    n_layers = 2
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    width = 0.8 / n_layers
    colors = ["#257de0", "#f47230"]
    for layer in range(n_layers):
        values = [result["dormant"][layer] for _, result in results]
        axes[0].bar(
            positions + (layer - (n_layers - 1) / 2) * width,
            values,
            width * 0.92,
            color=colors[layer],
            label=f"hidden layer {layer + 1}",
        )
        values = [result["rank"][layer] for _, result in results]
        axes[1].bar(
            positions + (layer - (n_layers - 1) / 2) * width,
            values,
            width * 0.92,
            color=colors[layer],
            label=f"hidden layer {layer + 1}",
        )
    axes[0].set_title("Dormant units (<10% of layer mean |activation|)", color=TEXT, fontsize=10, loc="left")
    axes[0].set_ylim(0, 1)
    style_axis(axes[0], "fraction of hidden units")
    axes[1].set_title("Effective rank of layer weights (entropy of singular values)", color=TEXT, fontsize=10, loc="left")
    style_axis(axes[1], "effective rank")
    for axis in axes:
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, fontsize=8.5)
        axis.legend(fontsize=8.5, frameon=False)
    figure.suptitle(
        "D3 Hopper history: actor mechanism state at stage ends (fixed 1024 random-policy states)",
        color=TEXT,
        fontsize=11,
        x=0.01,
        ha="left",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(OUT / "mechanism-snapshots.png", dpi=150, facecolor=SURFACE)
    plt.close(figure)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plot_eval_by_stage()
    plot_q_and_loss()
    plot_mechanism()
    print(f"wrote plots to {OUT}")


if __name__ == "__main__":
    main()
