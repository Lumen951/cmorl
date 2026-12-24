#!/usr/bin/env python3
"""Plot the Hopper D2 stability controls and a final-snapshot mechanism check.

Outputs into ``runs/hopper-plasticity-analysis-20261223``:

* ``eval-all-runs.png``: deterministic greedy evaluation episode length and
  jump return for the six completed 500k runs (plus the incomplete 460k one).
* ``q-and-loss.png``: ``q/critic_abs_mean`` and the critic loss on the same runs.
* ``mechanism-snapshot.png``: dormant-unit fraction and effective rank of the
  saved final actor of each run.

Every panel reads existing run artifacts only; nothing is written back into a
run directory.  The mechanism panel uses one snapshot per run, so it shows a
state, not an age trend.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from cmorl.hopper_policy import load_live_actor
from cmorl.mo_hopper import MOHopperEnv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "hopper-plasticity-analysis-20261223"

# Categorical slots 1..6 of the reference palette (light mode).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e5e7eb"

RUNS = [
    ("jump-energy 500k (original)", "hopper-d2-jump-energy-500k-s101"),
    ("actor_delay=10", "hopper-d2-stab-delay10-s101"),
    ("replay 1M", "hopper-d2-stab-replay1m-s101"),
    ("replay 1M + target cadence", "hopper-d2-stab2-target2-s101"),
    ("replay 1M + HER x3", "hopper-d2-stab2-her3-s101"),
    ("replay 1M + CORE3 cadence", "hopper-d2-stab2-core3cadence-s101"),
]


def load_scalars(path: Path) -> dict[str, list[tuple[int, float]]]:
    data: dict[str, list[tuple[int, float]]] = defaultdict(list)
    if not path.exists():
        return data
    with path.open() as handle:
        for row in csv.DictReader(handle):
            data[row["metric"]].append(
                (int(float(row["environment_step"])), float(row["value"]))
            )
    return data


def dedupe(series: list[tuple[int, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Collapse duplicate step entries (final row is written twice)."""
    seen: dict[int, float] = {}
    for step, value in series:
        seen[step] = value
    steps = np.array(sorted(seen))
    values = np.array([seen[step] for step in steps])
    return steps, values


def style_axis(axis, ylabel: str) -> None:
    axis.set_ylabel(ylabel, color=TEXT_MUTED, fontsize=9)
    axis.grid(True, color=GRID, linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color(GRID)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(colors=TEXT_MUTED, labelsize=8)


def plot_evaluation() -> None:
    figure, axes = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)
    for color, (label, run) in zip(COLORS, RUNS):
        evaluation = load_scalars(ROOT / "runs" / run / "evaluation" / "scalars.csv")
        if "episode_length" not in evaluation:
            continue
        steps, length = dedupe(evaluation["episode_length"])
        axes[0].plot(steps / 1000.0, length, linewidth=1.8, color=color, label=label)
        if "return/jump" in evaluation:
            _, jump = dedupe(evaluation["return/jump"])
            axes[1].plot(steps / 1000.0, jump, linewidth=1.8, color=color, label=label)
    axes[0].set_title(
        "MO-Hopper 500k controls: deterministic greedy evaluation (energy/jump, pref 0.5/0.5)",
        color=TEXT,
        fontsize=11,
        loc="left",
    )
    style_axis(axes[0], "evaluation episode length (steps)")
    axes[0].axhline(500, color=TEXT_MUTED, linewidth=0.8, linestyle=":")
    style_axis(axes[1], "jump return (sum over episode)")
    axes[1].axhline(0, color=TEXT_MUTED, linewidth=0.8)
    axes[1].set_xlabel("environment steps (thousands)", color=TEXT_MUTED, fontsize=9)
    axes[0].legend(loc="lower left", fontsize=8, frameon=False, ncol=2)
    figure.tight_layout()
    figure.savefig(OUT / "eval-all-runs.png", dpi=150, facecolor=SURFACE)
    plt.close(figure)


def plot_q_and_loss() -> None:
    figure, axes = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)
    for color, (label, run) in zip(COLORS, RUNS):
        training = load_scalars(ROOT / "runs" / run / "train" / "scalars.csv")
        if "q/critic_abs_mean" in training:
            steps, q = dedupe(training["q/critic_abs_mean"])
            axes[0].plot(steps / 1000.0, q, linewidth=1.8, color=color, label=label)
        if "loss/critic" in training:
            steps, loss = dedupe(training["loss/critic"])
            axes[1].plot(steps / 1000.0, loss, linewidth=1.4, color=color, label=label)
    axes[0].set_title(
        "Q magnitude and critic loss: divergence shows as a rising |Q| plateau",
        color=TEXT,
        fontsize=11,
        loc="left",
    )
    axes[0].set_yscale("log")
    style_axis(axes[0], "mean |Q| over encountered objectives (log)")
    style_axis(axes[1], "critic loss (smooth L1)")
    axes[1].set_xlabel("environment steps (thousands)", color=TEXT_MUTED, fontsize=9)
    axes[0].legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
    figure.tight_layout()
    figure.savefig(OUT / "q-and-loss.png", dpi=150, facecolor=SURFACE)
    plt.close(figure)


def collect_states(count: int = 512, seed: int = 12345) -> np.ndarray:
    """Fixed observation batch from a seeded random policy; never used for training."""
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


def mechanism_metrics(run: str, states: np.ndarray, preference: np.ndarray) -> dict:
    """Dormant-unit fraction and effective rank for the saved final actor."""
    actor, payload = load_live_actor(ROOT / "runs" / run / "live" / "actor.pt")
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
        # Dohare et al.: dormant when mean |activation| < 10% of the layer mean.
        dormant.append(float((mean_abs < 0.1 * mean_abs.mean()).float().mean()))
        weight = actor.net[index * 2].weight.detach()
        singular = torch.linalg.svdvals(weight)
        probability = singular / singular.sum().clamp_min(1e-12)
        entropy = -(probability * probability.clamp_min(1e-12).log()).sum()
        rank.append(float(entropy.exp()))
    return {
        "dormant": dormant,
        "rank": rank,
        "step": payload.get("step"),
        "preference": payload.get("preference"),
    }


def plot_mechanism() -> None:
    states = collect_states()
    results = []
    for label, run in RUNS:
        actor_path = ROOT / "runs" / run / "live" / "actor.pt"
        if not actor_path.exists():
            continue
        preference = np.zeros(5, dtype=np.float32)
        preference[[3, 1]] = 0.5
        results.append((label, mechanism_metrics(run, states, preference)))

    labels = [label for label, _ in results]
    positions = np.arange(len(labels))
    n_layers = len(results[0][1]["dormant"]) if results else 0
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    width = 0.8 / max(n_layers, 1)
    for layer in range(n_layers):
        values = [result["dormant"][layer] for _, result in results]
        axes[0].bar(positions + (layer - (n_layers - 1) / 2) * width, values, width * 0.92,
                    color=COLORS[layer], label=f"layer {layer + 1}")
    axes[0].set_title("Dormant units (<10% of layer mean |activation|)", color=TEXT, fontsize=10, loc="left")
    style_axis(axes[0], "fraction of hidden units")
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels(labels, rotation=22, ha="right", fontsize=7.5)
    axes[0].legend(fontsize=8, frameon=False)

    for layer in range(n_layers):
        values = [result["rank"][layer] for _, result in results]
        axes[1].bar(positions + (layer - (n_layers - 1) / 2) * width, values, width * 0.92,
                    color=COLORS[layer], label=f"layer {layer + 1}")
    axes[1].set_title("Effective rank of the layer weight (entropy of singular values)",
                      color=TEXT, fontsize=10, loc="left")
    style_axis(axes[1], "effective rank")
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(labels, rotation=22, ha="right", fontsize=7.5)
    axes[1].legend(fontsize=8, frameon=False)
    figure.suptitle(
        "Final-snapshot mechanism check (one age per run; not an age trend)",
        color=TEXT,
        fontsize=11,
        x=0.01,
        ha="left",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(OUT / "mechanism-snapshot.png", dpi=150, facecolor=SURFACE)
    plt.close(figure)
    for label, result in results:
        print(
            f"{label:32s} step={result['step']} "
            f"dormant={[round(v, 3) for v in result['dormant']]} "
            f"rank={[round(v, 2) for v in result['rank']]}"
        )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plot_evaluation()
    plot_q_and_loss()
    plot_mechanism()
    print(f"figures written to {OUT}")


if __name__ == "__main__":
    main()
