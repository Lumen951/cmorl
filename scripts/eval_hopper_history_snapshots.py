#!/usr/bin/env python3
"""Privileged snapshot retention check for the D3 Hopper history run.

For each saved policy (stage 1 end, stage 2 end, latest live actor) and each
preference pair already encountered by that policy, run the same deterministic
greedy evaluation as training but *record all five rewards*.  This is analysis
only: none of these rewards enter training, replay, or the reward model.
It writes ``snapshot-retention.png`` and ``snapshot-retention.csv`` into
``runs/hopper-d3-history-analysis-20261224``.
"""

from __future__ import annotations

import csv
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
STAGE_COLORS = ["#257de0", "#f47230", "#00b894"]

PREFERENCES = [
    ("forward_energy", [0, 3]),
    ("energy_low", [3, 4]),
    ("low_forward", [4, 0]),
]
EPISODES = 5


def load_policies() -> list[tuple[str, int, PreferenceActor]]:
    policies: list[tuple[str, int, PreferenceActor]] = []
    snapshot_dir = RUN / "snapshots"
    for filename, label in [
        ("stage_1_forward_energy.pt", "stage 1 end"),
        ("stage_2_energy_low.pt", "stage 2 end"),
        ("stage_3_low_forward.pt", "stage 3 end"),
    ]:
        path = snapshot_dir / filename
        if not path.exists():
            continue
        payload = torch.load(path, map_location="cpu", weights_only=False)
        actor = PreferenceActor(obs_dim=11, preference_dim=5, action_dim=3, hidden_dim=256, layers=2)
        actor.load_state_dict(payload["models"]["actor"])
        actor.eval()
        policies.append((label, int(payload["stats"]["env_steps"]), actor))
    if not (RUN / "snapshots" / "stage_3_low_forward.pt").exists():
        live_path = RUN / "live" / "actor.pt"
        if live_path.exists():
            actor, payload = load_live_actor(live_path)
            policies.append(("stage 3 live", int(payload.get("step", 0)), actor))
    return policies


def evaluate_all_rewards(actor: PreferenceActor, active: list[int], episodes: int = EPISODES) -> tuple[np.ndarray, float]:
    env = MOHopperEnv(seed=9101)
    preference = torch.as_tensor(preference_vector(active)).unsqueeze(0)
    returns = np.zeros(len(OBJECTIVES), dtype=np.float64)
    length = 0
    for _ in range(episodes):
        obs = env.reset()
        while True:
            with torch.no_grad():
                action = actor(
                    torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0), preference
                ).squeeze(0).numpy()
            obs, rewards, terminated, truncated, _ = env.step(action)
            returns += rewards
            length += 1
            if terminated or truncated:
                break
    return returns / episodes, length / episodes


def main() -> None:
    policies = load_policies()
    records = []
    for label, step, actor in policies:
        encountered = {0, 3} if label == "stage 1 end" else {0, 3, 4}
        for preference_name, active in PREFERENCES:
            if not set(active) <= encountered:
                continue
            returns, length = evaluate_all_rewards(actor, active)
            records.append(
                {
                    "policy": label,
                    "step": step,
                    "preference": preference_name,
                    "episode_length": length,
                    "forward": returns[0],
                    "jump": returns[1],
                    "backward": returns[2],
                    "energy": returns[3],
                    "low": returns[4],
                }
            )
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "snapshot-retention.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    # Grouped bar chart: preference pair on x, policy snapshot as series.
    groups = [name for name, _ in PREFERENCES]
    policy_labels = [label for label, _, _ in policies]
    policy_display = [f"{label} ({step / 1000:.0f}k)" for label, step, _ in policies]
    positions = np.arange(len(groups))
    width = 0.8 / max(len(policy_labels), 1)
    figure, axis = plt.subplots(figsize=(10, 4.8))
    for policy_index, (label, display) in enumerate(zip(policy_labels, policy_display)):
        values = []
        for preference_name in groups:
            match = next((r for r in records if r["policy"] == label and r["preference"] == preference_name), None)
            values.append(0.0 if match is None else match["episode_length"])
        bars = axis.bar(
            positions + (policy_index - (len(policy_labels) - 1) / 2) * width,
            values,
            width * 0.92,
            color=STAGE_COLORS[policy_index],
            label=display,
        )
        for bar, value, preference_name in zip(bars, values, groups):
            if value > 0:
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 8,
                    f"{value:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=TEXT_MUTED,
                )
    axis.axhline(500, color=TEXT_MUTED, linewidth=0.8, linestyle=":")
    axis.set_ylim(0, 620)
    axis.set_xticks(positions)
    axis.set_xticklabels(
        ["forward + energy\n(stage 1)", "energy + low\n(stage 2)", "low + forward\n(stage 3)"],
        fontsize=9,
        color=TEXT,
    )
    axis.set_ylabel("evaluation episode length (steps)", color=TEXT_MUTED, fontsize=9)
    axis.set_title(
        "D3 history snapshots under each encountered preference pair (all rewards recorded; greedy eval, 5 episodes)",
        color=TEXT,
        fontsize=10.5,
        loc="left",
    )
    axis.grid(True, axis="y", color=GRID, linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color(GRID)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(colors=TEXT_MUTED, labelsize=8)
    axis.legend(fontsize=8.5, frameon=False, loc="upper right")
    figure.tight_layout()
    figure.savefig(OUT / "snapshot-retention.png", dpi=150, facecolor=SURFACE)
    plt.close(figure)
    for record in records:
        print(record)


if __name__ == "__main__":
    main()
