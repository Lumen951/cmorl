#!/usr/bin/env python3
"""Fixed-panel evaluation of the H2/H3 energy_jump branch snapshots.

Compares each parent snapshot with its 25k-step branch checkpoint under the
new energy/jump preference and the three previously encountered preference
pairs.  Every policy/preference pair uses the same fresh evaluation environment
seed and 20 greedy episodes; all five rewards are recorded.  This script is
analysis only and never writes back to a checkpoint or training replay.
"""

from __future__ import annotations

import csv
from pathlib import Path

import torch

from cmorl.hopper_policy import PreferenceActor
from cmorl.mo_hopper import MOHopperEnv, OBJECTIVES, preference_vector

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "hopper-d3-jump-branches-analysis-20261224"
EPISODES = 20
EVAL_SEED = 9101
PREFERENCES = [
    ("forward_energy", [0, 3]),
    ("energy_jump", [3, 1]),
    ("energy_low", [3, 4]),
    ("low_forward", [4, 0]),
]
POLICIES = [
    ("H2-start", "runs/hopper-d3-history-s101/snapshots/stage_2_energy_low.pt"),
    ("H2-branch", "runs/hopper-d3-h2-energy-jump-25k-s101/snapshots/stage_3_energy_jump.pt"),
    ("H3-start", "runs/hopper-d3-history-s101/snapshots/stage_3_low_forward.pt"),
    ("H3-branch", "runs/hopper-d3-h3-energy-jump-25k-s101/snapshots/stage_4_energy_jump.pt"),
]


def load_actor(path: Path) -> PreferenceActor:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    actor = PreferenceActor(obs_dim=11, preference_dim=5, action_dim=3, hidden_dim=256, layers=2)
    actor.load_state_dict(payload["models"]["actor"])
    actor.eval()
    return actor


def evaluate(actor: PreferenceActor, active: list[int]) -> tuple[list[float], float]:
    env = MOHopperEnv(seed=EVAL_SEED)
    preference = torch.as_tensor(preference_vector(active)).unsqueeze(0)
    returns = [0.0] * len(OBJECTIVES)
    length = 0
    for _ in range(EPISODES):
        obs = env.reset()
        while True:
            with torch.no_grad():
                action = actor(
                    torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0), preference
                ).squeeze(0).numpy()
            obs, rewards, terminated, truncated, _ = env.step(action)
            returns = [total + float(reward) for total, reward in zip(returns, rewards)]
            length += 1
            if terminated or truncated:
                break
    return [total / EPISODES for total in returns], length / EPISODES


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, relative in POLICIES:
        actor = load_actor(ROOT / relative)
        for preference_name, active in PREFERENCES:
            returns, length = evaluate(actor, active)
            row = {
                "policy": label,
                "preference": preference_name,
                "episode_length": length,
                **{name: value for name, value in zip(OBJECTIVES, returns)},
            }
            rows.append(row)
            print(row)
    with (OUT / "branch-fixed-panel.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
