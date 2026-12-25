#!/usr/bin/env python3
"""Diagnose why low-containing preferences destabilise the D3 Hopper actor.

Reads only saved snapshot files from ``runs/hopper-d3-history-s101/snapshots``
and writes three CSVs into ``runs/hopper-d3-history-analysis-20261224``:

* ``preference-grid.csv``: greedy evaluation across weights for each objective
  pair and policy snapshot.
* ``behaviour-summary.csv``: per-episode height, action magnitude and returns
  for selected policy/preference combinations.
* ``critic-zero-action.csv``: vector-critic predictions at states from a
  fixed-seed zero-action rollout, next to the zero-policy discounted return.
  The zero policy is a reference, not an optimum; this table only checks
  whether Q components are plausible in magnitude.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from cmorl.hopper_policy import PreferenceActor
from cmorl.hopper_trainer import HopperTrainer
from cmorl.mo_hopper import MOHopperEnv, OBJECTIVES, preference_vector

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = ROOT / "runs" / "hopper-d3-history-s101" / "snapshots"
OUT = ROOT / "runs" / "hopper-d3-history-analysis-20261224"
WEIGHTS = np.round(np.linspace(0.0, 1.0, 11), 1)


def load_actor(path: Path) -> PreferenceActor:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    actor = PreferenceActor(obs_dim=11, preference_dim=5, action_dim=3, hidden_dim=256, layers=2)
    actor.load_state_dict(payload["models"]["actor"])
    actor.eval()
    return actor


def greedy_episodes(actor: PreferenceActor, preference: np.ndarray, *, episodes: int = 5) -> list[dict]:
    env = MOHopperEnv(seed=9101)
    pref = torch.as_tensor(preference, dtype=torch.float32).unsqueeze(0)
    rows = []
    for _ in range(episodes):
        obs = env.reset()
        returns = np.zeros(5, dtype=np.float64)
        heights = []
        actions = []
        while True:
            with torch.no_grad():
                action = actor(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0), pref).squeeze(0).numpy()
            obs, reward, terminated, truncated, info = env.step(action)
            returns += reward
            heights.append(float(info["height"]))
            actions.append(action.copy())
            if terminated or truncated:
                break
        action_array = np.stack(actions)
        rows.append(
            {
                "length": len(heights),
                "terminated": bool(terminated),
                "height_initial": heights[0],
                "height_min": float(min(heights)),
                "height_final": heights[-1],
                "mean_abs_action": float(np.abs(action_array).mean()),
                "max_abs_action": float(np.abs(action_array).max()),
                "returns": returns,
            }
        )
    return rows


def run_preference_grid(actors: dict[str, PreferenceActor]) -> None:
    records = []
    pairs = [("forward_energy", [0, 3]), ("energy_low", [3, 4]), ("low_forward", [4, 0])]
    for policy_name in ("stage1", "stage2", "stage3"):
        actor = actors[policy_name]
        for pair_name, active in pairs:
            for weight in WEIGHTS:
                preference = preference_vector(active, weight=float(weight))
                episodes = greedy_episodes(actor, preference, episodes=5)
                lengths = np.array([row["length"] for row in episodes], dtype=np.float64)
                returns = np.mean([row["returns"] for row in episodes], axis=0)
                records.append(
                    {
                        "policy": policy_name,
                        "preference_pair": pair_name,
                        "weight_first": float(weight),
                        "mean_length": float(lengths.mean()),
                        "mean_abs_action": float(np.mean([row["mean_abs_action"] for row in episodes])),
                        "objective_0": OBJECTIVES[active[0]],
                        "return_0": float(returns[active[0]]),
                        "objective_1": OBJECTIVES[active[1]],
                        "return_1": float(returns[active[1]]),
                    }
                )
    with (OUT / "preference-grid.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def run_behaviour_summary(actors: dict[str, PreferenceActor]) -> None:
    cases = [
        ("stage1", [0, 3], 0.5),
        ("stage1", [0, 3], 0.0),
        ("stage2", [3, 4], 0.5),
        ("stage2", [3, 4], 0.9),
        ("stage2", [3, 4], 1.0),
        ("stage2", [0, 3], 0.5),
        ("stage3", [4, 0], 0.5),
        ("stage3", [4, 0], 0.0),
        ("stage3", [3, 4], 1.0),
    ]
    records = []
    for policy_name, active, weight in cases:
        preference = preference_vector(active, weight=weight)
        episodes = greedy_episodes(actors[policy_name], preference, episodes=5)
        for episode_index, row in enumerate(episodes):
            records.append(
                {
                    "policy": policy_name,
                    "active_0": OBJECTIVES[active[0]],
                    "active_1": OBJECTIVES[active[1]],
                    "weight_first": weight,
                    "episode": episode_index,
                    "length": row["length"],
                    "terminated": row["terminated"],
                    "height_initial": round(row["height_initial"], 4),
                    "height_min": round(row["height_min"], 4),
                    "height_final": round(row["height_final"], 4),
                    "mean_abs_action": round(row["mean_abs_action"], 4),
                    "max_abs_action": round(row["max_abs_action"], 4),
                    **{f"return_{name}": round(float(row["returns"][index]), 3) for index, name in enumerate(OBJECTIVES)},
                }
            )
    with (OUT / "behaviour-summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def run_critic_calibration() -> None:
    cases = {
        "stage1": [0.5, 0.0, 0.0, 0.5, 0.0],
        "stage2": [0.0, 0.0, 0.0, 0.5, 0.5],
        "stage3": [0.5, 0.0, 0.0, 0.0, 0.5],
    }
    snapshot_files = {
        "stage1": "stage_1_forward_energy.pt",
        "stage2": "stage_2_energy_low.pt",
        "stage3": "stage_3_low_forward.pt",
    }
    records = []
    for policy_name, snapshot_file in snapshot_files.items():
        trainer = HopperTrainer.from_snapshot(SNAPSHOTS / snapshot_file)
        env = MOHopperEnv(seed=9101)
        obs = env.reset()
        states = []
        rewards = []
        for _ in range(500):
            states.append(obs.copy())
            obs, reward, terminated, truncated, _ = env.step(np.zeros(3, dtype=np.float32))
            rewards.append(reward)
            if terminated or truncated:
                break
        discounted = np.zeros((len(rewards), 5), dtype=np.float64)
        for index in range(len(rewards) - 1, -1, -1):
            discounted[index] = rewards[index] + (
                0.99 * discounted[index + 1] if index + 1 < len(rewards) else 0.0
            )
        state_tensor = torch.as_tensor(np.stack(states), dtype=torch.float32)
        zero_action = torch.zeros((len(states), 3), dtype=torch.float32)
        preference = torch.as_tensor(cases[policy_name], dtype=torch.float32)
        pref_rows = preference.unsqueeze(0).expand(len(states), -1)
        with torch.no_grad():
            q = torch.minimum(trainer.q1(state_tensor, zero_action, pref_rows), trainer.q2(state_tensor, zero_action, pref_rows))
        q_mean = q.mean(0).numpy()
        true_mean = discounted.mean(0)
        weighted_q = float((q_mean * cases[policy_name]).sum())
        weighted_true = float((true_mean * cases[policy_name]).sum())
        for index, name in enumerate(OBJECTIVES):
            records.append(
                {
                    "policy": policy_name,
                    "preference": str(cases[policy_name]),
                    "objective": name,
                    "q_mean": round(float(q_mean[index]), 2),
                    "zero_policy_discounted_return": round(float(true_mean[index]), 2),
                }
            )
        records.append(
            {
                "policy": policy_name,
                "preference": str(cases[policy_name]),
                "objective": "weighted_sum",
                "q_mean": round(weighted_q, 2),
                "zero_policy_discounted_return": round(weighted_true, 2),
            }
        )
    with (OUT / "critic-zero-action.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    actors = {
        "stage1": load_actor(SNAPSHOTS / "stage_1_forward_energy.pt"),
        "stage2": load_actor(SNAPSHOTS / "stage_2_energy_low.pt"),
        "stage3": load_actor(SNAPSHOTS / "stage_3_low_forward.pt"),
    }
    run_preference_grid(actors)
    run_behaviour_summary(actors)
    run_critic_calibration()
    print(f"wrote diagnostics to {OUT}")


if __name__ == "__main__":
    main()
