#!/usr/bin/env python3
"""Fixed-target fitting probe for the saved D3 Hopper snapshots.

Adapted from Lyle et al. (2022, 2023): a checkpoint's plasticity is measured
by how much it can reduce loss on a new, fixed regression target under a fixed
optimization budget.  The teacher target comes from an independent random MLP;
inputs, minibatch order and update budget are identical across checkpoints.

This is an auxiliary mechanism probe, not a substitute for the matched
from-scratch new-task control.  Outputs ``plasticity-probe.csv`` in
``runs/hopper-d3-history-analysis-20261224``.
"""

from __future__ import annotations

import copy
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cmorl.hopper_policy import PreferenceActor
from cmorl.hopper_trainer import HopperTrainer
from cmorl.mo_hopper import MOHopperEnv

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = ROOT / "runs" / "hopper-d3-history-s101" / "snapshots"
OUT = ROOT / "runs" / "hopper-d3-history-analysis-20261224"
STEPS = 1500
BATCH = 256
LR = 1e-3
DEVICE = "cpu"


def collect_inputs(count: int = 1024, seed: int = 12345) -> tuple[torch.Tensor, torch.Tensor]:
    env = MOHopperEnv(seed=seed)
    rng = np.random.default_rng(seed)
    states = []
    observation = env.reset()
    while len(states) < count:
        action = rng.uniform(env.action_low, env.action_high)
        observation, _, terminated, truncated, _ = env.step(action)
        states.append(observation)
        if terminated or truncated:
            observation = env.reset()
    states_array = np.stack(states[:count]).astype(np.float32)
    pref_rng = np.random.default_rng(seed + 1)
    preferences = pref_rng.dirichlet(np.ones(5, dtype=np.float64), size=count).astype(np.float32)
    return torch.as_tensor(states_array), torch.as_tensor(preferences)


def make_teacher(input_dim: int, output_dim: int, seed: int = 777) -> nn.Module:
    generator = torch.Generator().manual_seed(seed)
    teacher = nn.Sequential(
        nn.Linear(input_dim, 64),
        nn.Tanh(),
        nn.Linear(64, output_dim),
    )
    with torch.no_grad():
        for parameter in teacher.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)
    teacher.eval()
    return teacher


def load_actor_state(path: Path) -> tuple[dict, dict | None]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload["models"]["actor"], payload["optimizers"]["actor"]


def run_probe(
    name: str,
    state_dict: dict,
    optimizer_state: dict | None,
    *,
    restore_optimizer: bool,
) -> dict:
    states, preferences = collect_inputs()
    inputs = torch.cat([states, preferences], dim=-1)
    teacher = make_teacher(inputs.shape[1], 3)
    with torch.no_grad():
        target = teacher(inputs)
    actor = PreferenceActor(obs_dim=11, preference_dim=5, action_dim=3, hidden_dim=256, layers=2)
    actor.load_state_dict(state_dict)
    actor.train()
    with torch.no_grad():
        initial_prediction = actor(states, preferences)
    # Follow the probe offset convention: shift the target mean to the
    # checkpoint's initial output mean so checkpoints are compared on a
    # comparable regression difficulty.
    target = target - target.mean(0, keepdim=True) + initial_prediction.mean(0, keepdim=True)
    optimizer = torch.optim.Adam(actor.parameters(), lr=LR)
    if restore_optimizer and optimizer_state is not None:
        try:
            optimizer.load_state_dict(copy.deepcopy(optimizer_state))
            for group in optimizer.param_groups:
                group["lr"] = LR
        except Exception:
            restore_optimizer = False
    loss_fn = nn.MSELoss()
    permutation_generator = torch.Generator().manual_seed(4242)
    initial_loss = float(loss_fn(actor(states, preferences), target).item())
    for _ in range(STEPS):
        indices = torch.randint(0, len(states), (BATCH,), generator=permutation_generator)
        obs_batch = states[indices]
        pref_batch = preferences[indices]
        target_batch = target[indices]
        prediction = actor(obs_batch, pref_batch)
        loss = loss_fn(prediction, target_batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    actor.eval()
    with torch.no_grad():
        final_loss = float(loss_fn(actor(states, preferences), target).item())
    return {
        "probe_source": name,
        "optimizer": "restored" if restore_optimizer else "fresh",
        "initial_loss": round(initial_loss, 5),
        "final_loss": round(final_loss, 5),
        "loss_drop": round(initial_loss - final_loss, 5),
        "relative_drop": round((initial_loss - final_loss) / max(initial_loss, 1e-12), 4),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    # Random-initialization reference with the same architecture and seed.
    torch.manual_seed(123)
    actor_init = PreferenceActor(obs_dim=11, preference_dim=5, action_dim=3, hidden_dim=256, layers=2)
    records.append(run_probe("random_init", actor_init.state_dict(), None, restore_optimizer=False))
    for name, filename in [
        ("stage1", "stage_1_forward_energy.pt"),
        ("stage2", "stage_2_energy_low.pt"),
        ("stage3", "stage_3_low_forward.pt"),
    ]:
        state, optimizer_state = load_actor_state(SNAPSHOTS / filename)
        records.append(run_probe(name, state, optimizer_state, restore_optimizer=False))
        records.append(run_probe(name, state, optimizer_state, restore_optimizer=True))
    with (OUT / "plasticity-probe.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    for record in records:
        print(record)


if __name__ == "__main__":
    main()
