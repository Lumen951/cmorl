"""Bounded single-event parameter/state factorial using trusted FTN checkpoints.

Frozen Bellman targets use only the checkpoint's visible labels and reward table.
Oracle rewards are used solely by evaluate_agent, never to build fitting targets.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
import tomllib

import torch
import torch.nn.functional as F

from .analysis import write_table
from .core3_probe import evaluate_agent, prepare_environment, restore_agent, sample_preferences
from .networks import bellman_target, completed_reward
from .tracking import config_digest

ARMS = ("none", "parameters_only", "state_only", "both")


def tensor_hash(values):
    digest = sha256()
    for value in values:
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def fixed_panel(agent, seed):
    rng = random.Random(seed)
    indices = rng.sample(range(len(agent.replay._items)), 512)
    items = list(agent.replay._items)
    transitions = [items[index] for index in indices]
    states = agent.states([item.state for item in transitions])
    actions = agent.actions([item.action for item in transitions])
    next_states = agent.states([item.next_state for item in transitions])
    dimension = len(agent.stage.known_ids)
    values = torch.tensor([[v if v is not None else 0.0 for v in item.reward.values[:dimension]]
                           for item in transitions], dtype=torch.float32)
    mask = torch.tensor([item.reward.observed_mask[:dimension] for item in transitions])
    terminated = torch.tensor([item.terminated for item in transitions])
    preferences = sample_preferences(512, dimension, rng)
    with torch.no_grad():
        prediction = agent.reward_table.predict(transitions, agent.stage.known_ids, device="cpu")
        rewards = completed_reward(prediction, values, mask)
        candidates = agent.action_values(agent.target, next_states, preferences)
        best = (candidates * preferences.unsqueeze(1)).sum(-1).argmax(-1)
        targets = bellman_target(rewards, candidates[torch.arange(512), best], terminated, agent.config.gamma)
    return (states, actions, preferences, targets), indices


def prepare_factorial(agent, panel):
    """Generate one shared selection/initialization; apply factors to copies only."""
    native = deepcopy(agent)
    with torch.no_grad():
        native.q(*[x[:32] for x in panel[:3]])
    event = native.recycler.step(native.q, native.target, native.q_optimizer, native.update_count + 1)
    if event is None:
        raise ValueError("No CBP event at the specified snapshot/panel; no artificial selection is allowed")
    arms = {}
    for label in ARMS:
        branch = deepcopy(agent)
        if label in ("parameters_only", "both"):
            branch.q.load_state_dict(native.q.state_dict())
        if label in ("state_only", "both"):
            branch.q_optimizer.load_state_dict(deepcopy(native.q_optimizer.state_dict()))
        arms[label] = branch
    return arms, event


def policy_rows(agent, definition, schedule, stage, step, arm):
    groups = evaluate_agent(agent, definition, schedule[:stage])
    return [{"arm": arm, "fit_update": step, "task": task,
             "regret": groups[f"phase-{task}"]["mean_regret"]} for task in range(1, stage + 1)]


def probe(run, stage, updates):
    manifest = json.loads((run / "manifest.json").read_text())
    config = tomllib.loads((run / "config.resolved.toml").read_text())
    if manifest["status"] != "completed" or config_digest(config) != manifest["config_sha256"]:
        raise ValueError(f"Incomplete or changed run: {run}")
    if config["recycling"]["method"] != "cbp":
        raise ValueError("This probe requires the native CBP snapshot and its age/utility history")
    path = run / f"checkpoints/stage-{stage - 1:02d}.pt"
    expected = next(item["sha256"] for item in manifest["artifacts"] if item["path"] == str(path.relative_to(run)))
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Changed checkpoint: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["stage_count"] != stage or state["config"]["seed"] != config["seed"]:
        raise ValueError("Checkpoint identity mismatch")
    agent = restore_agent(state, device="cpu")
    panel, indices = fixed_panel(agent, 916003 + config["seed"] + stage * 100)
    definition, schedule, _ = prepare_environment(agent.config, Path("runs/assets/core3-ftn-17473bc2-20261203/fruit_data.py"))
    return run_panel(agent, panel, indices, definition, schedule, stage, updates, expected)


def run_panel(agent, panel, indices, definition, schedule, stage, updates, checkpoint_hash):
    arms, event = prepare_factorial(agent, panel)
    curves, policies, summary = [], [], []
    with torch.no_grad():
        prediction_before = agent.q(*panel[:3]).clone()
    for label, branch in arms.items():
        values = []
        with torch.no_grad():
            event_prediction = branch.q(*panel[:3])
            event_shift = float((event_prediction - prediction_before).abs().mean())
        for step in range(updates + 1):
            if step:
                branch.q_optimizer.zero_grad(set_to_none=True)
                F.mse_loss(branch.q(*[x[:256] for x in panel[:3]]), panel[3][:256]).backward()
                branch.q_optimizer.step()
            with torch.no_grad():
                prediction = branch.q(*panel[:3])
                train = float(F.mse_loss(prediction[:256], panel[3][:256]))
                heldout = float(F.mse_loss(prediction[256:], panel[3][256:]))
            curves.append({"arm": label, "fit_update": step, "train_mse": train, "heldout_mse": heldout})
            values.append(heldout)
            if step in (0, 1, 5, 20, updates):
                policies.extend(policy_rows(branch, definition, schedule, stage, step, label))
        summary.append({"arm": label, "event_mean_abs_q_change": event_shift,
                        "initial_heldout_mse": values[0], "final_heldout_mse": values[-1],
                        "heldout_auc": sum((a+b)/2 for a,b in zip(values, values[1:])) / updates})
    policies.extend(policy_rows(agent, definition, schedule, stage, -1, "reference"))
    meta = {"checkpoint_sha256": checkpoint_hash, "panel_sha256": tensor_hash(panel),
            "train_replay_indices": indices[:256], "heldout_replay_indices": indices[256:],
            "event": event, "source_update": agent.update_count,
            "target_policy": "frozen_original_bellman_labels_no_target_sync_factor",
            "selection_policy": "single_pre_optimizer_counterfactual_on_panel_first32"}
    return curves, policies, summary, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=100)
    args = parser.parse_args()
    if not 1 <= args.updates <= 100:
        raise ValueError("Bounded probe permits 1–100 updates")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    curves, policies, summaries, metadata = [], [], [], []
    for seed in (1, 2, 3):
        for stage in (4, 5):
            run = Path(f"runs/ftn7-wide-recycling-20261215-cbp-s{seed}")
            c, p, s, meta = probe(run, stage, args.updates)
            identity = {"seed": seed, "stage": stage}
            curves.extend({**identity, **row} for row in c)
            policies.extend({**identity, **row} for row in p)
            summaries.extend({**identity, **row} for row in s)
            metadata.append({**identity, **meta})
            print(f"Completed seed={seed}, stage={stage}", flush=True)
    write_table(args.output / "curves.csv", curves)
    write_table(args.output / "policy.csv", policies)
    write_table(args.output / "summary.csv", summaries)
    (args.output / "protocol.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    files = [Path(__file__), Path("src/cmorl/plasticity.py"), Path("src/cmorl/core3_probe.py"),
             Path("src/cmorl/networks.py"), Path("uv.lock")]
    provenance = {"purpose": "single_event_frozen_td_factorial_not_unseen_task_learning",
                  "status": "completed", "independent_training_seeds": [1, 2, 3],
                  "stages": [4, 5], "updates_per_arm": args.updates,
                  "environment_interactions": 0,
                  "source_files": {str(p): sha256(p.read_bytes()).hexdigest() for p in files},
                  "artifacts": {p.name: sha256(p.read_bytes()).hexdigest()
                                for p in args.output.iterdir() if p.is_file()}}
    (args.output / "manifest.json").write_text(json.dumps(provenance, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
