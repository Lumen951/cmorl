"""Bounded fixed-trajectory controls for FTN data and update preference coverage.

Two on-policy collectors share a stage-start checkpoint. Each trajectory is then
replayed into two independent learners, exposing identical transitions and replay
indices while changing only the designated update preference rows. Oracle rewards
are used by read-only diagnostics, never by these learners or their collectors.
"""
import argparse
import csv
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib

import torch

from .analysis import write_table
from .core3_probe import (TreeAgent, prepare_environment, restore_agent, sample_preferences)
from .devices import isolated_rng
from .diagnostics import FTNDiagnostics
from .envs import MaskedTree
from .experiment_config import read_config
from .replay import Transition


def anchored_rows(weights, count):
    """Replace a fixed prefix after drawing all default rows, preserving RNG use."""
    if type(count) is not int or not 0 <= count <= len(weights):
        raise ValueError("Anchor count must lie within the preference batch")
    result = weights.clone()
    result[:count] = 0
    result[:count, -1] = 1
    return result


def configure_update_anchor(agent, count):
    if not 0 <= count <= agent.config.batch_size:
        raise ValueError("Invalid anchored row budget")
    original = agent.update_preferences
    agent.update_preferences = lambda: anchored_rows(original(), count)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def tensor_digest(network):
    return digest({name: value.detach().cpu().tolist() for name, value in network.state_dict().items()})


def transition_dict(item):
    return asdict(item)


def collect(agent, definition, steps, anchor_every, *, expected_losses=None, stage_offset=0):
    """Generate original on-policy transitions with a specified behavior schedule."""
    env = MaskedTree(definition, agent.stage)
    transitions, episodes, losses, indices = [], [], [], []
    for episode in range(steps // definition.depth):
        # All groups consume the full original draw even on anchored episodes.
        weights = sample_preferences(1, len(agent.stage.known_ids), agent.preference_rng)
        anchored = bool(anchor_every and episode % anchor_every == 0)
        if anchored:
            weights = anchored_rows(weights, 1)
        preference = weights[0].tolist()
        node = env.reset()
        for offset in range(definition.depth):
            action = agent.act(node, preference, explore=True)
            step = env.step(action)
            item = Transition(node, action, step.reward, step.observation, step.terminated, step.truncated)
            transitions.append(item)
            agent.observe(item)
            node = step.observation
            if len(agent.replay) >= max(agent.config.warmup, agent.config.batch_size):
                before = agent.batch_rng.getstate()
                values, _ = agent.update()
                indices.append(before)
                losses.append(values["q_loss"])
                if expected_losses is not None:
                    assert values["q_loss"] == expected_losses[agent.update_count]
        leaf = node - (2 ** definition.depth - 1)
        episodes.append({"episode": episode, "stage_step": (episode + 1) * definition.depth,
                         "environment_step": stage_offset + (episode + 1) * definition.depth,
                         "behavior_preference": preference, "anchored": anchored, "leaf": leaf,
                         "observed_return": {name: value for name, value in zip(item.reward.objective_ids, item.reward.values)
                                             if value is not None}})
    return {"transitions": transitions, "episodes": episodes, "losses": losses,
            "batch_rng_states": indices, "final_q_sha256": tensor_digest(agent.q),
            "final_target_sha256": tensor_digest(agent.target)}


@torch.no_grad()
def observe(agent, definition, step, visits):
    """Pure-new-objective rollout and observed-label coverage; no writeback."""
    cached = agent.q.shared.activations
    try:
        dimension = len(agent.stage.known_ids)
        weights = torch.zeros(1, dimension, device=agent.device)
        weights[0, -1] = 1
        node, minimum_gap = 0, float("inf")
        for _ in range(definition.depth):
            q = agent.action_values(agent.q, agent.states([node]), weights)[0, :, -1]
            minimum_gap = min(minimum_gap, float((q[1] - q[0]).abs()))
            node = 2 * node + 1 + int(q.argmax())
        leaf = node - (2 ** definition.depth - 1)
        objective = dimension - 1
        rewards = [row[objective] for row in definition.leaf_rewards]
        oracle = max(rewards)
        counts = visits[leaf]
        parents = list(range(63, 127))
        terminal_weights = weights.expand(len(parents), -1)
        terminal_q = agent.action_values(agent.q, agent.states(parents), terminal_weights)[:, :, -1].reshape(-1).cpu()
        observed_mse = (sum((float(terminal_q[index]) - rewards[index]) ** 2 for index in visits) / len(visits)
                        if visits else None)
        return {"stage_step": step, "update": agent.update_count, "leaf": leaf,
                "observed_terminal_pure_new_q_mse": observed_mse,
                "regret": oracle - rewards[leaf], "utility": rewards[leaf], "oracle_utility": oracle,
                "minimum_action_gap": minimum_gap, "chosen_leaf_training_visits": counts,
                "chosen_leaf_label_observed": counts > 0, "distinct_training_leaves": len(visits),
                "training_optimal_leaf_visits": sum(count for index, count in visits.items() if rewards[index] == oracle),
                "training_near_optimal_leaf_visits": sum(count for index, count in visits.items() if oracle - rewards[index] <= 1.5)}
    finally:
        agent.q.shared.activations = cached


def replay(initial, data, definition, config, options, *, anchor_rows, output, label, writer=None):
    """Train on exactly one source stream; no environment interaction in replay."""
    agent = restore_agent(deepcopy(initial), device="cpu")
    configure_update_anchor(agent, anchor_rows)
    visits, terminal_draws, anchored_terminal_draws = Counter(), Counter(), Counter()
    original_sample = agent.replay.sample

    def counted_sample(batch_size, rng):
        selected = original_sample(batch_size, rng)
        for index, item in enumerate(selected):
            if item.terminated:
                leaf = item.next_state - (2 ** definition.depth - 1)
                terminal_draws[leaf] += 1
                if index < anchor_rows:
                    anchored_terminal_draws[leaf] += 1
        return selected

    agent.replay.sample = counted_sample
    rows, losses, details = [], [], []
    diagnostics = FTNDiagnostics(config.diagnostics, definition, config.gamma)
    previous = None

    def record(step):
        nonlocal previous
        row = observe(agent, definition, step, visits)
        row.update(arm=label, changed_leaf=previous is not None and previous != row["leaf"],
                   chosen_leaf_terminal_replay_draws=terminal_draws[row["leaf"]],
                   chosen_leaf_anchored_terminal_replay_draws=anchored_terminal_draws[row["leaf"]])
        previous = row["leaf"]
        rows.append(row)
        if writer is not None:
            for key in ("regret", "distinct_training_leaves", "training_near_optimal_leaf_visits"):
                writer.add_scalar(f"{label}/{key}", row[key], step)
        if step % options["diagnostic_interval"] == 0:
            detail = diagnostics.evaluate(agent, options["stage_index"])
            assert detail["avalanche"]["direct_regret_agrees"]
            details.append({"stage_step": step, **detail})
            if writer is not None:
                for key in ("diagnostics/pair_0_1/quadrature_regret", "diagnostics/prefix_6/mean_regret",
                            "diagnostics/pair_4_5/quadrature_regret"):
                    writer.add_scalar(f"{label}/{key}", detail["scalars"][key], step)

    record(0)
    for step, item in enumerate(data["transitions"], 1):
        # Advance the original behavior preference stream at episode starts even
        # though actions are forced to the already recorded trajectory.
        if (step - 1) % definition.depth == 0:
            sample_preferences(1, len(agent.stage.known_ids), agent.preference_rng)
        agent.observe(item)
        if item.terminated:
            visits[item.next_state - (2 ** definition.depth - 1)] += 1
        if len(agent.replay) >= max(config.warmup, config.batch_size):
            assert agent.batch_rng.getstate() == data["batch_rng_states"][len(losses)]
            values, _ = agent.update()
            losses.append({"stage_step": step, "update": agent.update_count, **values})
            if anchor_rows == 0:
                assert values["q_loss"] == data["losses"][len(losses) - 1]
        if step % options["observation_interval"] == 0:
            record(step)
    assert len(losses) == options["steps"] - config.warmup + 1
    if anchor_rows == 0:
        assert tensor_digest(agent.q) == data["final_q_sha256"]
        assert tensor_digest(agent.target) == data["final_target_sha256"]
    write_table(output / f"{label}-observations.csv", rows)
    write_table(output / f"{label}-train.csv", losses)
    write_table(output / f"{label}-label-exposure.csv", [
        {"leaf": leaf, "training_visits": visits[leaf], "terminal_replay_draws": terminal_draws[leaf],
         "anchored_terminal_replay_draws": anchored_terminal_draws[leaf]}
        for leaf in range(len(definition.leaf_rewards))])
    with (output / f"{label}-diagnostics.jsonl").open("x") as handle:
        for item in details:
            handle.write(json.dumps(item, allow_nan=False) + "\n")
    duration = rows[-1]["stage_step"]
    average = sum((b["stage_step"] - a["stage_step"]) * (a["regret"] + b["regret"]) / 2
                  for a, b in zip(rows, rows[1:])) / duration
    final = details[-1]["scalars"]
    rewards = [reward[-1] for reward in definition.leaf_rewards]
    oracle = max(rewards)
    visited = set(visits)
    low_rows = [row for row in rows if row["regret"] <= 1.5]
    lost = sum(a["regret"] <= 1.5 < b["regret"] for a, b in zip(rows, rows[1:]))
    return {"arm": label, "behavior_anchor_every": options["behavior_anchor_every"] if label in ("behavior", "both") else 0,
            "update_anchor_rows": anchor_rows, "transitions_presented": duration, "updates": len(losses),
            "initial_q_sha256": tensor_digest(restore_agent(deepcopy(initial), device="cpu").q),
            "final_q_sha256": tensor_digest(agent.q), "final_regret": rows[-1]["regret"], "average_regret": average,
            "best_regret": min(row["regret"] for row in rows),
            "near_optimal_fraction": len(low_rows) / len(rows), "near_optimal_to_worse_transitions": lost,
            "near_optimal_to_worse_after_observed_label": sum(
                a["regret"] <= 1.5 < b["regret"] and a["chosen_leaf_label_observed"] for a, b in zip(rows, rows[1:])),
            "near_optimal_to_worse_after_anchored_terminal_draws": sum(
                a["regret"] <= 1.5 < b["regret"] and a["chosen_leaf_anchored_terminal_replay_draws"] > 0
                for a, b in zip(rows, rows[1:])),
            "low_regret_with_unobserved_chosen_leaf": sum(not row["chosen_leaf_label_observed"] for row in low_rows),
            "low_regret_with_observed_chosen_leaf": sum(row["chosen_leaf_label_observed"] for row in low_rows),
            "leaf_changes": sum(row["changed_leaf"] for row in rows),
            "distinct_training_leaves": len(visits),
            "observed_terminal_pure_new_q_final_mse": rows[-1]["observed_terminal_pure_new_q_mse"],
            "training_optimal_leaf_visits": rows[-1]["training_optimal_leaf_visits"],
            "training_near_optimal_leaf_visits": rows[-1]["training_near_optimal_leaf_visits"],
            "best_available_training_regret": min(oracle - rewards[index] for index in visited),
            "mixed_prefix_final_regret": final["diagnostics/prefix_6/mean_regret"],
            "current_pair_final_regret": final["diagnostics/pair_4_5/quadrature_regret"],
            "old_pair_final_regret": final["diagnostics/pair_0_1/quadrature_regret"],
            "old_fixed_q_final_mse": final["diagnostics/fixed_probe/optimal_q_mse"],
            "original_update_reproduces_collector": anchor_rows == 0,
            "replay_samples_verified_identical_within_source": True}


def run_experiment(config_path, output):
    root = Path(__file__).resolve().parents[2]
    with Path(config_path).open("rb") as handle:
        document = tomllib.load(handle)
    options = document["experiment"]
    if set(options) != {"base_config", "reference_run", "seed", "stage_index", "steps", "behavior_anchor_every",
                        "update_anchor_rows", "diagnostic_interval", "observation_interval", "privileged_learning"}:
        raise ValueError("Unexpected or missing experiment options")
    if options["stage_index"] != 4 or options["steps"] != 2100 or options["privileged_learning"] is not False:
        raise ValueError("This bounded protocol requires stage 5, 2100 steps and no privileged learning")
    if options["behavior_anchor_every"] != 2 or options["update_anchor_rows"] != 16:
        raise ValueError("This protocol uses 50% behavior and 16 anchored update rows")
    config, _ = read_config(options["base_config"])
    config = replace(config, seed=options["seed"], device="cpu")
    if config.recycling.method != "none" or config.batch_size != 32 or config.updates_per_step != 1:
        raise ValueError("Coverage protocol requires baseline, batch 32, one update per transition")
    definition, schedule, asset = prepare_environment(config, "runs/assets/core3-ftn-17473bc2-20261203/fruit_data.py")
    reference = Path(options["reference_run"])
    reference_losses = {int(row["update"]): float(row["value"]) for row in
                        csv.DictReader((reference / "train/scalars.csv").open()) if row["metric"] == "q_loss"}
    code = {"commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
            "dirty": bool(subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True))}
    if code["dirty"]:
        raise RuntimeError("Commit implementation and protocol before running the controlled batch")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    manifest = {"purpose": "ftn_stage5_coverage_factorial_not_main_algorithm", "status": "running", "code": code,
                "options": options, "base_configuration": asdict(config), "asset": asset,
                "privileged_data": "evaluation_only", "seed": config.seed,
                "source_files": {str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest()
                                 for folder in ("src", "configs", "tests") for path in (root / folder).rglob("*")
                                 if path.is_file() and path.suffix in (".py", ".toml") and "__pycache__" not in path.parts}}
    def save_manifest():
        temporary = output / ".manifest.tmp"
        temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False))
        temporary.replace(output / "manifest.json")
    save_manifest()
    writer = None
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=str(output / "tensorboard"))
        with isolated_rng(torch.device("cpu"), config.seed):
            agent = TreeAgent(255, config)
            for stage in schedule[:4]:
                agent.start_stage(stage)
                collect(agent, definition, config.steps_per_stage, 0, expected_losses=reference_losses)
            assert agent.update_count == 8148
            agent.start_stage(schedule[4])
            initial = deepcopy(agent.training_state())
            initial_q = tensor_digest(agent.q)
            datasets = {}
            for label, anchor_every in (("original", 0), ("behavior", 2)):
                collector = restore_agent(deepcopy(initial), device="cpu")
                assert tensor_digest(collector.q) == initial_q
                datasets[label] = collect(collector, definition, options["steps"], anchor_every,
                                          expected_losses=reference_losses if label == "original" else None,
                                          stage_offset=8400)
                with (output / f"{label}-transitions.jsonl").open("x") as handle:
                    for item in datasets[label]["transitions"]:
                        handle.write(json.dumps(transition_dict(item), allow_nan=False) + "\n")
                with (output / f"{label}-episodes.jsonl").open("x") as handle:
                    for item in datasets[label]["episodes"]:
                        handle.write(json.dumps(item, allow_nan=False) + "\n")
            summaries = []
            for label, dataset, count in (("baseline", "original", 0), ("update", "original", 16),
                                          ("behavior", "behavior", 0), ("both", "behavior", 16)):
                summary = replay(initial, datasets[dataset], definition, config, options,
                                 anchor_rows=count, output=output, label=label, writer=writer)
                summary["source_dataset"] = dataset
                summary["source_transition_sha256"] = sha256((output / f"{dataset}-transitions.jsonl").read_bytes()).hexdigest()
                summaries.append(summary)
            assert len({row["initial_q_sha256"] for row in summaries}) == 1
            assert summaries[0]["source_transition_sha256"] == summaries[1]["source_transition_sha256"]
            assert summaries[2]["source_transition_sha256"] == summaries[3]["source_transition_sha256"]
            write_table(output / "summary.csv", summaries)
            with (output / "summary.json").open("x") as handle:
                json.dump({"purpose": manifest["purpose"], "arms": summaries,
                           "shared_history_environment_steps": 8400, "shared_history_updates": 8148,
                           "source_collection_environment_steps": 4200, "source_collection_updates": 4074,
                           "fixed_stream_learner_updates": 8148, "extra_environment_steps_in_replay": 0,
                           "historical_update_losses_matched": len(reference_losses),
                           "limitations": ["one seed and one stage", "two distinct source trajectories",
                                           "pure behavior does not guarantee discovery of good leaves",
                                           "fixed-stream update controls are off-policy and do not recollect actions",
                                           "not a plasticity-age test or an algorithm superiority test"]}, handle, indent=2, allow_nan=False)
        manifest.update(status="completed", wall_seconds=time.monotonic() - started)
    except BaseException as error:
        manifest.update(status="failed", error=repr(error), wall_seconds=time.monotonic() - started)
        raise
    finally:
        if writer is not None:
            writer.close()
        torch.set_num_threads(threads)
        manifest["artifacts"] = {str(path.relative_to(output)): {"bytes": path.stat().st_size,
                                                                 "sha256": sha256(path.read_bytes()).hexdigest()}
                                 for path in output.rglob("*") if path.is_file() and path.name != "manifest.json"}
        save_manifest()
    print(json.dumps(summaries, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ftn7-coverage-control.toml"))
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_experiment(args.config, args.run_dir)


if __name__ == "__main__":
    main()
