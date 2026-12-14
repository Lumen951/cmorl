"""Controlled target-switch plasticity probe for fixed-structure FTN agents.

This probe is deliberately separate from the five-stage CORE3 runner.  It keeps
both objective slots and the GRU input length fixed from initialization, exposes
only the first objective during history training, and exposes both objectives at
the switch.  Every age branch then receives the same fixed transitions and the
same replay/preference random streams.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import csv
import json
from pathlib import Path
import random
import subprocess
import time
import tomllib

import torch
from torch.nn import functional as F

from .contracts import ObjectiveStage, ObservedReward
from .core3_probe import ProbeConfig, TreeAgent
from .devices import isolated_rng
from .envs import MaskedTree, TreeDefinition
from .evaluation import evaluate
from .ftn import load_ftn_definition
from .replay import Transition


@dataclass(frozen=True)
class AgeProbeOptions:
    asset: str
    output: str
    seed: int = 1
    old_objective: str = "protein"
    new_objective: str = "water"
    old_updates: tuple[int, ...] = (0, 500, 2000, 8000)
    history_episodes: int = 300
    switch_episodes: int = 300
    new_updates: int = 1600
    record_interval: int = 20
    width: int = 64
    batch_size: int = 32
    replay_capacity: int = 10000
    warmup: int = 64
    learning_rate: float = 0.0003
    gamma: float = 0.99
    evaluation_gamma: float = 1.0
    epsilon: float = 0.2
    target_tau: float = 0.005
    weight_decay: float = 0.0

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for name in ("history_episodes", "switch_episodes", "new_updates", "record_interval",
                     "width", "batch_size", "replay_capacity", "warmup"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.old_updates) is not tuple or not self.old_updates:
            raise ValueError("old_updates must be a nonempty tuple")
        if any(type(value) is not int or value < 0 for value in self.old_updates):
            raise ValueError("old_updates must contain nonnegative integers")
        if tuple(sorted(set(self.old_updates))) != self.old_updates:
            raise ValueError("old_updates must be sorted and unique")
        if not self.old_objective or not self.new_objective or self.old_objective == self.new_objective:
            raise ValueError("old and new objectives must be distinct")
        for name in ("learning_rate", "gamma", "evaluation_gamma", "epsilon", "target_tau"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not torch.isfinite(torch.tensor(float(value))):
                raise ValueError(f"{name} must be finite")
        if not 0 <= self.gamma <= 1 or not 0 <= self.evaluation_gamma <= 1:
            raise ValueError("discounts must lie in [0, 1]")
        if not 0 <= self.epsilon <= 1 or not 0 <= self.target_tau <= 1:
            raise ValueError("epsilon and target_tau must lie in [0, 1]")
        if self.replay_capacity < max(self.batch_size, self.warmup):
            raise ValueError("replay_capacity must cover batch_size and warmup")


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False, default=str).encode()).hexdigest()


def _definition(full, options):
    try:
        old_index = full.objective_ids.index(options.old_objective)
        new_index = full.objective_ids.index(options.new_objective)
    except ValueError as error:
        raise ValueError("Age probe objectives must occur in the supplied FTN asset") from error
    rewards = tuple((row[old_index], row[new_index]) for row in full.leaf_rewards)
    return TreeDefinition((options.old_objective, options.new_objective), rewards)


def _mask_reward(reward, visible):
    return ObservedReward(
        reward.objective_ids,
        tuple(value if name in visible else None
              for name, value in zip(reward.objective_ids, reward.values)),
    )


def _fixed_transitions(definition, episodes, seed, visible):
    """Generate one deterministic action stream and apply a visibility mask."""
    env = MaskedTree(definition, ObjectiveStage("full", definition.objective_ids,
                                                definition.objective_ids))
    rng = random.Random(seed)
    rows = []
    for _ in range(episodes):
        state = env.reset()
        for _ in range(definition.depth):
            action = rng.randrange(2)
            step = env.step(action)
            rows.append(Transition(state, action, _mask_reward(step.reward, visible),
                                   step.observation, step.terminated, step.truncated))
            state = step.observation
    return rows


def _config(options):
    from .plasticity import RecyclingConfig
    from .diagnostics import DiagnosticsConfig
    return ProbeConfig(
        seed=options.seed, steps_per_stage=7, width=options.width,
        batch_size=options.batch_size, replay_capacity=options.replay_capacity,
        warmup=options.warmup, learning_rate=options.learning_rate, gamma=options.gamma,
        epsilon=options.epsilon, target_interval=1, eval_interval=options.record_interval,
        updates_per_step=1, weight_decay=options.weight_decay, next_state_coefficient=1.0,
        train_reward_encoder_after_first=False, environment="ftn7", device="cpu",
        target_tau=options.target_tau, evaluation_gamma=options.evaluation_gamma,
        recycling=RecyclingConfig(method="none"), diagnostics=DiagnosticsConfig(enabled=False),
    )


def _new_stage(options):
    return ObjectiveStage("target-switch", (options.old_objective, options.new_objective),
                          (options.old_objective, options.new_objective))


def _history_stage(options):
    return ObjectiveStage("history", (options.old_objective, options.new_objective),
                          (options.old_objective,))


def _make_agent(options, definition, stage):
    agent = TreeAgent(2 ** (definition.depth + 1) - 1, _config(options))
    agent.start_stage(stage)
    return agent


def _prepare_history(options, definition):
    stage = _history_stage(options)
    transitions = _fixed_transitions(definition, options.history_episodes, options.seed + 5100,
                                     (options.old_objective,))
    agent = _make_agent(options, definition, stage)
    agent.loss_objective_indices = (0,)
    agent.update_preferences = lambda: torch.tensor(
        [[1.0, 0.0]] * agent.config.batch_size, dtype=torch.float32, device=agent.device)
    for transition in transitions:
        agent.observe(transition)
    target_ages = iter(options.old_updates)
    next_age = next(target_ages, None)
    snapshots = {}
    while next_age is not None:
        while agent.update_count < next_age:
            if len(agent.replay) < max(agent.config.batch_size, agent.config.warmup):
                raise RuntimeError("History data is too short for the configured warmup")
            agent.update()
        snapshots[next_age] = deepcopy(agent.training_state())
        next_age = next(target_ages, None)
    return snapshots, transitions


def _q_values(agent, definition, preference):
    nodes = list(range(2 ** definition.depth - 1))
    weights = torch.tensor([preference] * len(nodes), dtype=torch.float32, device=agent.device)
    with torch.no_grad():
        values = agent.action_values(agent.q, agent.states(nodes), weights)
    return nodes, values.cpu()


def _exact_new_q(definition, nodes, action, new_index=1, gamma=0.99):
    base = 2 ** definition.depth - 1
    targets = []
    for node in nodes:
        depth = (node + 1).bit_length() - 1
        child = 2 * node + 1 + action
        child_depth = depth + 1
        remaining = definition.depth - child_depth
        first_leaf_node = (2 ** remaining) * child + (2 ** remaining - 1)
        last_leaf_node = first_leaf_node + 2 ** remaining - 1
        first_leaf = first_leaf_node - base
        last_leaf = last_leaf_node - base
        best = max(definition.leaf_rewards[leaf][new_index]
                   for leaf in range(first_leaf, last_leaf + 1))
        targets.append(best * gamma ** remaining)
    return torch.tensor(targets, dtype=torch.float32)


def _metrics(agent, definition, switch_stage, switch_transitions, local_update):
    pure = (0.0, 1.0)
    policy = lambda node, weights: agent.act(node, weights)
    pure_row = evaluate(definition, policy, pure, agent.config.evaluation_gamma)
    nodes, values = _q_values(agent, definition, pure)
    exact_left = _exact_new_q(definition, nodes, 0, gamma=agent.config.gamma)
    exact_right = _exact_new_q(definition, nodes, 1, gamma=agent.config.gamma)
    predicted = torch.stack((values[:, 0, 1], values[:, 1, 1]), dim=1)
    exact = torch.stack((exact_left, exact_right), dim=1)
    q_mse = float(F.mse_loss(predicted, exact))
    terminals = [row for row in switch_transitions if row.terminated]
    terminal_mse = None
    if terminals:
        states = agent.states([row.state for row in terminals])
        actions = agent.actions([row.action for row in terminals])
        preferences = torch.tensor([[0.0, 1.0]] * len(terminals), dtype=torch.float32, device=agent.device)
        with torch.no_grad():
            prediction = agent.q(states, actions, preferences)[:, 1].cpu()
        labels = torch.tensor([row.reward.values[1] for row in terminals], dtype=torch.float32)
        terminal_mse = float(F.mse_loss(prediction, labels))
    return {
        "age_update": None,
        "new_update": local_update,
        "pure_new_regret": float(pure_row["utility_regret"]),
        "pure_new_leaf": pure_row["leaf"],
        "new_q_mse": q_mse,
        "new_terminal_q_mse": terminal_mse,
        "new_transition_count": len(switch_transitions),
        "new_terminal_count": len(terminals),
    }


def _run_age(options, state, definition, switch_transitions, age):
    agent = __import__("cmorl.core3_probe", fromlist=["restore_agent"]).restore_agent(
        deepcopy(state), device="cpu")
    agent.start_stage(_new_stage(options))
    agent.loss_objective_indices = (1,)
    agent.update_preferences = lambda: torch.tensor(
        [[0.0, 1.0]] * agent.config.batch_size, dtype=torch.float32, device=agent.device)
    for transition in switch_transitions:
        agent.observe(transition)
    agent.preference_rng.seed(options.seed + 8801)
    agent.batch_rng.seed(options.seed + 8802)
    rows = []
    row = _metrics(agent, definition, agent.stage, switch_transitions, 0)
    row["age_update"] = age
    rows.append(row)
    for local_update in range(1, options.new_updates + 1):
        agent.update()
        if local_update % options.record_interval == 0 or local_update == options.new_updates:
            row = _metrics(agent, definition, agent.stage, switch_transitions, local_update)
            row["age_update"] = age
            rows.append(row)
    return rows, agent


def _write_csv(path, rows):
    fields = list(rows[0])
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _plot(output, rows, options):
    import matplotlib.pyplot as plt

    colors = {0: "#257de0", 500: "#f47230", 2000: "#00b894", 8000: "#f2a600"}
    ages = sorted({row["age_update"] for row in rows})
    labels = {age: f"History updates {age:,}" for age in ages}
    figure, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=False)
    figure.subplots_adjust(left=0.065, right=0.99, top=0.85, bottom=0.21, wspace=0.15)
    markers = {0: "o", 500: "s", 2000: "^", 8000: "D"}
    for age in ages:
        points = [row for row in rows if row["age_update"] == age]
        color = colors.get(age, "#6a4ce2")
        marker = markers.get(age, "o")
        axes[0].plot([row["new_update"] for row in points],
                     [row["pure_new_regret"] for row in points],
                     color=color, linewidth=2, marker=marker, markersize=5, label=labels[age])
        axes[1].plot([row["new_update"] for row in points],
                     [row["new_q_mse"] for row in points],
                     color=color, linewidth=2, marker=marker, markersize=5, label=labels[age])
        initial = points[0]["new_q_mse"]
        axes[2].plot([row["new_update"] for row in points],
                     [row["new_q_mse"] / initial for row in points],
                     color=color, linewidth=2, marker=marker, markersize=5, label=labels[age])
    axes[0].set_title("Pure new-objective regret")
    axes[0].set_ylabel("Regret (lower is better)")
    axes[1].set_title("New-objective full-tree Q MSE")
    axes[1].set_ylabel("MSE (lower is better)")
    axes[2].set_title("Q MSE relative to switch")
    axes[2].set_ylabel("MSE / initial MSE")
    for axis in axes:
        axis.set_xlabel("Updates after target switch")
        axis.grid(True, color="#e7e7e7", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    legend = figure.legend(handles, legend_labels, title="History updates", frameon=False,
                           loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=len(ages))
    figure.suptitle(f"Target-switch plasticity probe: {options.old_objective} -> {options.new_objective}",
                    fontsize=14)
    for suffix, kwargs in (("png", {"dpi": 180}), ("svg", {}), ("pdf", {})):
        figure.savefig(output / f"age-learning-curves.{suffix}", bbox_inches="tight",
                       bbox_extra_artists=[legend], pad_inches=0.08, **kwargs)
    plt.close(figure)


def run_experiment(config_path):
    root = Path(__file__).resolve().parents[2]
    with Path(config_path).open("rb") as handle:
        document = tomllib.load(handle)
    values = document.get("experiment")
    if not isinstance(values, dict):
        raise ValueError("Configuration must contain [experiment]")
    allowed = {field for field in AgeProbeOptions.__dataclass_fields__}
    unknown = set(values) - allowed
    missing = {"asset", "output"} - set(values)
    if unknown or missing:
        raise ValueError(f"Invalid experiment fields; unknown={sorted(unknown)}, missing={sorted(missing)}")
    values = dict(values)
    values["old_updates"] = tuple(values["old_updates"])
    options = AgeProbeOptions(**values)
    full = load_ftn_definition(root / options.asset if not Path(options.asset).is_absolute() else options.asset)
    definition = _definition(full, options)
    output = root / options.output if not Path(options.output).is_absolute() else Path(options.output)
    output.mkdir(parents=True, exist_ok=False)
    if options.history_episodes * definition.depth < max(options.batch_size, options.warmup):
        raise ValueError("history_episodes must provide enough fixed transitions for warmup")
    started = time.monotonic()
    code = {
        "commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True)),
    }
    manifest = {
        "purpose": "controlled_fixed_structure_target_switch_plasticity_probe",
        "status": "running", "code": code, "options": asdict(options),
        "definition": asdict(definition),
        "protocol": {
            "history_visible": [options.old_objective],
            "switch_visible": [options.old_objective, options.new_objective],
            "fixed_structure": True, "fixed_switch_transitions": True,
            "fixed_replay_and_preference_stream": True,
            "privileged_full_rewards": "evaluation_only",
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    try:
        with isolated_rng(torch.device("cpu"), options.seed):
            snapshots, history_transitions = _prepare_history(options, definition)
            switch_transitions = _fixed_transitions(definition, options.switch_episodes, options.seed + 5200,
                                                    (options.old_objective, options.new_objective))
            all_rows = []
            summaries = []
            for age in options.old_updates:
                rows, final_agent = _run_age(options, snapshots[age], definition, switch_transitions, age)
                all_rows.extend(rows)
                final = rows[-1]
                summaries.append({
                    "age_update": age,
                    "initial_pure_new_regret": rows[0]["pure_new_regret"],
                    "final_pure_new_regret": final["pure_new_regret"],
                    "best_pure_new_regret": min(row["pure_new_regret"] for row in rows),
                    "initial_new_q_mse": rows[0]["new_q_mse"],
                    "final_new_q_mse": final["new_q_mse"],
                    "initial_new_terminal_q_mse": rows[0]["new_terminal_q_mse"],
                    "final_new_terminal_q_mse": final["new_terminal_q_mse"],
                })
            _write_csv(output / "learning-curves.csv", all_rows)
            _write_csv(output / "summary.csv", summaries)
            (output / "history-transitions.jsonl").write_text(
                "".join(json.dumps(asdict(row), ensure_ascii=False) + "\n" for row in history_transitions))
            (output / "switch-transitions.jsonl").write_text(
                "".join(json.dumps(asdict(row), ensure_ascii=False) + "\n" for row in switch_transitions))
            _plot(output, all_rows, options)
            manifest.update(status="completed", wall_seconds=time.monotonic() - started,
                            history_transition_count=len(history_transitions),
                            switch_transition_count=len(switch_transitions),
                            summary=summaries)
    except BaseException as error:
        manifest.update(status="failed", error=repr(error), wall_seconds=time.monotonic() - started)
        raise
    finally:
        manifest["artifacts"] = {
            str(path.relative_to(output)): {"bytes": path.stat().st_size,
                                            "sha256": sha256(path.read_bytes()).hexdigest()}
            for path in output.rglob("*") if path.is_file() and path.name != "manifest.json"
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    run_experiment(args.config)


if __name__ == "__main__":
    main()
