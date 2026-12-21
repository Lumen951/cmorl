"""Short online CORE3-style diagnostic; not formal FTN or paper reproduction."""

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
import random
import time

import torch
from torch.nn import functional as F

from .envs import DEFAULT_SCHEDULE, MaskedTree, TreeDefinition
from .diagnostics import DiagnosticsConfig, FTNDiagnostics, gradient_diagnostics
from .devices import (DEVICE_CHOICES, accelerator_rng_state, device_metadata, isolated_rng,
                      resolve_device, set_accelerator_rng_state, synchronize)
from .evaluation import evaluate, preference_grid
from .networks import FTNVectorQ, RewardModel, VectorQ, bellman_target, completed_reward
from .reward_memory import TableRewardMemory
from .plasticity import NeuronRecycler, RecyclingConfig
from .replay import StageReplay, Transition


@dataclass(frozen=True)
class ProbeConfig:
    seed: int = 0
    steps_per_stage: int = 600
    width: int = 32
    batch_size: int = 24
    replay_capacity: int = 600
    warmup: int = 24
    learning_rate: float = 0.003
    gamma: float = 1.0
    epsilon: float = 0.2
    target_interval: int = 25
    eval_interval: int = 150
    updates_per_step: int = 1
    weight_decay: float = 0.0
    next_state_coefficient: float = 1.0
    train_reward_encoder_after_first: bool = False
    environment: str = "diagnostic_tree"
    device: str = "cpu"
    target_tau: float = 1.0
    evaluation_gamma: float = 1.0
    recycling: RecyclingConfig = field(default_factory=RecyclingConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        if self.device not in DEVICE_CHOICES:
            raise ValueError(f"Device must be one of {DEVICE_CHOICES}")
        if self.environment not in ("diagnostic_tree", "ftn7"):
            raise ValueError("Environment must be diagnostic_tree or ftn7")
        if not isinstance(self.diagnostics, DiagnosticsConfig):
            raise ValueError("Diagnostics must be a DiagnosticsConfig")
        if self.diagnostics.enabled and self.environment != "ftn7":
            raise ValueError("Extended diagnostics currently require ftn7")
        if type(self.train_reward_encoder_after_first) is not bool:
            raise ValueError("Reward encoder flag must be boolean")
        for name in ("steps_per_stage", "width", "batch_size", "replay_capacity", "warmup",
                     "target_interval", "eval_interval", "updates_per_step"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.replay_capacity < max(self.batch_size, self.warmup):
            raise ValueError("Replay capacity must cover batch size and warmup")
        for name in ("gamma", "epsilon", "target_tau", "evaluation_gamma"):
            value = getattr(self, name)
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")
        if not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive and finite")
        for name in ("weight_decay", "next_state_coefficient"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


def sample_preferences(count, dimension, rng):
    rows = []
    for _ in range(count):
        values = [rng.expovariate(1) for _ in range(dimension)]
        total = sum(values)
        rows.append([value / total for value in values])
    return torch.tensor(rows, dtype=torch.float32)


class TreeAgent:
    """Receives state dimensions and masked transitions, never the reward table."""

    def __init__(self, state_size, config):
        self.config, self.state_size = config, state_size
        self.device = resolve_device(config.device)
        self.q = (FTNVectorQ(config.width) if config.environment == "ftn7"
                  else VectorQ(state_size, config.width)).to(self.device)
        self.reward = (None if config.environment == "ftn7"
                       else RewardModel(state_size, config.width).to(self.device))
        self.reward_table = TableRewardMemory() if self.reward is None else None
        self.target = deepcopy(self.q).requires_grad_(False)
        self.q_optimizer = torch.optim.Adam(self.q.parameters(), lr=config.learning_rate,
                                            weight_decay=config.weight_decay)
        self.reward_optimizer = (torch.optim.Adam(self.reward.parameters(), lr=config.learning_rate)
                                 if self.reward is not None else None)
        self.recycler = NeuronRecycler(self.q, config.recycling, config.seed + 1000)
        self.replay = StageReplay(config.replay_capacity)
        self.action_rng = random.Random(config.seed + 2000)
        self.preference_rng = random.Random(config.seed + 3000)
        self.batch_rng = random.Random(config.seed + 4000)
        # Controlled probes may restrict the vector-Q loss to already exposed
        # objectives while keeping the full fixed-size network interface.
        self.loss_objective_indices = None
        self.update_count = 0
        self.stage_count = 0

    def start_stage(self, stage):
        self.stage_count += 1
        self.stage = stage
        self.replay.start_stage(stage)
        for model, optimizer in ((self.q, self.q_optimizer), (self.reward, self.reward_optimizer)):
            if model is None:
                continue
            parameters = model.add_objectives(stage.known_ids)
            if parameters:
                optimizer.add_param_group({"params": parameters})
        if self.reward is not None:
            self.reward.set_active(stage.active_ids, freeze_shared=(
                self.stage_count > 1 and not self.config.train_reward_encoder_after_first
            ))
        self.target.add_objectives(stage.known_ids)
        self.target.load_state_dict(self.q.state_dict())
        self.target.requires_grad_(False)

    def model_devices(self):
        return {name: sorted({str(parameter.device) for parameter in model.parameters()})
                for name, model in (("q", self.q), ("target", self.target), ("reward", self.reward))
                if model is not None}

    def states(self, nodes):
        if self.config.environment == "ftn7":
            from .ftn import node_coordinate
            return torch.tensor([node_coordinate(node) for node in nodes], dtype=torch.float32, device=self.device)
        return F.one_hot(torch.tensor(nodes, device=self.device), self.state_size).float()

    def observe(self, transition):
        self.replay.append(transition)
        if self.reward_table is not None:
            self.reward_table.observe(transition)

    def actions(self, actions):
        return F.one_hot(torch.tensor(actions, device=self.device), 2).float()

    def action_values(self, network, states, preferences):
        batch = len(states)
        return network(
            states.repeat_interleave(2, dim=0),
            self.actions([0, 1] * batch),
            preferences.repeat_interleave(2, dim=0),
        ).reshape(batch, 2, -1)

    @torch.no_grad()
    def act(self, node, preference, explore=False):
        if explore and self.action_rng.random() < self.config.epsilon:
            return self.action_rng.randrange(2)
        weights = torch.tensor([preference], dtype=torch.float32, device=self.device)
        values = self.action_values(self.q, self.states([node]), weights)
        return int((values * weights.unsqueeze(1)).sum(-1).argmax(-1).item())

    def update_preferences(self):
        """Draw the default update weights; controlled probes may override this."""
        return sample_preferences(self.config.batch_size, len(self.stage.known_ids),
                                  self.preference_rng).to(self.device)

    def update(self):
        config = self.config
        transitions = self.replay.sample(config.batch_size, self.batch_rng)
        dimension = len(self.stage.known_ids)
        states = self.states([item.state for item in transitions])
        actions = self.actions([item.action for item in transitions])
        next_states = self.states([item.next_state for item in transitions])
        values = torch.tensor([[value if value is not None else 0.0
                                for value in item.reward.values[:dimension]] for item in transitions],
                              dtype=torch.float32, device=self.device)
        mask = torch.tensor([item.reward.observed_mask[:dimension] for item in transitions], device=self.device)
        terminated = torch.tensor([item.terminated for item in transitions], device=self.device)
        if self.reward is not None:
            self.reward_optimizer.zero_grad(set_to_none=True)
            prediction, next_prediction = self.reward(states, actions)
            reward_loss = F.mse_loss(prediction[mask], values[mask])
            dynamics_loss = F.mse_loss(next_prediction, next_states)
            (reward_loss + config.next_state_coefficient * dynamics_loss).backward()
            self.reward_optimizer.step()
            with torch.no_grad():
                prediction, _ = self.reward(states, actions)
        else:
            prediction = self.reward_table.predict(transitions, self.stage.known_ids, device=self.device)
            reward_loss = F.mse_loss(prediction[mask], values[mask])
            dynamics_loss = torch.tensor(0.0, device=self.device)
        preferences = self.update_preferences()
        with torch.no_grad():
            rewards = completed_reward(prediction, values, mask)
            candidates = self.action_values(self.target, next_states, preferences)
            best = (candidates * preferences.unsqueeze(1)).sum(-1).argmax(-1)
            next_q = candidates[torch.arange(config.batch_size, device=self.device), best]
            targets = bellman_target(rewards, next_q, terminated, config.gamma)
        self.q_optimizer.zero_grad(set_to_none=True)
        q_prediction = self.q(states, actions, preferences)
        if self.loss_objective_indices is None:
            q_loss = F.mse_loss(q_prediction, targets)
        else:
            indices = torch.tensor(self.loss_objective_indices, device=self.device)
            q_loss = F.mse_loss(q_prediction.index_select(-1, indices),
                                targets.index_select(-1, indices))
        q_loss.backward()
        diagnostic_values = {}
        inspect_update = config.diagnostics.enabled and (self.update_count + 1) % config.diagnostics.gradient_interval == 0
        if inspect_update:
            diagnostic_values = gradient_diagnostics(self.q)
            residual = (q_prediction.detach() - targets).abs()
            diagnostic_values.update({"diagnostics/td_abs_mean": float(residual.mean()),
                                      "diagnostics/td_abs_max": float(residual.max()),
                                      "diagnostics/completed_reward_fraction": float((~mask).float().mean())})
            unrecorded, missing = 0, 0
            if self.reward_table is not None:
                for item in transitions:
                    if item.terminated:
                        entry = self.reward_table.values.get((item.state, item.action), {})
                        for index, name in enumerate(self.stage.known_ids):
                            if not item.reward.observed_mask[index]:
                                missing += 1
                                unrecorded += name not in entry
                diagnostic_values["diagnostics/unrecorded_terminal_completion_count"] = unrecorded
                diagnostic_values["diagnostics/missing_terminal_label_count"] = missing
            parameters_before = [parameter.detach().clone() for parameter in self.q.parameters()]
        self.q_optimizer.step()
        if inspect_update:
            diagnostic_values["diagnostics/optimizer_parameter_delta_l2"] = sum(
                float((parameter.detach() - previous).square().sum())
                for parameter, previous in zip(self.q.parameters(), parameters_before)) ** 0.5
        self.update_count += 1
        with torch.no_grad():
            before = q_prediction.detach().clone()
        event = self.recycler.step(self.q, self.target, self.q_optimizer, self.update_count)
        if event is not None:
            with torch.no_grad():
                after = self.q(states, actions, preferences)
            event["mean_abs_q_change"] = float((after - before).abs().mean())
            event["max_abs_q_change"] = float((after - before).abs().max())
        if self.update_count % config.target_interval == 0:
            with torch.no_grad():
                for target_parameter, online_parameter in zip(self.target.parameters(), self.q.parameters()):
                    target_parameter.lerp_(online_parameter, config.target_tau)
        return {"q_loss": float(q_loss.detach()), "observed_reward_mse": float(reward_loss.detach()),
                "dynamics_mse": float(dynamics_loss.detach()), **diagnostic_values}, event

    def training_state(self):
        return {
            "schema_version": 1, "purpose": "training_checkpoint_no_privileged_evaluation",
            "config": asdict(self.config), "state_size": self.state_size,
            "stage": asdict(self.stage), "stage_count": self.stage_count,
            "objective_ids": list(self.q.objective_ids), "q": self.q.state_dict(),
            "target": self.target.state_dict(), "q_optimizer": self.q_optimizer.state_dict(),
            "reward": self.reward.state_dict() if self.reward is not None else None,
            "reward_optimizer": self.reward_optimizer.state_dict() if self.reward_optimizer is not None else None,
            "reward_table": self.reward_table.state_dict() if self.reward_table is not None else None,
            "recycler": self.recycler.state_dict(), "replay": self.replay.state_dict(),
            "update_count": self.update_count, "torch_rng": torch.random.get_rng_state(),
            "compute_device": str(self.device), "accelerator_rng": accelerator_rng_state(self.device),
            "action_rng": self.action_rng.getstate(), "preference_rng": self.preference_rng.getstate(),
            "batch_rng": self.batch_rng.getstate(),
        }


def restore_agent(state, *, device=None):
    """Rebuild a trusted local state_dict checkpoint; no arbitrary module unpickling."""
    from .contracts import ObjectiveStage
    config = dict(state["config"])
    if device is not None:
        config["device"] = device
    config["recycling"] = RecyclingConfig(**config["recycling"])
    config["diagnostics"] = DiagnosticsConfig(**config.get("diagnostics", {}))
    config = ProbeConfig(**config)
    agent = TreeAgent(state["state_size"], config)
    objectives = state["objective_ids"]
    # Recreate optimizer groups in the same order as first introductions.
    for count in range(2, len(objectives) + 1):
        agent.start_stage(ObjectiveStage(f"restore-{count}", tuple(objectives[:count]), tuple(objectives[:count])))
    agent.stage = ObjectiveStage(**state["stage"])
    agent.stage_count = state["stage_count"]
    agent.q.load_state_dict(state["q"])
    agent.target.load_state_dict(state["target"])
    agent.q_optimizer.load_state_dict(state["q_optimizer"])
    if agent.reward is not None:
        agent.reward.load_state_dict(state["reward"])
        agent.reward_optimizer.load_state_dict(state["reward_optimizer"])
        agent.reward.set_active(agent.stage.active_ids, freeze_shared=(
            agent.stage_count > 1 and not config.train_reward_encoder_after_first))
    else:
        agent.reward_table.load_state_dict(state["reward_table"])
    agent.recycler.load_state_dict(state["recycler"])
    agent.replay.start_stage(agent.stage)
    agent.replay.load_state_dict(state["replay"])
    agent.update_count = state["update_count"]
    agent.action_rng.setstate(state["action_rng"])
    agent.preference_rng.setstate(state["preference_rng"])
    agent.batch_rng.setstate(state["batch_rng"])
    torch.random.set_rng_state(state["torch_rng"].cpu())
    if state.get("compute_device") == str(agent.device):
        set_accelerator_rng_state(agent.device, state.get("accelerator_rng"))
    return agent


def evaluate_agent(agent, definition, encountered):
    """Evaluation owns full rewards; agent only chooses actions using observations."""
    dimension = len(definition.objective_ids)
    known_count = len(agent.stage.known_ids)

    groups = {}
    subsets = [("all_seen", tuple(range(known_count)))]
    subsets += [(stage.name, tuple(definition.objective_ids.index(name) for name in stage.active_ids))
                for stage in encountered]
    grids = {name: preference_grid(dimension, indices) for name, indices in subsets}
    if agent.config.environment == "ftn7":
        # Batch policy evaluation; the agent still receives no privileged rewards.
        all_weights = sorted({weights for grid in grids.values() for weights in grid})
        nodes = [0] * len(all_weights)
        weights_tensor = torch.tensor([weights[:known_count] for weights in all_weights],
                                      dtype=torch.float32, device=agent.device)
        choices = {}
        with torch.no_grad():
            for _ in range(definition.depth):
                values = agent.action_values(agent.q, agent.states(nodes), weights_tensor)
                actions = (values * weights_tensor.unsqueeze(1)).sum(-1).argmax(-1).tolist()
                for index, action in enumerate(actions):
                    choices[(nodes[index], all_weights[index])] = action
                    nodes[index] = 2 * nodes[index] + 1 + action
        policy = lambda node, weights: choices[(node, weights)]
    else:
        policy = lambda node, weights: agent.act(node, weights[:known_count])
    for name, grid in grids.items():
        rows = [evaluate(definition, policy, weights, agent.config.evaluation_gamma) for weights in grid]
        groups[name] = {
            "mean_utility": sum(row["utility"] for row in rows) / len(rows),
            "mean_regret": sum(row["utility_regret"] for row in rows) / len(rows),
            "preferences": rows,
        }
    cross_rows = [row for row in groups["all_seen"]["preferences"] if not any(
        {definition.objective_ids[i] for i, weight in enumerate(row["preference"]) if weight > 0}
        <= set(stage.active_ids) for stage in encountered
    )]
    groups["cross_stage"] = {
        "mean_utility": (sum(row["utility"] for row in cross_rows) / len(cross_rows)
                         if cross_rows else None),
        "mean_regret": (sum(row["utility_regret"] for row in cross_rows) / len(cross_rows)
                        if cross_rows else None),
        "preferences": cross_rows,
    }
    return groups


def prepare_environment(config, ftn_data=None):
    if config.environment == "ftn7":
        from .ftn import FTN_SCHEDULE, FTN_SOURCE_METADATA, load_ftn_definition
        if ftn_data is None:
            raise ValueError("FTN requires --ftn-data; fetch the fixed asset with cmorl-ftn-data first")
        return load_ftn_definition(ftn_data), FTN_SCHEDULE, dict(FTN_SOURCE_METADATA)
    return TreeDefinition(), DEFAULT_SCHEDULE, {"source": "project_diagnostic_tree"}


def resolved_configuration(config, definition, schedule, source):
    return {**asdict(config), "compute": device_metadata(config.device),
            "schedule": [asdict(stage) for stage in schedule],
            "asset": source, "evaluation": {"preference_resolution": 4,
                                              "gamma": config.evaluation_gamma,
                                              "privileged_rewards": True},
            "environment_definition_sha256": sha256(json.dumps(asdict(definition), sort_keys=True).encode()).hexdigest()}


def run(config: ProbeConfig = None, *, ftn_data=None, tracker=None, retain_events=True):
    config = config or ProbeConfig()
    definition, schedule, source = prepare_environment(config, ftn_data)
    if config.steps_per_stage % definition.depth:
        raise ValueError("Stage steps must be multiples of episode depth")
    device = resolve_device(config.device)
    synchronize(device)
    started = time.monotonic()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with isolated_rng(device, config.seed):
            result = _run(config, definition, schedule, source, tracker, retain_events=retain_events)
            synchronize(device)
    finally:
        torch.set_num_threads(previous_threads)
    result["wall_seconds"] = time.monotonic() - started
    return result


def _run(config, definition, schedule, source, tracker, *, retain_events=True):
    agent = TreeAgent(2 ** (definition.depth + 1) - 1, config)
    records, events = [], []
    total_steps = 0
    diagnostics = FTNDiagnostics(config.diagnostics, definition, config.gamma) if config.diagnostics.enabled else None
    diagnostic_summary = {"enabled": True, "evaluation_engine": "avalanche" if config.diagnostics.avalanche else "project",
                          "fitting_results": []} if diagnostics is not None else None

    fresh_cache = {}
    if diagnostics is not None:
        diagnostic_summary.update(fitting_seconds=0.0, evaluation_seconds=0.0, online_seconds=0.0,
                                  fitting_updates_executed=0)

    def record_diagnostics(stage_index):
        if diagnostics is None:
            return
        started = time.monotonic()
        record = diagnostics.evaluate(agent, stage_index)
        diagnostic_summary["evaluation_seconds"] += time.monotonic() - started
        diagnostic_summary["last_scalars"] = record["scalars"]
        if tracker is not None:
            tracker.diagnostic(record)

    def record_fitting(stage_name):
        options = config.diagnostics
        if diagnostics is None or not options.avalanche or not options.fitting_updates:
            return
        from .avalanche_diagnostics import run_fitting_probe
        started = time.monotonic()
        fitting = run_fitting_probe(agent, seed=options.seed, samples=options.fitting_samples,
                                    updates=options.fitting_updates, boundary_plasticity=options.boundary_plasticity,
                                    fresh_cache=fresh_cache)
        elapsed = time.monotonic() - started
        diagnostic_summary["fitting_seconds"] += elapsed
        diagnostic_summary["fitting_updates_executed"] += fitting["total_updates"]
        scalars = {f"representation/{key}": value for key, value in fitting.get("representation", {}).items()}
        for name, branch in fitting["branches"].items():
            for metric in ("initial_loss", "time_average_loss", "final_loss"):
                scalars[f"fitting/{name}/{metric}"] = branch[metric]
            curve = [branch["initial_loss"], *branch["per_update_loss"]]
            tail = curve[options.fitting_updates // 2:]
            scalars[f"fitting/{name}/second_half_loss"] = sum(
                (a + b) / 2 for a, b in zip(tail, tail[1:])) / (len(tail) - 1)
        diagnostic_summary["fitting_results"].append({"stage": stage_name, "environment_step": total_steps,
                                                      "result": fitting, "scalars": scalars})
        if tracker is not None:
            tracker.diagnostic({"type": "avalanche_fitting", "boundary_name": stage_name,
                                "result": fitting, "scalars": scalars, "seconds": elapsed})

    for stage_index, stage in enumerate(schedule):
        agent.start_stage(stage)
        env = MaskedTree(definition, stage)
        encountered = schedule[:stage_index + 1]
        curve = [{"stage_step": 0, "environment_step": total_steps,
                  "evaluation": evaluate_agent(agent, definition, encountered)}]
        if tracker is not None:
            tracker.manifest["model_parameter_devices"] = agent.model_devices()
            tracker.set_context(stage_index=stage_index, stage=stage.name, stage_step=0,
                                environment_step=total_steps, update=agent.update_count)
            tracker.event({"type": "stage_start", "known_ids": stage.known_ids, "active_ids": stage.active_ids})
            tracker.evaluation(curve[-1])
        if stage_index == 0 and config.diagnostics.boundary_plasticity:
            record_fitting("initial")
        record_diagnostics(stage_index)
        next_evaluation = config.eval_interval
        losses = None
        updates_before = agent.update_count
        online_started = time.monotonic()
        for episode_start in range(0, config.steps_per_stage, definition.depth):
            state = env.reset()
            preference = sample_preferences(1, len(stage.known_ids), agent.preference_rng)[0].tolist()
            episode_rewards = {objective: 0.0 for objective in stage.active_ids}
            for offset in range(definition.depth):
                action = agent.act(state, preference, explore=True)
                step = env.step(action)
                agent.observe(Transition(state, action, step.reward, step.observation,
                                         step.terminated, step.truncated))
                for objective, value in zip(step.reward.objective_ids, step.reward.values):
                    if value is not None:
                        episode_rewards[objective] += value
                state = step.observation
                total_steps += 1
                if tracker is not None:
                    tracker.set_context(stage_step=episode_start + offset + 1, environment_step=total_steps)
                if len(agent.replay) >= max(config.batch_size, config.warmup):
                    for _ in range(config.updates_per_step):
                        losses, event = agent.update()
                        if tracker is not None:
                            tracker.set_context(update=agent.update_count)
                            tracker.scalars("train", losses)
                            if agent.update_count % tracker.log_interval == 0:
                                tracker.network_diagnostics(agent)
                        if event is not None:
                            if retain_events:
                                events.append({**event, "stage": stage.name, "environment_step": total_steps})
                            if tracker is not None:
                                tracker.event({"type": "neuron_recycling", **event})
            if tracker is not None:
                tracker.scalars("train", {f"episode_observed_return/{name}": value
                                          for name, value in episode_rewards.items()}, force_tensorboard=True)
            stage_step = episode_start + offset + 1
            if stage_step >= next_evaluation or stage_step == config.steps_per_stage:
                if diagnostics is not None:
                    diagnostic_summary["online_seconds"] += time.monotonic() - online_started
                curve.append({"stage_step": stage_step, "environment_step": total_steps,
                              "evaluation": evaluate_agent(agent, definition, encountered)})
                next_evaluation += config.eval_interval
                if tracker is not None:
                    tracker.evaluation(curve[-1])
                record_diagnostics(stage_index)
                online_started = time.monotonic()
        if tracker is not None and tracker.config["recording"]["checkpoints"]:
            tracker.checkpoint(agent.training_state(), stage_index)
        record_fitting(stage.name)
        records.append({
            "stage": stage.name, "known_ids": list(stage.known_ids), "active_ids": list(stage.active_ids),
            "replay_size": len(agent.replay), "updates": agent.update_count - updates_before,
            "parameter_count": sum(parameter.numel() for parameter in agent.q.parameters()),
            "last_training_losses": losses, "curve": curve,
        })
    encoded_config = {**asdict(config), "schedule": [asdict(stage) for stage in schedule],
                      "asset": source, "environment_definition": {
                          "objective_ids": definition.objective_ids,
                          "leaf_rewards": definition.leaf_rewards}}
    digest = sha256(json.dumps(encoded_config, sort_keys=True).encode()).hexdigest()
    return {
        "purpose": "ftn7_core3_port_pilot" if config.environment == "ftn7" else "diagnostic_tree_core3_style",
        "schema_version": 2,
        "config": encoded_config, "config_sha256": digest, **device_metadata(config.device),
        "model_parameter_devices": agent.model_devices(),
        "versions": {package: version(package) for package in ("torch", "numpy", "avalanche-lib")},
        "code_version": tracker.manifest["code"] if tracker is not None else "unsnapshotted_direct_api_run",
        "training_engine": "project_online_rl",
        "avalanche_role": ("fixed_preference_policy_evaluation_and_isolated_fitting"
                           if config.diagnostics.enabled and config.diagnostics.avalanche
                           else "separate_fixed_data_probe_not_online_training_engine"),
        "limitations": (["not_full_core3_reproduction", "per_transition_table_update_not_official_model_schedule",
                          "uniform_dirichlet_preferences_no_three_extra_relabels",
                          "constant_epsilon_no_gradient_clipping_stage_target_hard_sync"]
                         if config.environment == "ftn7" else ["not_formal_ftn_or_core3_reproduction",
                          "one_reward_model_no_ensemble", "one_hot_states_linear_objective_heads_project_schedule"])
                         + ["no_hv_sp_no_checkpoint_fitting_diagnostic",
                            "short_run_does_not_establish_plasticity_loss_or_method_superiority"],
        "environment_steps": total_steps, "gradient_updates": agent.update_count,
        "recycling": agent.recycler.describe(), "recycling_events": events, "results": records,
        **({"diagnostics": diagnostic_summary} if diagnostic_summary is not None else {}),
    }


def main():
    from .experiment_cli import main as tracked_main
    tracked_main()


if __name__ == "__main__":
    main()
