"""Multi-task FTN history, controlled age snapshots and unseen-objective adaptation (SPEC-022).

The training path receives only masked transitions and never reads the full
reward table.  Privileged policy/Q evaluation stays in separate functions that
run after training updates and never write back to a snapshot.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
import csv
import gzip
import json
import random
import subprocess
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .contracts import ObjectiveStage, ObservedReward
from .devices import DEVICE_CHOICES, device_metadata, isolated_rng, resolve_device
from .diagnostics import effective_rank
from .envs import MaskedTree, TreeDefinition
from .ftn import FTN_OBJECTIVE_IDS, load_ftn_definition, node_coordinate
from .networks import FixedSlotFTNVectorQ
from .replay import Transition
from .reward_memory import TableRewardMemory

SCHEMA_IDS = FTN_OBJECTIVE_IDS
OLD_OBJECTIVE_IDS = ("protein", "carbs", "fats", "vitamins")
PRIMARY_NEW_OBJECTIVE = "water"
RETEST_NEW_OBJECTIVE = "minerals"
CYCLE_ACTIVE_PAIRS = (
    ("protein", "carbs"),
    ("carbs", "fats"),
    ("fats", "vitamins"),
    ("vitamins", "protein"),
)
TRAINED_OLD_PAIRS = tuple(tuple(sorted(pair, key=SCHEMA_IDS.index)) for pair in CYCLE_ACTIVE_PAIRS)
UNTRAINED_OLD_PAIRS = (("protein", "fats"), ("carbs", "vitamins"))
PAIR_GRID_INTERIOR = tuple(range(1, 40))
PURE_PREFERENCE_PROBABILITY = 0.5


def _schema_order(names):
    names = set(names)
    return tuple(name for name in SCHEMA_IDS if name in names)


def _canonical_pair(pair):
    return tuple(sorted(pair, key=SCHEMA_IDS.index))


@dataclass(frozen=True)
class RetentionStage:
    """Separate physical schema, encountered reward knowledge and visible pair."""

    name: str
    cycle: int
    stage_index: int
    schema_ids: tuple[str, ...]
    encountered_ids: tuple[str, ...]
    active_ids: tuple[str, ...]

    def __post_init__(self):
        if not self.name:
            raise ValueError("Stage name must be nonempty")
        if type(self.cycle) is not int or self.cycle < 0:
            raise ValueError("Stage cycle must be a nonnegative integer")
        if type(self.stage_index) is not int or self.stage_index < 0:
            raise ValueError("Stage index must be a nonnegative integer")
        if not self.schema_ids or len(set(self.schema_ids)) != len(self.schema_ids):
            raise ValueError("Schema IDs must be nonempty and unique")
        for ids in (self.encountered_ids, self.active_ids):
            if not ids or len(set(ids)) != len(ids):
                raise ValueError("Encountered and active IDs must be nonempty and unique")
            if not set(ids) <= set(self.schema_ids):
                raise ValueError("Encountered and active IDs must belong to the schema")
        if not set(self.active_ids) <= set(self.encountered_ids):
            raise ValueError("Active IDs must already be encountered")
        if self.encountered_ids != _schema_order(self.encountered_ids):
            raise ValueError("Encountered IDs must follow schema order")

    def encountered_indices(self):
        return tuple(self.schema_ids.index(name) for name in self.encountered_ids)

    def active_indices(self):
        return tuple(self.schema_ids.index(name) for name in self.active_ids)


def cycle_stages(cycle: int, schema_ids=SCHEMA_IDS):
    """Four history stages of one cycle; old targets accumulate monotonically."""
    if type(cycle) is not int or cycle < 1:
        raise ValueError("Cycle must be a positive integer")
    encountered = set()
    stages = []
    for index, pair in enumerate(CYCLE_ACTIVE_PAIRS, start=1):
        if not set(pair) <= set(OLD_OBJECTIVE_IDS) or not set(OLD_OBJECTIVE_IDS) <= set(schema_ids):
            raise ValueError("Cycle pairs require the four old objectives in the schema")
        encountered.update(pair)
        stages.append(RetentionStage(
            name=f"cycle-{cycle}-stage-{index}", cycle=cycle, stage_index=index,
            schema_ids=tuple(schema_ids), encountered_ids=_schema_order(encountered),
            active_ids=tuple(pair),
        ))
    return stages


def new_objective_stage(new_objective: str, schema_ids=SCHEMA_IDS):
    """Switch stage retaining one recent old target and exposing one unseen target."""
    if new_objective not in schema_ids:
        raise ValueError("New objective must occur in the schema")
    if new_objective in OLD_OBJECTIVE_IDS:
        raise ValueError("New objective must not be one of the four old objectives")
    encountered = _schema_order((*OLD_OBJECTIVE_IDS, new_objective))
    active = ("vitamins", new_objective)
    if not set(active) <= set(encountered):
        raise ValueError("Recent old target must be vitamins")
    return RetentionStage(name=f"test-{new_objective}", cycle=0, stage_index=0,
                          schema_ids=tuple(schema_ids), encountered_ids=encountered,
                          active_ids=active)


@dataclass(frozen=True)
class AgeRetentionOptions:
    asset: str
    output: str
    seed: int = 1
    width: int = 512
    updates_per_stage: int = 1000
    adaptation_updates: int = 2000
    snapshot_cycles: tuple[int, ...] = (1, 3, 6)
    batch_size: int = 32
    replay_capacity: int = 2048
    learning_rate: float = 0.0003
    gamma: float = 0.99
    evaluation_gamma: float = 1.0
    target_interval: int = 1
    target_tau: float = 0.005
    weight_decay: float = 0.0
    observation_mode: str = "main"
    eval_interval: int = 100
    early_steps: tuple[int, ...] = (1, 2, 5, 10, 20, 50, 100)
    branches: tuple[str, ...] = ("retain", "reset_optimizer")
    new_objective: str = PRIMARY_NEW_OBJECTIVE
    evaluate_history_stages: bool = True
    history_only: bool = False
    evaluate_history_cycles_only: bool = False
    history_mechanism_diagnostics: bool = False
    device: str = "cpu"

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if self.device not in DEVICE_CHOICES:
            raise ValueError("device must be supported")
        for name in ("width", "updates_per_stage", "adaptation_updates", "batch_size",
                     "replay_capacity", "target_interval", "eval_interval"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("evaluate_history_stages", "history_only", "evaluate_history_cycles_only",
                     "history_mechanism_diagnostics"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        for name in ("learning_rate", "gamma", "evaluation_gamma", "target_tau", "weight_decay"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not torch.isfinite(torch.tensor(float(value))):
                raise ValueError(f"{name} must be finite")
        if self.learning_rate <= 0 or self.target_tau < 0 or self.target_tau > 1:
            raise ValueError("learning_rate must be positive and target_tau must lie in [0, 1]")
        if not 0 <= self.gamma <= 1 or not 0 <= self.evaluation_gamma <= 1:
            raise ValueError("Discounters must lie in [0, 1]")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be nonnegative")
        if type(self.snapshot_cycles) is not tuple or not self.snapshot_cycles:
            raise ValueError("snapshot_cycles must be a nonempty tuple")
        if any(type(value) is not int or value < 1 for value in self.snapshot_cycles):
            raise ValueError("snapshot_cycles must contain positive integers")
        if tuple(sorted(set(self.snapshot_cycles))) != self.snapshot_cycles:
            raise ValueError("snapshot_cycles must be sorted and unique")
        if type(self.early_steps) is not tuple or tuple(sorted(set(self.early_steps))) != self.early_steps:
            raise ValueError("early_steps must be a sorted unique tuple")
        if any(type(value) is not int or value < 1 for value in self.early_steps):
            raise ValueError("early_steps values must be positive integers")
        if self.observation_mode not in ("main", "full_reference"):
            raise ValueError("observation_mode must be main or full_reference")
        if self.new_objective not in (PRIMARY_NEW_OBJECTIVE, RETEST_NEW_OBJECTIVE):
            raise ValueError("new_objective must be water or minerals")
        if type(self.branches) is not tuple or not self.branches:
            raise ValueError("branches must be a nonempty tuple")
        if any(name not in ("retain", "reset_optimizer") for name in self.branches):
            raise ValueError("Unknown optimizer branch")
        if len(set(self.branches)) != len(self.branches):
            raise ValueError("Branch names must be unique")
        if self.replay_capacity < self.batch_size:
            raise ValueError("replay_capacity must cover batch_size")

    def agent_config(self):
        return RetentionAgentConfig(
            seed=self.seed, width=self.width, batch_size=self.batch_size,
            replay_capacity=self.replay_capacity, learning_rate=self.learning_rate,
            gamma=self.gamma, target_interval=self.target_interval, target_tau=self.target_tau,
            weight_decay=self.weight_decay, device=self.device,
        )


@dataclass(frozen=True)
class RetentionAgentConfig:
    seed: int = 1
    width: int = 512
    batch_size: int = 32
    replay_capacity: int = 2048
    learning_rate: float = 0.0003
    gamma: float = 0.99
    target_interval: int = 1
    target_tau: float = 0.005
    weight_decay: float = 0.0
    device: str = "cpu"

    def __post_init__(self):
        for name in ("width", "batch_size", "replay_capacity", "target_interval"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.device not in DEVICE_CHOICES:
            raise ValueError("device must be supported")


class RetentionReplay:
    """Full-schema partially observed replay; rejects unseen or wrong labels."""

    def __init__(self, capacity: int):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Replay capacity must be a positive integer")
        self.capacity = capacity
        self.items = []
        self.stage = None
        self.visible_ids = ()

    def start_stage(self, stage: RetentionStage, visible_ids):
        self.stage = stage
        self.visible_ids = tuple(visible_ids)
        if not set(self.visible_ids) <= set(stage.encountered_ids):
            raise ValueError("Replay visible labels must be encountered")
        self.items = []

    def append(self, transition: Transition):
        if self.stage is None:
            raise RuntimeError("Start a replay stage before appending transitions")
        if transition.reward.objective_ids != self.stage.schema_ids:
            raise ValueError("Replay transition must use the full physical schema")
        visible = {name for name, value in zip(transition.reward.objective_ids,
                                               transition.reward.values) if value is not None}
        if visible != set(self.visible_ids):
            raise ValueError("Replay may contain only the declared visible labels")
        if len(self.items) >= self.capacity:
            raise ValueError("Fixed behavior library exceeds replay capacity; refusing truncation")
        self.items.append(transition)

    def sample_by_indices(self, indices):
        return [self.items[index] for index in indices]

    def __len__(self):
        return len(self.items)


def _mask_transition(transition: Transition, visible_ids):
    visible = set(visible_ids)
    return Transition(
        state=transition.state, action=transition.action,
        reward=ObservedReward(
            transition.reward.objective_ids,
            tuple(value if name in visible else None
                  for name, value in zip(transition.reward.objective_ids, transition.reward.values)),
        ),
        next_state=transition.next_state, terminated=transition.terminated,
        truncated=transition.truncated,
    )


def path_library(definition: TreeDefinition, visible_ids):
    """One deterministic transition per edge on every root-to-leaf path (896 rows)."""
    visible = set(visible_ids)
    if not visible or not visible <= set(definition.objective_ids):
        raise ValueError("Visible objective IDs must belong to the definition")
    env = MaskedTree(definition, ObjectiveStage(
        "path-library", tuple(definition.objective_ids), tuple(visible_ids)))
    rows = []
    for leaf in range(2 ** definition.depth):
        state = env.reset()
        for depth in range(definition.depth):
            action = (leaf >> (definition.depth - 1 - depth)) & 1
            step = env.step(action)
            rows.append(Transition(state, action, step.reward, step.observation,
                                   step.terminated, step.truncated))
            state = step.observation
    return rows


def masked_library(full_definition: TreeDefinition, full_library, visible_ids):
    """Mask a full-reward path library; no hidden value is copied into the result."""
    if not set(visible_ids) <= set(full_definition.objective_ids):
        raise ValueError("Visible IDs must belong to the definition")
    return [_mask_transition(row, visible_ids) for row in full_library]


def library_summary(rows):
    edges = {(row.state, row.action) for row in rows}
    states = {row.state for row in rows}
    terminals = sum(1 for row in rows if row.terminated)
    leaves = {row.next_state for row in rows if row.terminated}
    return {"transitions": len(rows), "unique_state_actions": len(edges),
            "unique_states": len(states), "unique_nodes": len(states | leaves),
            "terminal_transitions": terminals, "leaves": len(leaves)}


def library_digest(rows):
    payload = []
    for row in rows:
        payload.append((row.state, row.action,
                        tuple(zip(row.reward.objective_ids, row.reward.values)),
                        row.next_state, row.terminated, row.truncated))
    return sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def completion_audit(table: TableRewardMemory, transitions, encountered_ids, true_library):
    """Compare observed+table completion with full true labels for every row."""
    if len(transitions) != len(true_library):
        raise ValueError("Completion audit requires the paired full library")
    by_edge = {(row.state, row.action): dict(zip(row.reward.objective_ids, row.reward.values))
               for row in true_library}
    rows = []
    for name in encountered_ids:
        max_diff = 0.0
        mismatches = 0
        checked = 0
        for transition, truth in zip(transitions, true_library):
            lookup = dict(zip(transition.reward.objective_ids, transition.reward.values))
            observed = lookup.get(name)
            entry = table.values.get((transition.state, transition.action), {})
            if observed is not None:
                completed = observed
            elif name in entry:
                completed = entry[name]
            else:
                raise ValueError(f"Missing completed label for {name} on edge "
                                 f"{(transition.state, transition.action)}")
            true_value = by_edge[(truth.state, truth.action)][name]
            difference = abs(float(completed) - float(true_value))
            checked += 1
            if difference != 0.0:
                mismatches += 1
                max_diff = max(max_diff, difference)
        rows.append({"objective": name, "checked": checked, "mismatches": mismatches,
                     "max_abs_diff": max_diff, "exact_equal": mismatches == 0})
    return rows


def observed_and_completed(transitions, table: TableRewardMemory, encountered_ids):
    """Return observed, completed, table prediction and mask tensors on CPU/device-agnostic."""
    count, columns = len(transitions), len(encountered_ids)
    observed = torch.zeros((count, columns), dtype=torch.float32)
    mask = torch.zeros((count, columns), dtype=torch.bool)
    predicted = torch.zeros((count, columns), dtype=torch.float32)
    for row, transition in enumerate(transitions):
        lookup = dict(zip(transition.reward.objective_ids, transition.reward.values))
        entry = table.values.get((transition.state, transition.action), {})
        for column, name in enumerate(encountered_ids):
            value = lookup.get(name)
            if value is not None:
                observed[row, column] = float(value)
                mask[row, column] = True
            if name not in entry:
                raise ValueError(f"Missing table label for {name} on "
                                 f"{(transition.state, transition.action)}")
            predicted[row, column] = float(entry[name])
    completed = torch.where(mask, observed, predicted)
    return observed, completed, predicted, mask


class RetentionAgent:
    """Fixed six-slot FTN agent with explicit encountered/active target masks."""

    def __init__(self, config: RetentionAgentConfig):
        self.config = config
        self.device = resolve_device(config.device)
        self.q = FixedSlotFTNVectorQ(config.width, SCHEMA_IDS).to(self.device)
        self.target = deepcopy(self.q).requires_grad_(False)
        self.q_optimizer = torch.optim.Adam(
            self.q.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        self.reward_table = TableRewardMemory()
        self.replay = RetentionReplay(config.replay_capacity)
        self.batch_rng = random.Random(config.seed + 4000)
        self.preference_rng = random.Random(config.seed + 3000)
        self.stage = None
        self.visible_ids = ()
        self.history_updates = 0
        self.label_counts = {
            name: {"visible_transitions": 0, "visible_training_rows": 0,
                   "completed_training_rows": 0}
            for name in SCHEMA_IDS
        }

    def set_stage(self, stage: RetentionStage, visible_ids=None):
        self.stage = stage
        self.visible_ids = tuple(stage.active_ids if visible_ids is None else visible_ids)
        if not set(self.visible_ids) <= set(stage.encountered_ids):
            raise ValueError("Visible IDs must be encountered")
        self.replay.start_stage(stage, self.visible_ids)

    def sync_target(self):
        self.target.load_state_dict(self.q.state_dict())
        self.target.requires_grad_(False)

    def observe_library(self, transitions):
        for transition in transitions:
            self.replay.append(transition)
            self.reward_table.observe(transition)
            for name, value in zip(transition.reward.objective_ids,
                                   transition.reward.values):
                if value is not None:
                    self.label_counts[name]["visible_transitions"] += 1
        self.assert_complete_encountered_labels()

    def assert_complete_encountered_labels(self):
        edges = {(row.state, row.action) for row in self.replay.items}
        for name in self.stage.encountered_ids:
            missing = [edge for edge in edges
                       if name not in self.reward_table.values.get(edge, {})]
            if missing:
                raise ValueError(f"Encountered objective {name} has {len(missing)} "
                                 "state-action edges without a legal label")

    def states(self, nodes):
        return torch.tensor([node_coordinate(node) for node in nodes],
                            dtype=torch.float32, device=self.device)

    def actions(self, actions):
        return F.one_hot(torch.tensor(actions, device=self.device), 2).float()

    def action_values(self, network, states, preferences):
        batch = len(states)
        return network(
            states.repeat_interleave(2, dim=0),
            self.actions([0, 1] * batch),
            preferences.repeat_interleave(2, dim=0),
        ).reshape(batch, 2, -1)

    def sample_update_preferences(self):
        indices = self.stage.encountered_indices()
        rows = [_draw_preference_row(self.preference_rng, indices)
                for _ in range(self.config.batch_size)]
        return torch.tensor(rows, dtype=torch.float32, device=self.device)

    def reset_q_optimizer(self):
        self.q_optimizer = torch.optim.Adam(
            self.q.parameters(), lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay)

    def update(self, *, batch_indices=None, full_preferences=None, local_update=None):
        if self.stage is None:
            raise RuntimeError("Set a stage before updating")
        if batch_indices is None:
            batch_indices = self.batch_rng.sample(range(len(self.replay)), self.config.batch_size)
        transitions = self.replay.sample_by_indices(batch_indices)
        if len(transitions) != self.config.batch_size:
            raise ValueError("Batch must match configured batch size")
        states = self.states([item.state for item in transitions])
        actions = self.actions([item.action for item in transitions])
        next_states = self.states([item.next_state for item in transitions])
        terminated = torch.tensor([item.terminated for item in transitions],
                                  dtype=torch.bool, device=self.device)
        indices = self.stage.encountered_indices()
        index_tensor = torch.tensor(indices, dtype=torch.long, device=self.device)
        observed, completed, _, mask = observed_and_completed(
            transitions, self.reward_table, self.stage.encountered_ids)
        observed = observed.to(self.device)
        completed = completed.to(self.device)
        mask = mask.to(self.device)
        # Counterfactual training-label accounting: only observed labels update
        # visible counts; unobserved encountered labels are table completions.
        with torch.no_grad():
            visible_rows = mask.sum(dim=0).tolist()
            completed_rows = (~mask).sum(dim=0).tolist()
            for column, name in enumerate(self.stage.encountered_ids):
                self.label_counts[name]["visible_training_rows"] += int(visible_rows[column])
                self.label_counts[name]["completed_training_rows"] += int(completed_rows[column])
        if full_preferences is None:
            preferences = self.sample_update_preferences()
        else:
            preferences = torch.as_tensor(full_preferences, dtype=torch.float32, device=self.device)
            if preferences.shape != (self.config.batch_size, len(SCHEMA_IDS)):
                raise ValueError("Shared preference stream has wrong shape")
            unseen = [i for i, name in enumerate(SCHEMA_IDS)
                      if name not in self.stage.encountered_ids]
            if unseen and bool((preferences[:, unseen].abs() > 0).any()):
                raise ValueError("Unseen objectives must carry zero preference weight")
        rewards_full = torch.zeros((self.config.batch_size, len(SCHEMA_IDS)),
                                   dtype=torch.float32, device=self.device)
        rewards_full[:, index_tensor] = completed
        with torch.no_grad():
            candidates = self.action_values(self.target, next_states, preferences)
            best = (candidates * preferences.unsqueeze(1)).sum(-1).argmax(-1)
            next_q = candidates[torch.arange(self.config.batch_size, device=self.device), best]
            targets_full = rewards_full + self.config.gamma * (~terminated).unsqueeze(-1) * next_q
            targets = targets_full.index_select(-1, index_tensor)
        self.q_optimizer.zero_grad(set_to_none=True)
        prediction = self.q(states, actions, preferences)
        loss = F.mse_loss(prediction.index_select(-1, index_tensor), targets)
        loss.backward()
        self.q_optimizer.step()
        if local_update is None:
            self.history_updates += 1
            target_phase = self.history_updates
        else:
            target_phase = local_update
        if target_phase % self.config.target_interval == 0:
            with torch.no_grad():
                for target_parameter, online_parameter in zip(self.target.parameters(),
                                                               self.q.parameters()):
                    target_parameter.lerp_(online_parameter, self.config.target_tau)
        return {"q_loss": float(loss.detach())}


def _optimizer_param_ids(agent):
    return {id(parameter) for group in agent.q_optimizer.param_groups
            for parameter in group["params"]}


def _model_param_ids(model):
    return {id(parameter) for parameter in model.parameters()}


def assert_optimizer_bound(agent):
    if _optimizer_param_ids(agent) != _model_param_ids(agent.q):
        raise RuntimeError("Q optimizer is not bound to the current Q parameters")


def clone_agent(agent: RetentionAgent):
    """Deep-copy a branch and verify optimizer identity against the copied Q."""
    cloned = deepcopy(agent)
    assert_optimizer_bound(cloned)
    return cloned


def tensor_digest(tensor):
    return sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def network_digest(model):
    payload = b"".join(tensor_digest(parameter).encode() for parameter in model.parameters())
    return sha256(payload).hexdigest()


def agent_parameter_digests(agent):
    return {"q": network_digest(agent.q), "target": network_digest(agent.target),
            "optimizer_state": _optimizer_state_digest(agent.q_optimizer)}


def _optimizer_state_digest(optimizer):
    items = []
    index = 0
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            state = optimizer.state.get(parameter, {})
            for key, value in sorted(state.items()):
                if isinstance(value, torch.Tensor):
                    items.append((index, key, tuple(value.shape), tensor_digest(value)))
                else:
                    items.append((index, key, repr(value)))
            index += 1
    return sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def branch_initial_state(agent):
    return {
        "q": network_digest(agent.q),
        "target": network_digest(agent.target),
        "optimizer": _optimizer_state_digest(agent.q_optimizer),
        "reward_table": sha256(json.dumps(agent.reward_table.state_dict(),
                                          sort_keys=True).encode()).hexdigest(),
        "replay": library_digest(agent.replay.items),
        "batch_rng": repr(agent.batch_rng.getstate()),
        "preference_rng": repr(agent.preference_rng.getstate()),
    }


def _batch_stream(seed, updates, replay_size, batch_size):
    rng = random.Random(seed + 7001)
    return [rng.sample(range(replay_size), batch_size) for _ in range(updates)]


def _draw_preference_row(rng, encountered_indices):
    full = [0.0] * len(SCHEMA_IDS)
    if rng.random() < PURE_PREFERENCE_PROBABILITY:
        chosen = rng.choice(encountered_indices)
        full[chosen] = 1.0
        return full
    values = [rng.expovariate(1.0) for _ in encountered_indices]
    total = sum(values)
    for index, value in zip(encountered_indices, values):
        full[index] = value / total
    return full


def _preference_stream(seed, updates, batch_size, encountered_indices):
    rng = random.Random(seed + 7002)
    return torch.tensor([_draw_preference_row(rng, encountered_indices)
                         for _ in range(updates * batch_size)], dtype=torch.float32)


def evaluation_grid(encountered_ids, new_objective):
    """41-point pair grids over schema-order pairs plus six pure targets."""
    encountered = set(encountered_ids)
    new = new_objective
    metadata = []
    for name in OLD_OBJECTIVE_IDS:
        if name in encountered:
            weights = [0.0] * len(SCHEMA_IDS)
            weights[SCHEMA_IDS.index(name)] = 1.0
            metadata.append({"group": "pure_old", "pair": name, "pref_id": 0,
                             "weights": weights, "interior": False, "required": (name,)})
    if new in encountered:
        weights = [0.0] * len(SCHEMA_IDS)
        weights[SCHEMA_IDS.index(new)] = 1.0
        metadata.append({"group": "pure_new", "pair": new, "pref_id": 0,
                         "weights": weights, "interior": False, "required": (new,)})
    pairs = []
    pairs.extend(("trained_old_pair", pair) for pair in TRAINED_OLD_PAIRS)
    pairs.extend(("untrained_old_pair", pair) for pair in UNTRAINED_OLD_PAIRS)
    pairs.extend(("new_old_pair", _canonical_pair((old, new))) for old in OLD_OBJECTIVE_IDS)
    for group, pair in pairs:
        if not set(pair) <= encountered:
            continue
        a, b = pair
        for index in range(41):
            weights = [0.0] * len(SCHEMA_IDS)
            weights[SCHEMA_IDS.index(a)] = (40 - index) / 40.0
            weights[SCHEMA_IDS.index(b)] = index / 40.0
            metadata.append({"group": group, "pair": f"{a}|{b}", "pref_id": index,
                             "weights": weights, "interior": index in PAIR_GRID_INTERIOR,
                             "required": pair})
    return metadata


def _leaf_return_matrix(definition, gamma):
    rows = []
    for leaf in range(2 ** definition.depth):
        scale = gamma ** (definition.depth - 1)
        rows.append([value * scale for value in definition.leaf_rewards[leaf]])
    return torch.tensor(rows, dtype=torch.float32)


@torch.no_grad()
def policy_leaves(agent: RetentionAgent, preferences):
    preferences = preferences.to(agent.device)
    count = len(preferences)
    nodes = torch.zeros(count, dtype=torch.long, device=agent.device)
    for _ in range(7):
        values = agent.action_values(agent.q, agent.states(nodes.tolist()), preferences)
        actions = (values * preferences.unsqueeze(1)).sum(-1).argmax(-1)
        nodes = 2 * nodes + 1 + actions
    return (nodes - 127).cpu()


@torch.no_grad()
def evaluate_policy(agent: RetentionAgent, definition, metadata, gamma):
    """Vectorized privileged policy evaluation over all requested preferences."""
    weights = torch.tensor([row["weights"] for row in metadata], dtype=torch.float32)
    leaves = policy_leaves(agent, weights)
    leaf_returns = _leaf_return_matrix(definition, gamma)
    chosen = leaf_returns[leaves]
    utility = (chosen * weights).sum(-1)
    oracle_utility = (weights @ leaf_returns.T).max(-1).values
    regret = oracle_utility - utility
    rows = []
    for index, row in enumerate(metadata):
        rows.append({
            **{key: row[key] for key in ("group", "pair", "pref_id", "interior")},
            "leaf": int(leaves[index]),
            "utility": float(utility[index]),
            "oracle_utility": float(oracle_utility[index]),
            "regret": float(regret[index]),
            "return": [float(value) for value in chosen[index]],
            "weights": row["weights"],
        })
    return rows


def exact_pure_q(definition, objective_index, gamma):
    depth = definition.depth
    total_nodes = 2 ** (depth + 1) - 1
    base = 2 ** depth - 1
    values = [0.0] * total_nodes
    for leaf in range(2 ** depth):
        values[base + leaf] = definition.leaf_rewards[leaf][objective_index]
    for node in range(base - 1, -1, -1):
        values[node] = max(values[2 * node + 1], values[2 * node + 2])
    rows = []
    for node in range(base):
        node_depth = (node + 1).bit_length() - 1
        remaining = depth - 1 - node_depth
        rows.append([
            gamma ** remaining * values[2 * node + 1],
            gamma ** remaining * values[2 * node + 2],
        ])
    return torch.tensor(rows, dtype=torch.float32)


@torch.no_grad()
def pure_objective_q_mse(agent: RetentionAgent, exact, objective_index, pure_weights):
    nodes = list(range(127))
    preferences = torch.tensor([pure_weights] * len(nodes), dtype=torch.float32,
                               device=agent.device)
    values = agent.action_values(agent.q, agent.states(nodes), preferences).cpu()
    return float(F.mse_loss(values[:, :, objective_index], exact))


def summarize_evaluation(rows, new_objective):
    pure = {row["pair"]: row for row in rows if row["group"] == "pure_old"}
    pure_new = next((row for row in rows if row["group"] == "pure_new"), None)
    pair_rows = {}
    for row in rows:
        if row["group"].endswith("_pair"):
            pair_rows.setdefault((row["group"], row["pair"]), []).append(row)
    pair_summary = []
    for (group, pair), values in sorted(pair_rows.items()):
        interior = [row["regret"] for row in values if row["interior"]]
        endpoints = {row["pref_id"]: row["regret"] for row in values if not row["interior"]}
        pair_summary.append({
            "group": group, "pair": pair,
            "interior_mean_regret": sum(interior) / len(interior),
            "interior_worst_regret": max(interior),
            "endpoint_a_regret": endpoints.get(0),
            "endpoint_b_regret": endpoints.get(40),
        })

    def aggregate(group):
        selected = [row for row in pair_summary if row["group"] == group]
        if not selected:
            return None, None
        means = [row["interior_mean_regret"] for row in selected]
        # Mean across equal-weight tasks; worst task is the largest task mean.
        return sum(means) / len(means), max(means)

    old_pure_values = [row["regret"] for row in pure.values()]
    summary = {
        "pure_protein_regret": pure.get("protein", {}).get("regret"),
        "pure_carbs_regret": pure.get("carbs", {}).get("regret"),
        "pure_fats_regret": pure.get("fats", {}).get("regret"),
        "pure_vitamins_regret": pure.get("vitamins", {}).get("regret"),
        "pure_new_regret": None if pure_new is None else pure_new["regret"],
        "pure_water_regret": (pure_new["regret"]
                              if new_objective == "water" and pure_new is not None else None),
        "old_pure_mean_regret": (sum(old_pure_values) / len(old_pure_values)
                                 if old_pure_values else None),
        "old_pure_worst_regret": max(old_pure_values) if old_pure_values else None,
    }
    for group, key in (("trained_old_pair", "old_trained_pair"),
                       ("untrained_old_pair", "old_untrained_pair"),
                       ("new_old_pair", "new_old_pair")):
        mean, worst = aggregate(group)
        summary[f"{key}_mean_regret"] = mean
        summary[f"{key}_worst_regret"] = worst
    return summary, pair_summary


def _write_csv(path, rows, fieldnames=None):
    if not rows and fieldnames is None:
        return
    fields = fieldnames or list(rows[0])
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _evaluation_fieldnames():
    return (["age_update", "cycle", "stage_index", "stage_name", "branch", "local_update",
             "group", "pair", "pref_id"]
            + [f"w_{name}" for name in SCHEMA_IDS]
            + ["leaf", "utility", "oracle_utility", "regret"]
            + [f"r_{name}" for name in SCHEMA_IDS])


def _flat_evaluation_rows(raw_rows, *, age_update="", cycle="", stage_index="",
                          stage_name="", branch="", local_update=""):
    for row in raw_rows:
        yield {
            "age_update": age_update, "cycle": cycle, "stage_index": stage_index,
            "stage_name": stage_name, "branch": branch, "local_update": local_update,
            "group": row["group"], "pair": row["pair"], "pref_id": row["pref_id"],
            **{f"w_{name}": row["weights"][index] for index, name in enumerate(SCHEMA_IDS)},
            "leaf": row["leaf"], "utility": row["utility"],
            "oracle_utility": row["oracle_utility"], "regret": row["regret"],
            **{f"r_{name}": row["return"][index] for index, name in enumerate(SCHEMA_IDS)},
        }


def _record_steps(adaptation_updates, eval_interval, early_steps):
    steps = {0}
    steps.update(step for step in early_steps if step <= adaptation_updates)
    steps.update(range(eval_interval, adaptation_updates + 1, eval_interval))
    steps.add(adaptation_updates)
    return sorted(steps)


def _hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def _run_metadata(options, full_definition, full_library):
    stages = cycle_stages(1)
    snapshot_stages = [stage for stage in stages if stage.stage_index == 4][0]
    test_stage = new_objective_stage(options.new_objective)
    ages = [4 * options.updates_per_stage * cycle for cycle in options.snapshot_cycles]
    record_steps = _record_steps(options.adaptation_updates, options.eval_interval,
                                 options.early_steps)
    return {
        "schema_ids": list(SCHEMA_IDS),
        "old_objective_ids": list(OLD_OBJECTIVE_IDS),
        "new_objective": options.new_objective,
        "retest_objective": (RETEST_NEW_OBJECTIVE if options.new_objective == PRIMARY_NEW_OBJECTIVE
                             else PRIMARY_NEW_OBJECTIVE),
        "cycle_active_pairs": [list(pair) for pair in CYCLE_ACTIVE_PAIRS],
        "first_cycle_stage_encountered": [list(stage.encountered_ids) for stage in stages],
        "snapshot_cycle_updates": ages,
        "snapshot_stage": {"name": snapshot_stages.name, "active_ids": list(snapshot_stages.active_ids)},
        "test_stage": {"name": test_stage.name, "encountered_ids": list(test_stage.encountered_ids),
                       "active_ids": list(test_stage.active_ids)},
        "fixed_structure": True,
        "fixed_behavior_library": True,
        "behavior_library": library_summary(full_library),
        "environment_steps_generated": len(full_library),
        "online_environment_steps_history": 0,
        "observation_mode": options.observation_mode,
        "preference_sampling": {
            "pure_probability": PURE_PREFERENCE_PROBABILITY,
            "pure_choice": "uniform over encountered objectives",
            "mixture": "Dirichlet(1) over encountered objectives",
            "unseen_weight": 0.0,
        },
        "history_preference_sampling": ("50% uniform pure atoms over encountered; "
                                        "50% Dirichlet(1) over encountered; zero on unseen"),
        "adaptation_preference_sampling": ("shared pre-generated stream: 50% uniform pure "
                                           "atoms over five encountered; 50% Dirichlet(1) "
                                           "over five encountered; zero on unseen"),
        "loss_objective_rule": "encountered indices only; observed labels override table completions",
        "target_rule": ("hard sync at stage switch; target_interval local steps; "
                        "tau interpolation; no age phase difference"),
        "record_steps": record_steps,
        "history_only": options.history_only,
        "evaluate_history_cycles_only": options.evaluate_history_cycles_only,
        "history_mechanism_diagnostics": options.history_mechanism_diagnostics,
        "pair_grid": "41 points over w in {0, .025, ..., 1}; interior 39 define compromise",
        "trained_old_pairs": [list(pair) for pair in TRAINED_OLD_PAIRS],
        "untrained_old_pairs": [list(pair) for pair in UNTRAINED_OLD_PAIRS],
        "new_old_pairs": [list(_canonical_pair((old, options.new_objective)))
                          for old in OLD_OBJECTIVE_IDS],
        "privileged_rewards": "evaluation_only",
        "runtime_limit": "development probe; no long training authorization implied",
    }


def _setup_manifest(options, root, full_definition, full_library):
    source_paths = [
        "src/cmorl/age_retention_probe.py", "src/cmorl/networks.py",
        "src/cmorl/plasticity.py", "src/cmorl/ftn.py", "src/cmorl/replay.py",
        "src/cmorl/reward_memory.py", "src/cmorl/evaluation.py",
    ]
    return {
        "purpose": "multitask_ftn_age_retention_probe",
        "schema_version": 1,
        "status": "running",
        "options": {**asdict(options), "snapshot_cycles": list(options.snapshot_cycles),
                    "early_steps": list(options.early_steps), "branches": list(options.branches)},
        "code": {
            "commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                              text=True).strip(),
            "dirty": bool(subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"],
                                                  text=True)),
            "source_sha256": {path: _hash_file(root / path) for path in source_paths},
        },
        "versions": {package: version(package) for package in ("torch", "numpy", "avalanche-lib")},
        "environment_definition_sha256": sha256(
            json.dumps(asdict(full_definition), sort_keys=True).encode()).hexdigest(),
        "full_library_sha256": library_digest(full_library),
        "protocol": _run_metadata(options, full_definition, full_library),
    }


def _evaluate_and_summarize(agent, definition, options, encountered_ids, include_new=True):
    metadata = evaluation_grid(encountered_ids, options.new_objective)
    if not include_new:
        metadata = [row for row in metadata if row["group"] in ("pure_old", "trained_old_pair")
                    or (row["group"] == "untrained_old_pair"
                        and set(row["required"]) <= set(encountered_ids))]
    raw = evaluate_policy(agent, definition, metadata, options.evaluation_gamma)
    summary, pairs = summarize_evaluation(raw, options.new_objective)
    exact = exact_pure_q(definition, SCHEMA_IDS.index(options.new_objective), options.gamma)
    pure_weights = [0.0] * len(SCHEMA_IDS)
    pure_weights[SCHEMA_IDS.index(options.new_objective)] = 1.0
    summary["pure_new_q_mse"] = pure_objective_q_mse(
        agent, exact, SCHEMA_IDS.index(options.new_objective), pure_weights)
    return raw, summary, pairs


def _history_stage_labels(agent, cycle, environment_steps_generated, full_library,
                          full_definition):
    truth_audit = table_truth_audit(agent.reward_table, full_library,
                                    OLD_OBJECTIVE_IDS)
    return {
        "cycle": cycle,
        "history_updates": agent.history_updates,
        "stages_completed": 4 * cycle,
        "cycles_completed": cycle,
        "environment_steps_generated": environment_steps_generated,
        "fixed_library_samples_exposed": 4 * cycle * len(full_library),
        "label_counts": deepcopy(agent.label_counts),
        "reward_table_objectives": sorted({name for entry in agent.reward_table.values.values()
                                           for name in entry}),
        "table_truth_audit": truth_audit,
        "table_truth_exact": all(row["exact_equal"] for row in truth_audit),
    }


def table_truth_audit(table, true_library, objective_names):
    """Compare stored table labels with complete full-reward labels on every edge."""
    by_edge = {(row.state, row.action): dict(zip(row.reward.objective_ids,
                                                  row.reward.values))
               for row in true_library}
    rows = []
    for name in objective_names:
        checked = 0
        mismatches = 0
        missing = 0
        max_diff = 0.0
        for edge, truth in by_edge.items():
            entry = table.values.get(edge, {})
            if name not in entry:
                missing += 1
                continue
            checked += 1
            difference = abs(float(entry[name]) - float(truth[name]))
            if difference != 0.0:
                mismatches += 1
                max_diff = max(max_diff, difference)
        rows.append({"objective": name, "checked": checked, "missing": missing,
                     "mismatches": mismatches, "max_abs_diff": max_diff,
                     "exact_equal": missing == 0 and mismatches == 0})
    return rows


@torch.no_grad()
def mechanism_snapshot_rows(agent, age, cycle, definition, full_library):
    """Read-only plasticity mechanism probes on one frozen history snapshot.

    Long-format rows keep the table extensible: scope distinguishes hidden
    layers, objective heads and the optimizer.  Nothing here writes back to the
    agent, and only encountered objectives are scored so a history-only scan
    never touches unseen reward labels.
    """
    rows = []
    encountered = agent.stage.encountered_ids
    weights = [0.0] * len(SCHEMA_IDS)
    for name in encountered:
        weights[SCHEMA_IDS.index(name)] = 1.0 / len(encountered)
    nodes = sorted({row.state for row in full_library})
    states = agent.states(nodes)
    preferences = torch.tensor([weights] * len(nodes), dtype=torch.float32,
                               device=agent.device)
    agent.action_values(agent.q, states, preferences)  # populates shared.activations
    for layer_index, (layer, features) in enumerate(
            zip(agent.q.shared.layers, agent.q.shared.activations, strict=True)):
        activity = features.abs().mean(0).cpu()
        score = activity / activity.mean().clamp_min(1e-12)
        values = {
            "dormant_le_0": float((score <= 0.0).float().mean()),
            "dormant_le_0.025": float((score <= 0.025).float().mean()),
            "dormant_le_0.1": float((score <= 0.1).float().mean()),
            "effective_rank": effective_rank(features),
            "activity_mean": float(activity.mean()),
            "weight_l2": float(layer.weight.square().sum().sqrt()),
            "weight_abs_mean": float(layer.weight.abs().mean()),
        }
        for name, value in values.items():
            rows.append({"age_update": age, "cycle": cycle, "scope": "layer",
                         "index": layer_index, "name": name, "value": value})
    # Optimizer second-moment scale: how much of Adam's step is still live.
    ratios = []
    for parameter in agent.q.parameters():
        state = agent.q_optimizer.state.get(parameter, {})
        momentum = state.get("exp_avg")
        variance = state.get("exp_avg_sq")
        if isinstance(momentum, torch.Tensor) and isinstance(variance, torch.Tensor):
            ratio = momentum.abs() / (variance.sqrt() + 1e-8)
            ratios.append(float(ratio.mean()))
    if ratios:
        rows.append({"age_update": age, "cycle": cycle, "scope": "optimizer",
                     "index": -1, "name": "adam_m_over_sqrt_v_mean",
                     "value": sum(ratios) / len(ratios)})
        rows.append({"age_update": age, "cycle": cycle, "scope": "optimizer",
                     "index": -1, "name": "adam_ratio_max", "value": max(ratios)})
    # Privileged head error, encountered objectives only.
    for name in encountered:
        objective_index = SCHEMA_IDS.index(name)
        exact = exact_pure_q(definition, objective_index, agent.config.gamma)
        pure = [0.0] * len(SCHEMA_IDS)
        pure[objective_index] = 1.0
        rows.append({"age_update": age, "cycle": cycle, "scope": "head",
                     "index": objective_index, "name": f"pure_{name}_q_mse",
                     "value": pure_objective_q_mse(agent, exact, objective_index, pure)})
    return rows


def optimizer_snapshot_rows(agent, age, cycle):
    rows = []
    index = 0
    for group in agent.q_optimizer.param_groups:
        for parameter in group["params"]:
            state = agent.q_optimizer.state.get(parameter, {})
            step = state.get("step", 0)
            step_value = float(step.item()) if isinstance(step, torch.Tensor) else float(step)
            momentum = state.get("exp_avg")
            variance = state.get("exp_avg_sq")
            rows.append({
                "age_update": age, "cycle": cycle, "parameter_index": index,
                "shape": "x".join(str(value) for value in parameter.shape),
                "step": step_value,
                "exp_avg_abs_mean": (float(momentum.abs().mean()) if isinstance(momentum, torch.Tensor)
                                     else None),
                "exp_avg_sq_abs_mean": (float(variance.abs().mean())
                                        if isinstance(variance, torch.Tensor) else None),
            })
            index += 1
    return rows


def _run(options, full_definition, output_root):
    started = time.monotonic()
    device = resolve_device(options.device)
    full_library = path_library(full_definition, SCHEMA_IDS)
    agent_config = options.agent_config()
    agent = RetentionAgent(agent_config)
    if len(full_library) > options.replay_capacity:
        raise ValueError("replay_capacity must hold the complete fixed behavior library")
    stages_by_cycle = {cycle: cycle_stages(cycle) for cycle in range(1, max(options.snapshot_cycles) + 1)}
    snapshots = {}
    history_rows = []
    history_pair_rows = []
    history_metrics = []
    optimizer_rows = []
    mechanism_rows = []
    history_eval_path = output_root / "history-evaluations.csv.gz"
    history_fields = _evaluation_fieldnames()
    with gzip.open(history_eval_path, "xt", newline="") as history_handle:
        history_writer = csv.DictWriter(history_handle, fieldnames=history_fields)
        history_writer.writeheader()
        for cycle in range(1, max(options.snapshot_cycles) + 1):
            for stage in stages_by_cycle[cycle]:
                agent.set_stage(stage)
                agent.sync_target()
                transitions = masked_library(full_definition, full_library, stage.active_ids)
                agent.observe_library(transitions)
                losses = None
                for _ in range(options.updates_per_stage):
                    losses = agent.update()
                history_rows.append({
                    "cycle": cycle, "stage_index": stage.stage_index,
                    "stage_name": stage.name, "update_count": agent.history_updates,
                    "schema_ids": "|".join(stage.schema_ids),
                    "encountered_ids": "|".join(stage.encountered_ids),
                    "active_ids": "|".join(stage.active_ids),
                    "stages_completed": (cycle - 1) * 4 + stage.stage_index,
                    "q_loss": None if losses is None else losses["q_loss"],
                })
                cycle_end = stage.stage_index == 4
                evaluate_history = (options.evaluate_history_stages
                                    and (not options.evaluate_history_cycles_only or cycle_end))
                if evaluate_history:
                    metadata = evaluation_grid(stage.encountered_ids, options.new_objective)
                    metadata = [row for row in metadata if row["group"] != "pure_new"]
                    raw = evaluate_policy(agent, full_definition, metadata,
                                          options.evaluation_gamma)
                    summary, pairs = summarize_evaluation(raw, options.new_objective)
                    history_metrics.append({
                        "cycle": cycle, "stage_index": stage.stage_index,
                        "stage_name": stage.name, "update_count": agent.history_updates,
                        "encountered_ids": "|".join(stage.encountered_ids),
                        "active_ids": "|".join(stage.active_ids),
                        **summary,
                    })
                    for row in _flat_evaluation_rows(
                            raw, cycle=cycle, stage_index=stage.stage_index,
                            stage_name=stage.name, branch="history",
                            local_update=agent.history_updates):
                        history_writer.writerow(row)
                    history_pair_rows.extend({"cycle": cycle, "stage_index": stage.stage_index,
                                              "stage_name": stage.name,
                                              "update_count": agent.history_updates, **row}
                                             for row in pairs)
                if cycle_end:
                    if options.history_only:
                        optimizer_rows.extend(optimizer_snapshot_rows(
                            agent, agent.history_updates, cycle))
                        if options.history_mechanism_diagnostics:
                            mechanism_rows.extend(mechanism_snapshot_rows(
                                agent, agent.history_updates, cycle,
                                full_definition, full_library))
                    elif cycle in options.snapshot_cycles:
                        snapshots[cycle] = clone_agent(agent)
    history_metric_fields = (["cycle", "stage_index", "stage_name", "update_count",
                              "encountered_ids", "active_ids",
                              "pure_protein_regret", "pure_carbs_regret",
                              "pure_fats_regret", "pure_vitamins_regret", "pure_new_regret",
                              "pure_water_regret", "old_pure_mean_regret",
                              "old_pure_worst_regret", "old_trained_pair_mean_regret",
                              "old_trained_pair_worst_regret",
                              "old_untrained_pair_mean_regret",
                              "old_untrained_pair_worst_regret",
                              "new_old_pair_mean_regret", "new_old_pair_worst_regret"])
    _write_csv(output_root / "history-metrics.csv", history_metrics, history_metric_fields)
    history_pair_fields = ["cycle", "stage_index", "stage_name", "update_count", "group", "pair",
                           "interior_mean_regret", "interior_worst_regret",
                           "endpoint_a_regret", "endpoint_b_regret"]
    _write_csv(output_root / "history-pair-summary.csv", history_pair_rows,
               history_pair_fields)
    history_stage_fields = ["cycle", "stage_index", "stage_name", "update_count",
                            "schema_ids", "encountered_ids", "active_ids",
                            "stages_completed", "q_loss"]
    _write_csv(output_root / "history-stages.csv", history_rows, history_stage_fields)
    optimizer_fields = ["age_update", "cycle", "parameter_index", "shape", "step",
                        "exp_avg_abs_mean", "exp_avg_sq_abs_mean"]
    if options.history_only:
        _write_csv(output_root / "optimizer-snapshot.csv", optimizer_rows, optimizer_fields)
        if options.history_mechanism_diagnostics:
            _write_csv(output_root / "history-mechanisms.csv", mechanism_rows,
                       ["age_update", "cycle", "scope", "index", "name", "value"])
        summary_document = {
            "history_only": True,
            "history_cycles_completed": max(options.snapshot_cycles),
            "history_mechanism_diagnostics": options.history_mechanism_diagnostics,
            "branch_summaries": {},
            "completion_audits": {},
            "branch_initial_checks": {},
            "record_steps": [],
            "wall_seconds": time.monotonic() - started,
        }
        (output_root / "summary.json").write_text(
            json.dumps(summary_document, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        return summary_document
    if not snapshots:
        raise RuntimeError("No snapshots were produced")

    # Shared adaptation streams: identical for every age, branch and observation mode.
    test_stage = new_objective_stage(options.new_objective)
    encountered_indices = test_stage.encountered_indices()
    batch_stream = _batch_stream(options.seed, options.adaptation_updates, len(full_library),
                                 options.batch_size)
    preference_stream = _preference_stream(options.seed, options.adaptation_updates,
                                           options.batch_size, encountered_indices)
    record_steps = _record_steps(options.adaptation_updates, options.eval_interval,
                                 options.early_steps)
    record_set = set(record_steps)
    main_switch_visible = test_stage.active_ids
    reference_switch_visible = test_stage.encountered_ids
    switch_visible = (main_switch_visible if options.observation_mode == "main"
                      else reference_switch_visible)
    switch_library = masked_library(full_definition, full_library, switch_visible)
    metrics_rows = []
    pair_rows = []
    raw_path = output_root / "adaptation-evaluations.csv.gz"
    raw_fields = _evaluation_fieldnames()
    metric_fields = (["age_update", "cycle", "branch", "local_update",
                      "pure_protein_regret", "pure_carbs_regret", "pure_fats_regret",
                      "pure_vitamins_regret", "pure_new_regret", "pure_water_regret",
                      "pure_new_q_mse", "old_pure_mean_regret", "old_pure_worst_regret",
                      "old_trained_pair_mean_regret", "old_trained_pair_worst_regret",
                      "old_untrained_pair_mean_regret", "old_untrained_pair_worst_regret",
                      "new_old_pair_mean_regret", "new_old_pair_worst_regret"])
    pair_fields = ["age_update", "cycle", "branch", "local_update", "group", "pair",
                   "interior_mean_regret", "interior_worst_regret",
                   "endpoint_a_regret", "endpoint_b_regret"]
    summary_by_branch = {}
    audits = {}
    branch_checks = {}
    exact_water = exact_pure_q(full_definition, SCHEMA_IDS.index(options.new_objective),
                               options.gamma)
    with gzip.open(raw_path, "xt", newline="") as raw_handle:
        raw_writer = csv.DictWriter(raw_handle, fieldnames=raw_fields)
        raw_writer.writeheader()
        for cycle in options.snapshot_cycles:
            snapshot = snapshots[cycle]
            age = snapshot.history_updates
            optimizer_rows.extend(optimizer_snapshot_rows(snapshot, age, cycle))
            label_snapshot = _history_stage_labels(
                snapshot, cycle, len(full_library), full_library, full_definition)
            # Pre-switch evaluation reads only the snapshot; never writes back.
            pre_metadata = evaluation_grid(snapshot.stage.encountered_ids, options.new_objective)
            pre_metadata = [row for row in pre_metadata if row["group"] != "pure_new"]
            pre_raw = evaluate_policy(snapshot, full_definition, pre_metadata,
                                      options.evaluation_gamma)
            pre_summary, pre_pairs = summarize_evaluation(pre_raw, options.new_objective)
            metrics_rows.append({"age_update": age, "cycle": cycle, "branch": "pre_switch",
                                 "local_update": "pre_switch", **pre_summary})
            for row in pre_pairs:
                pair_rows.append({"age_update": age, "cycle": cycle, "branch": "pre_switch",
                                  "local_update": "pre_switch", **row})
            parent = clone_agent(snapshot)
            parent.set_stage(test_stage, visible_ids=switch_visible)
            parent.sync_target()
            parent.observe_library(switch_library)
            audit = completion_audit(parent.reward_table, switch_library,
                                     test_stage.encountered_ids, full_library)
            unseen = [name for name in SCHEMA_IDS if name not in test_stage.encountered_ids]
            table_objectives = sorted({name for entry in parent.reward_table.values.values()
                                       for name in entry})
            audit_record = {
                "cycle": cycle, "age_update": age,
                "completion": audit,
                "completion_exact_equal": all(row["exact_equal"] for row in audit),
                "unseen_objectives": unseen,
                "unseen_present_in_table": [name for name in unseen
                                            if name in table_objectives],
                "table_objectives": table_objectives,
                "observation_mode": options.observation_mode,
            }
            audits[str(cycle)] = audit_record
            branches = {}
            for branch_name in options.branches:
                branch = clone_agent(parent)
                if branch_name == "reset_optimizer":
                    branch.reset_q_optimizer()
                    assert_optimizer_bound(branch)
                branches[branch_name] = branch
            initial_digests = {name: branch_initial_state(branch)
                               for name, branch in branches.items()}
            retain_initial = initial_digests.get("retain")
            if retain_initial is not None:
                for name in ("reset_optimizer",):
                    if name in initial_digests:
                        ref = initial_digests[name]
                        branch_checks[f"{cycle}:{name}"] = {
                            "q_equal": ref["q"] == retain_initial["q"],
                            "target_equal": ref["target"] == retain_initial["target"],
                            "reward_table_equal": ref["reward_table"] == retain_initial["reward_table"],
                            "replay_equal": ref["replay"] == retain_initial["replay"],
                            "optimizer_state_equal": ref["optimizer"] == retain_initial["optimizer"],
                            "optimizer_reset_empty": len(branches[name].q_optimizer.state) == 0,
                            "rng_equal": ref["batch_rng"] == retain_initial["batch_rng"]
                                         and ref["preference_rng"] == retain_initial["preference_rng"],
                        }
            branch_summaries = {}
            for branch_name, branch in branches.items():
                raw, summary, pairs = _evaluate_and_summarize(
                    branch, full_definition, options, test_stage.encountered_ids,
                    include_new=True)
                summary["pure_new_q_mse"] = pure_objective_q_mse(
                    branch, exact_water, SCHEMA_IDS.index(options.new_objective),
                    [1.0 if name == options.new_objective else 0.0 for name in SCHEMA_IDS])
                metrics_rows.append({"age_update": age, "cycle": cycle, "branch": branch_name,
                                     "local_update": 0, **summary})
                for row in _flat_evaluation_rows(
                        raw, age_update=age, cycle=cycle, stage_index=0,
                        stage_name=test_stage.name, branch=branch_name, local_update=0):
                    raw_writer.writerow(row)
                for row in pairs:
                    pair_rows.append({"age_update": age, "cycle": cycle, "branch": branch_name,
                                      "local_update": 0, **row})
                branch_summaries[branch_name] = {"curve": [(0, summary)], "labels": None}
            for local_update in range(1, options.adaptation_updates + 1):
                batch_indices = batch_stream[local_update - 1]
                preferences = preference_stream[
                    (local_update - 1) * options.batch_size:local_update * options.batch_size]
                for branch_name, branch in branches.items():
                    branch.update(batch_indices=batch_indices, full_preferences=preferences,
                                  local_update=local_update)
                if local_update in record_set:
                    for branch_name, branch in branches.items():
                        raw, summary, pairs = _evaluate_and_summarize(
                            branch, full_definition, options, test_stage.encountered_ids,
                            include_new=True)
                        summary["pure_new_q_mse"] = pure_objective_q_mse(
                            branch, exact_water, SCHEMA_IDS.index(options.new_objective),
                            [1.0 if name == options.new_objective else 0.0
                             for name in SCHEMA_IDS])
                        metrics_rows.append({"age_update": age, "cycle": cycle,
                                             "branch": branch_name,
                                             "local_update": local_update, **summary})
                        for row in _flat_evaluation_rows(
                                raw, age_update=age, cycle=cycle, stage_index=0,
                                stage_name=test_stage.name, branch=branch_name,
                                local_update=local_update):
                            raw_writer.writerow(row)
                        for row in pairs:
                            pair_rows.append({"age_update": age, "cycle": cycle,
                                              "branch": branch_name,
                                              "local_update": local_update, **row})
                        branch_summaries[branch_name]["curve"].append((local_update, summary))
            for branch_name, branch in branches.items():
                curve = branch_summaries[branch_name]["curve"]
                branch_summaries[branch_name] = {
                    "age_update": age, "cycle": cycle,
                    "branch": branch_name,
                    "labels": deepcopy(branch.label_counts),
                    "initial": curve[0][1],
                    "final": curve[-1][1],
                    "pure_new_regret_curve": [[step, row["pure_new_regret"]]
                                              for step, row in curve],
                    "pure_new_q_mse_curve": [[step, row["pure_new_q_mse"]]
                                             for step, row in curve],
                }
            summary_by_branch.setdefault(str(age), {})
            for branch_name, value in branch_summaries.items():
                summary_by_branch[str(age)][branch_name] = value
            summary_by_branch[str(age)]["_audit"] = audit_record
            summary_by_branch[str(age)]["_label_snapshot"] = label_snapshot
            summary_by_branch[str(age)]["_pre_switch"] = pre_summary
            summary_by_branch[str(age)]["_initial_branch_checks"] = {
                name: initial_digests[name] for name in initial_digests
            }
    _write_csv(output_root / "adaptation-metrics.csv", metrics_rows, metric_fields)
    _write_csv(output_root / "adaptation-pair-summary.csv", pair_rows, pair_fields)
    _write_csv(output_root / "optimizer-snapshot.csv", optimizer_rows, optimizer_fields)
    summary_document = {
        "branch_summaries": summary_by_branch,
        "completion_audits": audits,
        "branch_initial_checks": branch_checks,
        "record_steps": record_steps,
        "wall_seconds": time.monotonic() - started,
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary_document, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return summary_document


def run_experiment(options: AgeRetentionOptions):
    root = Path(__file__).resolve().parents[2]
    output = Path(options.output)
    if not output.is_absolute():
        output = root / output
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output}")
    asset_path = Path(options.asset)
    if not asset_path.is_absolute():
        asset_path = root / asset_path
    full_definition = load_ftn_definition(asset_path)
    if full_definition.objective_ids != SCHEMA_IDS:
        raise ValueError("Age retention probe requires the six-slot FTN objective schema")
    full_library = path_library(full_definition, SCHEMA_IDS)
    output.mkdir(parents=True, exist_ok=False)
    manifest = _setup_manifest(options, root, full_definition, full_library)
    started = time.monotonic()
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with isolated_rng(resolve_device(options.device), options.seed):
            document = _run(options, full_definition, output)
        manifest.update(status="completed", wall_seconds=time.monotonic() - started,
                        summary=document)
    except BaseException as error:
        manifest.update(status="failed", error=repr(error),
                        wall_seconds=time.monotonic() - started)
        raise
    finally:
        manifest["artifacts"] = {
            str(path.relative_to(output)): {"bytes": path.stat().st_size,
                                            "sha256": _hash_file(path)}
            for path in sorted(output.rglob("*")) if path.is_file() and path.name != "manifest.json"
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        torch.set_num_threads(previous_threads)
    return manifest


def _parse_config(config_path, overrides):
    import tomllib
    root = Path(__file__).resolve().parents[2]
    with Path(config_path).open("rb") as handle:
        document = tomllib.load(handle)
    values = document.get("experiment")
    if not isinstance(values, dict):
        raise ValueError("Configuration must contain [experiment]")
    allowed = {field for field in AgeRetentionOptions.__dataclass_fields__}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown experiment fields: {sorted(unknown)}")
    values = dict(values)
    for key in ("snapshot_cycles", "early_steps", "branches"):
        if key in values and isinstance(values[key], list):
            values[key] = tuple(values[key])
    values.update({key: value for key, value in overrides.items() if value is not None})
    missing = {"asset", "output"} - set(values)
    if missing:
        raise ValueError(f"Missing experiment fields: {sorted(missing)}")
    return AgeRetentionOptions(**values)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--updates-per-stage", type=int, default=None)
    parser.add_argument("--adaptation-updates", type=int, default=None)
    parser.add_argument("--snapshot-cycles", default=None,
                        help="Comma-separated complete cycles")
    parser.add_argument("--observation-mode", choices=("main", "full_reference"), default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--new-objective", choices=(PRIMARY_NEW_OBJECTIVE, RETEST_NEW_OBJECTIVE),
                        default=None)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default=None)
    parser.add_argument("--branches", default=None, help="Comma-separated retain,reset_optimizer")
    parser.add_argument("--history-only", action="store_true", default=None,
                        help="Advance and evaluate history only; skip adaptation curves")
    parser.add_argument("--history-cycle-evaluation-only", action="store_true", default=None,
                        help="Evaluate history only at complete cycle boundaries")
    parser.add_argument("--history-mechanism-diagnostics", action="store_true", default=None,
                        help="Record read-only layer/optimizer/head mechanism probes per cycle")
    args = parser.parse_args()
    overrides = {"output": args.output, "seed": args.seed, "width": args.width,
                 "updates_per_stage": args.updates_per_stage,
                 "adaptation_updates": args.adaptation_updates,
                 "observation_mode": args.observation_mode,
                 "eval_interval": args.eval_interval,
                 "new_objective": args.new_objective, "device": args.device,
                 "history_only": args.history_only,
                 "evaluate_history_cycles_only": args.history_cycle_evaluation_only,
                 "history_mechanism_diagnostics": args.history_mechanism_diagnostics}
    if args.snapshot_cycles is not None:
        overrides["snapshot_cycles"] = tuple(int(value) for value in args.snapshot_cycles.split(","))
    if args.branches is not None:
        overrides["branches"] = tuple(value for value in args.branches.split(",") if value)
    options = _parse_config(args.config, overrides)
    manifest = run_experiment(options)
    print(json.dumps({"status": manifest["status"], "output": options.output,
                      "wall_seconds": manifest.get("wall_seconds"),
                      "artifacts": list(manifest["artifacts"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
