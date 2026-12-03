"""A diagnostic binary tree. This is not the published FTN benchmark."""

from dataclasses import dataclass
from math import isfinite
from typing import Tuple

from .contracts import ObjectiveStage, ObservedReward, validate_schedule


OBJECTIVE_IDS = ("food", "safety", "efficiency")
# Terminal rewards, ordered by the binary path from left to right.
LEAF_REWARDS = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.65, 0.65, 0.10),
    (0.10, 0.65, 0.65),
    (0.65, 0.10, 0.65),
    (0.50, 0.50, 0.50),
    (0.10, 0.10, 0.10),
)
DEFAULT_SCHEDULE = (
    ObjectiveStage("A", OBJECTIVE_IDS[:2], ("food", "safety")),
    ObjectiveStage("B", OBJECTIVE_IDS, ("safety", "efficiency")),
    ObjectiveStage("A-return", OBJECTIVE_IDS, ("food", "safety")),
)


@dataclass(frozen=True)
class TreeDefinition:
    objective_ids: Tuple[str, ...] = OBJECTIVE_IDS
    leaf_rewards: Tuple[Tuple[float, ...], ...] = LEAF_REWARDS

    def __post_init__(self) -> None:
        count = len(self.leaf_rewards)
        if count < 2 or count & (count - 1):
            raise ValueError("Leaf count must be a power of two, at least two")
        if not self.objective_ids or len(set(self.objective_ids)) != len(self.objective_ids):
            raise ValueError("Objective schema must be nonempty and unique")
        if any(not isinstance(item, str) or not item for item in self.objective_ids):
            raise ValueError("Objective IDs must be nonempty strings")
        for reward in self.leaf_rewards:
            if len(reward) != len(self.objective_ids) or not all(map(isfinite, reward)):
                raise ValueError("Leaf rewards must be finite vectors in schema order")

    @property
    def depth(self) -> int:
        return len(self.leaf_rewards).bit_length() - 1


@dataclass(frozen=True)
class Step:
    observation: int
    reward: ObservedReward
    terminated: bool
    truncated: bool = False


class MaskedTree:
    """Integer observations, binary actions, explicit episode lifecycle.

    TreeDefinition is evaluation/configuration data. Training code should receive
    this environment interface rather than the full definition or reward table.
    Stage changes are allowed only between episodes. There is no time limit.
    """

    def __init__(self, definition: TreeDefinition, stage: ObjectiveStage):
        self._definition = definition
        self._stage = stage
        self._check_stage(stage)
        self._node = 0
        self._level = 0
        self._running = False

    def _check_stage(self, stage: ObjectiveStage) -> None:
        if not set(stage.known_ids) <= set(self._definition.objective_ids):
            raise ValueError("Stage contains unknown objective IDs")

    def set_stage(self, stage: ObjectiveStage) -> None:
        if self._running:
            raise RuntimeError("Change stages only between episodes")
        self._check_stage(stage)
        self._stage = stage

    def reset(self) -> int:
        self._node, self._level, self._running = 0, 0, True
        return self._node

    def step(self, action: int) -> Step:
        if not self._running:
            raise RuntimeError("Call reset before stepping a new episode")
        if type(action) is not int or action not in (0, 1):
            raise ValueError("Actions must be integer 0 or 1")
        self._node = 2 * self._node + 1 + action
        self._level += 1
        terminated = self._level == self._definition.depth
        reward = (0.0,) * len(self._definition.objective_ids)
        if terminated:
            leaf = self._node - (2 ** self._definition.depth - 1)
            reward = self._definition.leaf_rewards[leaf]
            self._running = False
        visible = ObservedReward(
            self._definition.objective_ids,
            tuple(
                value if name in self._stage.active_ids else None
                for name, value in zip(self._definition.objective_ids, reward)
            ),
        )
        return Step(self._node, visible, terminated)


validate_schedule(DEFAULT_SCHEDULE, OBJECTIVE_IDS)
