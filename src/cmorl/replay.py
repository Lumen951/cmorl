"""Bounded stage-local replay of raw, partially observed transitions."""

from collections import deque
from dataclasses import asdict, dataclass
import random

from .contracts import ObservedReward


@dataclass(frozen=True)
class Transition:
    state: int
    action: int
    reward: ObservedReward
    next_state: int
    terminated: bool
    truncated: bool = False


class StageReplay:
    def __init__(self, capacity: int):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Replay capacity must be a positive integer")
        self._items = deque(maxlen=capacity)
        self.stage = None

    def start_stage(self, stage):
        self._items.clear()
        self.stage = stage

    def append(self, transition: Transition):
        if self.stage is None:
            raise RuntimeError("Start a replay stage before collecting transitions")
        if transition.reward.objective_ids[:len(self.stage.known_ids)] != self.stage.known_ids:
            raise ValueError("Replay schema does not match the stage objective order")
        visible = tuple(name for name, mask in zip(
            transition.reward.objective_ids, transition.reward.observed_mask
        ) if mask)
        if set(visible) != set(self.stage.active_ids):
            raise ValueError("Replay may contain only the current stage's visible labels")
        self._items.append(transition)

    def sample(self, batch_size: int, rng: random.Random):
        if not 0 < batch_size <= len(self._items):
            raise ValueError("Replay batch size must lie within the stored sample count")
        return rng.sample(list(self._items), batch_size)

    def state_dict(self):
        return [asdict(item) for item in self._items]

    def load_state_dict(self, rows):
        self._items.clear()
        for row in rows:
            row = dict(row)
            row["reward"] = ObservedReward(**row["reward"])
            self.append(Transition(**row))

    def __len__(self):
        return len(self._items)
