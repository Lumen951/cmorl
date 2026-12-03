"""Stable objective identities and explicit missing-reward representation."""

from dataclasses import dataclass
from math import isfinite
from typing import Optional, Tuple


@dataclass(frozen=True)
class ObjectiveStage:
    """A fixed global schema; only previously introduced objectives are known."""

    name: str
    known_ids: Tuple[str, ...]
    active_ids: Tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.name or not self.known_ids or not self.active_ids:
            raise ValueError("Stage name and objective sets must be nonempty")
        for ids in (self.known_ids, self.active_ids):
            if any(not isinstance(item, str) or not item for item in ids):
                raise ValueError("Objective IDs must be nonempty strings")
            if len(set(ids)) != len(ids):
                raise ValueError("Objective IDs must be unique")
        if not set(self.active_ids) <= set(self.known_ids):
            raise ValueError("Active objectives must be known")


@dataclass(frozen=True)
class ObservedReward:
    """None means unavailable, including objectives that are not yet known."""

    objective_ids: Tuple[str, ...]
    values: Tuple[Optional[float], ...]

    def __post_init__(self) -> None:
        if not self.objective_ids or len(self.objective_ids) != len(self.values):
            raise ValueError("Reward schema and values must have equal nonzero length")
        if any(not isinstance(item, str) or not item for item in self.objective_ids):
            raise ValueError("Objective IDs must be nonempty strings")
        if len(set(self.objective_ids)) != len(self.objective_ids):
            raise ValueError("Objective IDs must be unique")
        if any(value is not None and not isfinite(value) for value in self.values):
            raise ValueError("Observed rewards must be finite")

    @property
    def observed_mask(self) -> Tuple[bool, ...]:
        return tuple(value is not None for value in self.values)


def validate_schedule(
    stages: Tuple[ObjectiveStage, ...], objective_ids: Tuple[str, ...]
) -> None:
    if not stages:
        raise ValueError("Schedule must contain at least one stage")
    if not objective_ids or len(set(objective_ids)) != len(objective_ids):
        raise ValueError("Global objective schema must be nonempty and unique")
    if any(not isinstance(item, str) or not item for item in objective_ids):
        raise ValueError("Objective IDs must be nonempty strings")
    previous = set()
    for stage in stages:
        known = set(stage.known_ids)
        if not previous <= known <= set(objective_ids):
            raise ValueError("Known objectives must grow monotonically within the schema")
        if known != previous | set(stage.active_ids):
            raise ValueError("New objectives must first appear as observable rewards")
        if stage.known_ids != tuple(item for item in objective_ids if item in known):
            raise ValueError("Known objective order must follow the global schema")
        previous = known
