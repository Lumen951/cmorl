"""Per-request actor gradients, training-state memory and single-update counterfactuals.

All helpers work on one sampled Phase 2B training batch or on training states
kept in a seeded reservoir memory.  A request's share is the part of the
trainer's actor-loss gradient produced by rows whose preference equals that
request, divided by the whole batch, so the three shares add up to the gradient
the trainer stepped with.  Reference losses read training states only: no
evaluation panel, future preference or held-out reward enters any term.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import torch

from .mo_hopper_v2 import SHARED_TASKS, task_preference

REQUESTS = tuple(SHARED_TASKS)
LAYERS = {"hidden1": "net.0.", "hidden2": "net.2.", "output": "net.4."}
COUNTERFACTUALS = (
    "skip",
    "original",
    *(f"drop_{task}" for task in REQUESTS),
    *(f"drop_{task}_matched" for task in REQUESTS),
)


def request_masks(preference: torch.Tensor) -> dict[str, torch.Tensor]:
    """Boolean rows for each trained request; every row must match exactly one."""
    masks = {
        task: (preference == torch.as_tensor(task_preference(task))).all(dim=-1)
        for task in REQUESTS
    }
    total = sum(int(mask.sum()) for mask in masks.values())
    if total != preference.shape[0]:
        raise ValueError("every preference row must equal one trained request")
    return masks


def request_of(preference) -> str | None:
    """Trained request name for an exact preference vector, else ``None``."""
    values = np.asarray(preference, dtype=np.float32)
    for task in REQUESTS:
        if np.array_equal(values, np.asarray(task_preference(task), dtype=np.float32)):
            return task
    return None


def flatten(tensors: Iterable[torch.Tensor]) -> torch.Tensor:
    return torch.cat([tensor.reshape(-1).detach() for tensor in tensors])


def norm(tensors: Iterable[torch.Tensor]) -> float:
    return float(flatten(tensors).norm())


def inner(left: Sequence[torch.Tensor], right: Sequence[torch.Tensor]) -> float:
    if len(left) != len(right) or any(a.shape != b.shape for a, b in zip(left, right)):
        raise ValueError("mismatched tensors")
    return float(sum((a * b).sum() for a, b in zip(left, right)))


def cosine(left: Sequence[torch.Tensor], right: Sequence[torch.Tensor]) -> float:
    denominator = norm(left) * norm(right)
    if not denominator > 0:
        return float("nan")
    return inner(left, right) / denominator


def loss_gradients(actor, critic, obs: torch.Tensor, preference: torch.Tensor):
    """Per-request shares of the trainer's actor-loss gradient, and their sum."""
    masks = request_masks(preference)
    parameters = list(actor.parameters())
    value = (critic(obs, actor(obs, preference), preference) * preference).sum(dim=-1)
    size = value.shape[0]
    shares = {}
    for task in REQUESTS:
        selected = masks[task]
        if not bool(selected.any()):
            shares[task] = [torch.zeros_like(parameter) for parameter in parameters]
            continue
        shares[task] = list(
            torch.autograd.grad(-value[selected].sum() / size, parameters, retain_graph=True)
        )
    total = [sum(shares[task][index] for task in REQUESTS) for index in range(len(parameters))]
    return shares, total


def task_loss(critic, actor, obs: torch.Tensor, task: str) -> torch.Tensor:
    """Negative expected scalar value of one request on the given states."""
    preference = torch.as_tensor(task_preference(task)).expand(obs.shape[0], -1)
    value = (critic(obs, actor(obs, preference), preference) * preference).sum(dim=-1)
    return -value.mean()


def reference_gradients(actor, critic, states: dict[str, torch.Tensor]) -> dict[str, list]:
    parameters = list(actor.parameters())
    return {
        task: list(torch.autograd.grad(task_loss(critic, actor, obs, task), parameters))
        for task, obs in states.items()
    }


def average(gradients: Sequence[Sequence[torch.Tensor]]) -> list:
    if not gradients:
        raise ValueError("no gradients to average")
    return [sum(parts) / len(gradients) for parts in zip(*gradients)]


@torch.no_grad()
def losses(critic, actor, states: dict[str, torch.Tensor]) -> dict[str, float]:
    return {task: float(task_loss(critic, actor, obs, task)) for task, obs in states.items()}


def displacement(before: Sequence[torch.Tensor], after: Sequence[torch.Tensor], names):
    """L2 length of one parameter update, overall and per layer."""
    differences = [a.detach() - b.detach() for a, b in zip(after, before)]
    result = {"all": norm(differences)}
    for label, prefix in LAYERS.items():
        result[label] = norm([d for name, d in zip(names, differences) if name.startswith(prefix)])
    return result


def projected(reference: Sequence[torch.Tensor], gradient: Sequence[torch.Tensor]):
    """A-GEM projection of ``gradient`` onto the half-space allowed by ``reference``."""
    denominator = inner(reference, reference)
    if not denominator > 0:
        return list(gradient), 1.0
    dot = inner(gradient, reference)
    size = norm(gradient)
    if dot >= 0:
        return list(gradient), 1.0
    result = [g - (dot / denominator) * r for g, r in zip(gradient, reference)]
    return result, norm(result) / size if size > 0 else float("nan")


def adam_step(actor, gradients: Sequence[torch.Tensor], state: dict, clip_norm: float = 0.0) -> None:
    """Apply one Adam step with the given gradients and pre-step optimizer state."""
    parameters = list(actor.parameters())
    for parameter, gradient in zip(parameters, gradients):
        parameter.grad = gradient.detach().clone()
    if clip_norm and clip_norm > 0:
        torch.nn.utils.clip_grad_norm_(parameters, clip_norm)
    optimizer = torch.optim.Adam(parameters, lr=float(state["param_groups"][0]["lr"]))
    optimizer.load_state_dict(state)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def counterfactual(actor, critic, obs: torch.Tensor, preference: torch.Tensor, state: dict,
                   *, drop: str | None = None, clip_norm: float = 0.0) -> None:
    """One Adam step from the actor's current parameters, dropping one request's share."""
    shares, total = loss_gradients(actor, critic, obs, preference)
    if drop is None:
        chosen = total
    else:
        if drop not in REQUESTS:
            raise ValueError(f"unknown request: {drop}")
        chosen = [sum(shares[task][index] for task in REQUESTS if task != drop)
                  for index in range(len(total))]
    adam_step(actor, chosen, state, clip_norm)


def rescaled(before: Sequence[torch.Tensor], after: Sequence[torch.Tensor], target: float):
    """Rescale one displacement to ``target`` L2 length."""
    delta = [a.detach() - b.detach() for a, b in zip(before, after)]
    length = norm(delta)
    if length == 0 or not target > 0:
        return None, 0.0
    factor = target / length
    return [b.detach() + factor * d for b, d in zip(before, delta)], factor


def assign(actor, tensors: Sequence[torch.Tensor]) -> None:
    with torch.no_grad():
        for parameter, value in zip(actor.parameters(), tensors):
            parameter.copy_(value)


@dataclass
class Reservoir:
    """Uniform sample of a stream; slots fill once and are then replaced."""

    size: int
    obs_dim: int
    seed: int
    values: np.ndarray = field(init=False)
    ids: np.ndarray = field(init=False)
    seen: int = field(default=0, init=False)
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        if self.size < 1 or self.obs_dim < 1:
            raise ValueError("reservoir needs a positive size and width")
        self.values = np.zeros((self.size, self.obs_dim), dtype=np.float32)
        self.ids = np.full(self.size, -1, dtype=np.int64)
        self.rng = np.random.default_rng(self.seed)

    @property
    def available(self) -> int:
        return min(self.seen, self.size)

    def add(self, observation, transfer_id: int | None = None) -> None:
        values = np.asarray(observation, dtype=np.float32)
        if values.shape != (self.obs_dim,):
            raise ValueError("observation width does not match the reservoir")
        self.seen += 1
        if self.seen <= self.size:
            index = self.seen - 1
        else:
            index = int(self.rng.integers(0, self.seen))
            if index >= self.size:
                return
        self.values[index] = values
        self.ids[index] = self.seen - 1 if transfer_id is None else int(transfer_id)

    def sample(self, count: int, rng: np.random.Generator) -> torch.Tensor:
        if self.available == 0:
            raise ValueError("reservoir is empty")
        index = rng.choice(self.available, size=min(count, self.available), replace=False)
        return torch.from_numpy(self.values[index].copy())


class StateMemory:
    """Per-request training states with disjoint reference and verification parts.

    One reservoir slot holds one state.  The first ``split`` slots serve as
    reference states and the rest as verification states, so the two samples
    never share a state.
    """

    def __init__(self, tasks: Sequence[str], obs_dim: int, per_task: int, seed: int,
                 reference_fraction: float = 0.75) -> None:
        if not tasks or per_task < 8 or not 0.0 < reference_fraction < 1.0:
            raise ValueError("invalid memory layout")
        self.tasks = tuple(tasks)
        self.split = int(round(per_task * reference_fraction))
        self.slots = {
            task: Reservoir(per_task, obs_dim, seed + index)
            for index, task in enumerate(self.tasks)
        }

    def add(self, task: str, observation, transfer_id: int | None = None) -> None:
        if task not in self.slots:
            raise ValueError(f"unknown request: {task}")
        self.slots[task].add(observation, transfer_id)

    def _values(self, task: str, start: int, stop: int, count: int,
                rng: np.random.Generator,
                exclude_ids: Iterable[int] | None = None) -> torch.Tensor:
        reservoir = self.slots[task]
        available = reservoir.available
        start = min(start, available)
        stop = min(stop, available)
        if start >= stop:
            raise ValueError(f"no memory states for {task}")
        index = np.arange(start, stop)
        if exclude_ids is not None:
            excluded = np.asarray(list(exclude_ids), dtype=np.int64)
            if excluded.size:
                index = index[~np.isin(reservoir.ids[index], excluded)]
        if index.size == 0:
            raise ValueError(f"no memory states remain for {task}")
        chosen = rng.choice(index, size=min(count, index.size), replace=False)
        return torch.from_numpy(reservoir.values[chosen].copy())

    def sample(self, task: str, count: int, rng: np.random.Generator,
               exclude_ids: Iterable[int] | None = None) -> torch.Tensor:
        return self._values(task, 0, self.split, count, rng, exclude_ids)

    def sample_verify(self, task: str, count: int, rng: np.random.Generator,
                      exclude_ids: Iterable[int] | None = None) -> torch.Tensor:
        return self._values(task, self.split, self.slots[task].size, count, rng, exclude_ids)

    def counts(self) -> dict[str, dict[str, int]]:
        result = {}
        for task in self.tasks:
            available = self.slots[task].available
            start = min(self.split, available)
            result[task] = {"reference": start, "verify": available - start,
                            "seen": self.slots[task].seen}
        return result


def branches(scratch, before: Sequence[torch.Tensor], after: Sequence[torch.Tensor],
             shares: dict[str, Sequence[torch.Tensor]], total: Sequence[torch.Tensor],
             state: dict, clip_norm: float = 0.0):
    """Eight named single-update counterfactuals from saved pre-update tensors.

    ``scratch`` is an actor with the same parameter order; it is overwritten for
    each candidate.  ``state`` is the pre-step optimizer state and is used only
    through deep copies, so the caller's state stays unchanged.
    """
    length = norm([a - b for a, b in zip(after, before)])
    result: dict[str, list | None] = {
        "skip": [t.detach().clone() for t in before],
        "original": [t.detach().clone() for t in after],
    }
    factors = {"skip": 0.0, "original": 1.0}
    for task in REQUESTS:
        gradient = [t - s for t, s in zip(total, shares[task])]
        assign(scratch, before)
        adam_step(scratch, gradient, deepcopy(state), clip_norm)
        moved = [parameter.detach().clone() for parameter in scratch.parameters()]
        result[f"drop_{task}"] = moved
        factors[f"drop_{task}"] = 1.0
        matched, factor = rescaled(before, moved, length)
        factors[f"drop_{task}_matched"] = factor
        result[f"drop_{task}_matched"] = (
            None if matched is None else [t.detach().clone() for t in matched]
        )
    return result, factors


def positions(values: Iterable[int], steps: int, audit_from: int) -> list[int]:
    """Sorted, deduplicated audit positions that lie inside the recorded window."""
    unique = sorted({int(value) for value in values})
    if not unique:
        raise ValueError("at least one audit position is required")
    if unique[0] < audit_from or unique[-1] > steps:
        raise ValueError("audit positions must lie inside the recorded window")
    return unique
