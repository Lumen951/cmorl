"""Exact evaluation on the diagnostic tree; never supplies training rewards."""

from math import isfinite
from typing import Callable, Sequence, Tuple

from .envs import TreeDefinition

Preference = Tuple[float, ...]
Policy = Callable[[int, Preference], int]


def validate_preference(weights: Sequence[float], dimension: int) -> None:
    if len(weights) != dimension or any(not isfinite(w) or w < 0 for w in weights):
        raise ValueError("Preference must be a finite nonnegative vector in schema order")
    if abs(sum(weights) - 1.0) > 1e-9:
        raise ValueError("Preference weights must sum to one")


def utility(reward: Sequence[float], weights: Sequence[float]) -> float:
    validate_preference(weights, len(reward))
    if not all(map(isfinite, reward)):
        raise ValueError("Evaluation reward must be finite")
    return sum(r * w for r, w in zip(reward, weights))


def leaf_return(definition: TreeDefinition, leaf: int, gamma: float = 1.0) -> Tuple[float, ...]:
    if not isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError("Discount must lie in [0, 1]")
    if type(leaf) is not int or not 0 <= leaf < len(definition.leaf_rewards):
        raise ValueError("Invalid leaf index")
    # The first transition has exponent zero; reward occurs at transition depth.
    return tuple(value * gamma ** (definition.depth - 1) for value in definition.leaf_rewards[leaf])


def oracle_leaf(definition: TreeDefinition, weights: Preference, gamma: float = 1.0) -> int:
    validate_preference(weights, len(definition.objective_ids))
    # Equal utility is resolved toward the smallest leaf index.
    return max(
        range(len(definition.leaf_rewards)),
        key=lambda leaf: utility(leaf_return(definition, leaf, gamma), weights),
    )


def policy_leaf(definition: TreeDefinition, policy: Policy, weights: Preference) -> int:
    validate_preference(weights, len(definition.objective_ids))
    node = 0
    for _ in range(definition.depth):
        action = policy(node, weights)
        if type(action) is not int or action not in (0, 1):
            raise ValueError("Policy must return integer 0 or 1")
        node = 2 * node + 1 + action
    return node - (2 ** definition.depth - 1)


def evaluate(definition: TreeDefinition, policy: Policy, weights: Preference, gamma: float = 1.0) -> dict:
    chosen = policy_leaf(definition, policy, weights)
    best = oracle_leaf(definition, weights, gamma)
    vector = leaf_return(definition, chosen, gamma)
    score = utility(vector, weights)
    best_score = utility(leaf_return(definition, best, gamma), weights)
    return {
        "preference": list(weights),
        "leaf": chosen,
        "return_vector": list(vector),
        "utility": score,
        "oracle_utility": best_score,
        "utility_regret": best_score - score,
    }


def preference_grid(dimension: int, known_indices: Tuple[int, ...], resolution: int = 4) -> Tuple[Preference, ...]:
    """A simplex lattice over encountered objectives, zero on future objectives."""
    if type(dimension) is not int or dimension < 1:
        raise ValueError("Dimension must be positive")
    if type(resolution) is not int or resolution < 1:
        raise ValueError("Resolution must be a positive integer")
    if not known_indices or len(set(known_indices)) != len(known_indices):
        raise ValueError("Known indices must be nonempty and unique")
    if any(type(index) is not int or not 0 <= index < dimension for index in known_indices):
        raise ValueError("Known index outside objective schema")

    def compositions(total: int, count: int):
        if count == 1:
            yield (total,)
        else:
            for value in range(total + 1):
                for rest in compositions(total - value, count - 1):
                    yield (value,) + rest

    result = []
    for parts in compositions(resolution, len(known_indices)):
        weights = [0.0] * dimension
        for index, part in zip(known_indices, parts):
            weights[index] = part / resolution
        result.append(tuple(weights))
    return tuple(result)
