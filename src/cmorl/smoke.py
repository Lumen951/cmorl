"""Validate contracts and exact evaluation. No learning takes place here."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from .contracts import validate_schedule
from .envs import DEFAULT_SCHEDULE, MaskedTree, TreeDefinition
from .evaluation import evaluate, preference_grid


def run(seed: int) -> dict:
    definition = TreeDefinition()
    validate_schedule(DEFAULT_SCHEDULE, definition.objective_ids)
    config = {
        "environment": "diagnostic_binary_tree_v1",
        "objective_ids": list(definition.objective_ids),
        "leaf_rewards": [list(reward) for reward in definition.leaf_rewards],
        "gamma": 1.0,
        "preference_resolution": 4,
        "stages": [
            {"name": stage.name, "known_ids": list(stage.known_ids), "active_ids": list(stage.active_ids)}
            for stage in DEFAULT_SCHEDULE
        ],
    }
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    rng = random.Random(seed)
    # This is a random fixed action table, not a learned or preference-aware agent.
    actions = tuple(rng.randrange(2) for _ in range(2 ** definition.depth - 1))
    env = MaskedTree(definition, DEFAULT_SCHEDULE[0])
    stages = []
    for stage in DEFAULT_SCHEDULE:
        env.set_stage(stage)
        observation = env.reset()
        transitions = []
        while True:
            action = actions[observation]
            step = env.step(action)
            transitions.append({
                "observation": observation,
                "action": action,
                "next_observation": step.observation,
                "reward_values": list(step.reward.values),
                "observed_mask": list(step.reward.observed_mask),
                "terminated": step.terminated,
                "truncated": step.truncated,
            })
            observation = step.observation
            if step.terminated:
                break
        known = tuple(definition.objective_ids.index(name) for name in stage.known_ids)
        rows = [evaluate(definition, lambda node, weights: actions[node], weights)
                for weights in preference_grid(len(definition.objective_ids), known)]
        stages.append({"name": stage.name, "transitions": transitions, "evaluation": rows})
    return {
        "schema_version": 1,
        "purpose": "contract_smoke_no_training",
        "seed": seed,
        "config_sha256": hashlib.sha256(encoded).hexdigest(),
        "config": config,
        "action_table": list(actions),
        "stages": stages,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(run(args.seed), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Preserve previous results; choose a new path for another invocation.
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(text)
        print("Saved contract smoke output to {} (no training).".format(args.output))


if __name__ == "__main__":
    main()
