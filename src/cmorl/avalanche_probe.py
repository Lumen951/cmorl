"""Avalanche continual reward regression on fixed diagnostic-tree transitions.

This fits observed reward components, not a policy or Bellman target. Evaluation
reuses the finite transition set to measure fitting/retention, not generalization.
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

from .envs import DEFAULT_SCHEDULE, MaskedTree, TreeDefinition


def build_benchmark():
    """Create separate fixed masked-reward views with Avalanche's generic API."""
    import torch
    from avalanche.benchmarks.scenarios.dataset_scenario import benchmark_from_datasets
    from avalanche.benchmarks.utils import AvalancheDataset, DataAttribute
    from torch.utils.data import TensorDataset

    definition = TreeDefinition()
    internal_nodes = 2 ** definition.depth - 1
    datasets = []
    for stage in DEFAULT_SCHEDULE:
        inputs, targets = [], []
        # Enumerate every state/action exactly once by following its root path.
        for node in range(internal_nodes):
            path = bin(node + 1)[3:]
            for action in (0, 1):
                env = MaskedTree(definition, stage)
                env.reset()
                for bit in path:
                    env.step(int(bit))
                step = env.step(action)
                x = [0.0] * (internal_nodes + 2)
                x[node] = 1.0
                x[internal_nodes + action] = 1.0
                values = [value if value is not None else 0.0 for value in step.reward.values]
                mask = [float(observed) for observed in step.reward.observed_mask]
                inputs.append(x)
                # The zero placeholders MUST be interpreted together with the mask.
                targets.append(values + mask)
        dataset = AvalancheDataset(
            TensorDataset(torch.tensor(inputs), torch.tensor(targets)),
            data_attributes=[DataAttribute(
                [0] * len(inputs), "targets_task_labels", use_in_getitem=True
            )],
        )
        datasets.append(dataset)
    # Same state/action set, different reward visibility. No held-out-data claim.
    return benchmark_from_datasets(train=datasets, test=datasets)


def masked_reward_mse(prediction, packed_target):
    """Masked regression loss; unavailable labels have exactly zero gradient."""
    dimension = prediction.shape[-1]
    if packed_target.shape[-1] != 2 * dimension:
        raise ValueError("Packed target must contain reward values followed by mask")
    values, mask = packed_target.split(dimension, dim=-1)
    observed = mask.bool()
    if not observed.any():
        raise ValueError("Reward batch contains no observed labels")
    return (prediction[observed] - values[observed]).square().mean()


def run(seed: int = 0, epochs: int = 5) -> dict:
    import torch
    from avalanche.evaluation.metrics import loss_metrics
    from avalanche.training.plugins import EvaluationPlugin
    from avalanche.training.supervised import Naive

    if epochs < 1:
        raise ValueError("Epoch count must be positive")
    torch.manual_seed(seed)
    benchmark = build_benchmark()
    definition = TreeDefinition()
    model = torch.nn.Sequential(
        torch.nn.Linear(2 ** definition.depth - 1 + 2, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, len(definition.objective_ids)),
    )
    evaluator = EvaluationPlugin(
        loss_metrics(experience=True), loggers=[], strict_checks=False
    )
    strategy = Naive(
        model=model,
        optimizer=torch.optim.Adam(model.parameters(), lr=0.01),
        criterion=masked_reward_mse,
        train_mb_size=14,
        train_epochs=epochs,
        eval_mb_size=14,
        evaluator=evaluator,
        device="cpu",
        eval_every=-1,
    )
    rows = []
    for index, experience in enumerate(benchmark.train_stream):
        strategy.train(experience, num_workers=0)
        # Future views are excluded. Only already encountered experiences evaluated.
        results = strategy.eval(benchmark.test_stream[: index + 1], num_workers=0)
        rows.append({
            "stage": DEFAULT_SCHEDULE[index].name,
            "seen_experiences": index + 1,
            "metrics": {name: float(value) for name, value in results.items()},
        })
    return {
        "purpose": "avalanche_masked_reward_regression_no_rl",
        "seed": seed,
        "epochs_per_experience": epochs,
        "device": "cpu",
        "versions": {package: version(package) for package in ("avalanche-lib", "torch", "numpy")},
        "objective_ids": list(definition.objective_ids),
        "stages": [
            {"name": stage.name, "active_ids": list(stage.active_ids), "known_ids": list(stage.known_ids)}
            for stage in DEFAULT_SCHEDULE
        ],
        "samples_per_experience": 14,
        "evaluation": "same_fixed_transition_set_seen_reward_views_only",
        "results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("Output exists; choose a new path")
    text = json.dumps(run(args.seed, args.epochs), indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(text)
        print("Saved Avalanche reward-regression probe to {} (no RL).".format(args.output))


if __name__ == "__main__":
    main()
