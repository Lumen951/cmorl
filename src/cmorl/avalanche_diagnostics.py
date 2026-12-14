"""Bounded FTN fitting branches and evaluation organized by Avalanche.

Fitting labels are synthetic, independent of the live Q and of FTN rewards.
Policy evaluation is a separate, explicitly privileged, evaluation-only API.
Neither API writes a checkpoint or changes the live agent.
"""

from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from .devices import isolated_rng
from .diagnostics import MAX_FITTING_UPDATES, representation_metrics
from .ftn import node_coordinate
from .networks import FTNVectorQ


MAX_SAMPLES = 127 * 2 * 5
MAX_UPDATES = MAX_FITTING_UPDATES
POLICY_BATCH_SIZE = 32


@contextmanager
def _diagnostic_rng(seed):
    # Avalanche loaders use the default CPU generator. No accelerator operations
    # or global torch.manual_seed: unused accelerator streams must stay untouched.
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with isolated_rng("cpu", seed):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _digest(value):
    digest = sha256()

    def add(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                add(key)
                add(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(str(len(item)).encode())
            for part in item:
                add(part)
        else:
            digest.update(json.dumps(item, allow_nan=False).encode())
        digest.update(b"\0")

    add(value)
    return digest.hexdigest()


def _finite(value):
    value = float(value)
    if not isfinite(value):
        raise ArithmeticError("Diagnostic produced a nonfinite loss or metric")
    return value


def _check_q(agent):
    if not isinstance(agent.q, FTNVectorQ):
        raise TypeError("Diagnostic requires an FTNVectorQ agent")
    if len(agent.q.objective_ids) < 2 or len(agent.q.heads) != len(agent.q.objective_ids):
        raise ValueError("Diagnostic requires at least two known objective heads")
    if next(agent.q.parameters()).dtype not in (torch.float32, torch.float64):
        raise ValueError("CPU diagnostic supports float32 or float64 Q parameters")


def _dataset(inputs, targets):
    from avalanche.benchmarks.utils import AvalancheDataset, DataAttribute

    return AvalancheDataset(
        TensorDataset(inputs, targets),
        data_attributes=[DataAttribute([0] * len(inputs), "targets_task_labels",
                                       use_in_getitem=True)],
    )


def _fitting_panel(seed, samples, known_count, dtype):
    """Unique finite (node, action, two-weight preference) rows, never rewards."""
    rows = [(node, action, quarter) for node in range(127)
            for action in (0, 1) for quarter in range(5)]
    random.Random(seed).shuffle(rows)
    rows = rows[:samples]
    states = torch.tensor([node_coordinate(node) for node, _, _ in rows], dtype=torch.float32)
    actions = F.one_hot(torch.tensor([action for _, action, _ in rows]), 2).float()
    preferences = torch.tensor([[quarter / 4, 1 - quarter / 4]
                                for _, _, quarter in rows], dtype=torch.float32)
    # A fixed random nonlinear teacher sees normalized coordinates and only the
    # first two preferences, so head expansion cannot change its inputs/outputs.
    normalized = states.clone()
    normalized[:, 0] /= 6
    normalized[:, 1] /= (2 ** states[:, 0] - 1).clamp_min(1)
    teacher_inputs = torch.cat((normalized, actions, preferences), dim=1)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    teacher = [torch.randn(shape, generator=generator, dtype=torch.float32) / 3
               for shape in ((6, 16), (16,), (16, 2), (2,))]
    targets = torch.tanh(teacher_inputs @ teacher[0] + teacher[1]) @ teacher[2] + teacher[3]
    base_inputs = torch.cat((states, actions, preferences), dim=1)
    inputs = torch.cat((base_inputs, torch.zeros(samples, known_count - 2, dtype=torch.float32)), dim=1)
    return inputs.to(dtype), targets.to(dtype), {
        "teacher_sha256": _digest(teacher),
        "panel_sha256": _digest((base_inputs, targets)),
        "unique_rows": len(rows),
        "finite_panel_size": MAX_SAMPLES,
        "preference_grid": [0.0, 0.25, 0.5, 0.75, 1.0],
        "target_source": "independent_random_tanh_teacher",
        "privileged_rewards": False,
    }


class _FittingQ(nn.Module):
    def __init__(self, q, reference_inputs=None):
        super().__init__()
        self.q = q
        self.reference_inputs = reference_inputs
        if reference_inputs is not None:
            with torch.no_grad():
                self.offset = self._predict(reference_inputs).clone()

    def _predict(self, inputs):
        return self.q(inputs[:, :2], inputs[:, 2:4], inputs[:, 4:])[:, :2]

    def forward(self, inputs):
        prediction = self._predict(inputs)
        if self.reference_inputs is None:
            return prediction
        # Only valid for the fixed, unshuffled, full-batch diagnostic.
        if not torch.equal(inputs, self.reference_inputs):
            raise ValueError('Prediction offsets require the original ordered panel')
        return prediction - self.offset


def _cpu_pair(q, optimizer):
    # Copy together: separate deepcopy calls would leave Adam attached to an
    # entirely different set of parameters, silently invalidating this branch.
    q, optimizer = deepcopy((q, optimizer))
    q.cpu()
    q.shared.activations = ()
    q.requires_grad_(True)
    for parameter in q.parameters():
        parameter.grad = None
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.cpu()
    for group in optimizer.param_groups:
        # Keep Adam mathematics/hyperparameters, using its portable CPU kernel.
        group.update(capturable=False, fused=False, foreach=False, differentiable=False)
        if isinstance(group["lr"], torch.Tensor):
            group["lr"] = group["lr"].cpu()
    expected = {id(parameter) for parameter in q.parameters()}
    actual = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Q optimizer must contain every Q parameter exactly once")
    return q, optimizer


def _new_adam(q, template_q, template_optimizer):
    names = {id(parameter): name for name, parameter in template_q.named_parameters()}
    parameters = dict(q.named_parameters())
    groups = [{**group, "params": [parameters[names[id(parameter)]]
                                   for parameter in group["params"]]}
              for group in template_optimizer.param_groups]
    return torch.optim.Adam(groups)


def _steps(q, optimizer):
    values = {name: int(optimizer.state.get(parameter, {}).get("step", 0))
              for name, parameter in q.named_parameters()}
    return {"min": min(values.values()), "max": max(values.values()),
            "per_parameter": values}


@torch.no_grad()
def _mse(model, inputs, targets):
    return _finite(F.mse_loss(model(inputs), targets))


def _metric(metrics, prefix, experience):
    found = [value for name, value in metrics.items()
             if name.startswith(prefix + "/") and name.endswith(f"/Exp{experience:03d}")]
    if len(found) != 1:
        raise RuntimeError(f"Expected one Avalanche {prefix} metric for experience {experience}")
    return _finite(found[0])


def _fit_branch(q, optimizer, benchmark, inputs, targets, updates, *, residual=False):
    from avalanche.evaluation.metrics import loss_metrics
    from avalanche.training.plugins import EvaluationPlugin, SupervisedPlugin
    from avalanche.training.supervised import Naive

    model = _FittingQ(q, inputs if residual else None)
    optimizer_digest = _digest(optimizer.state_dict())
    initial_steps = _steps(q, optimizer)
    initial_weights = _digest(q.state_dict())
    initial_loss = _mse(model, inputs, targets)

    class Trace(SupervisedPlugin):
        def __init__(self):
            super().__init__()
            self.pre_losses = []
            self.adapted_steps = None

        def before_training_exp(self, strategy, **kwargs):
            if _digest(strategy.optimizer.state_dict()) != optimizer_digest:
                raise RuntimeError("Avalanche adaptation changed the copied Adam state")
            self.adapted_steps = _steps(q, strategy.optimizer)

        def after_training_iteration(self, strategy, **kwargs):
            if len(strategy.mb_y) != len(targets) or torch.count_nonzero(strategy.mb_task_id):
                raise RuntimeError("Fitting requires one complete batch with task label zero")
            self.pre_losses.append(_finite(strategy.loss.item()))

    trace = Trace()
    strategy = Naive(
        model=model, optimizer=optimizer, criterion=nn.MSELoss(reduction="mean"),
        train_mb_size=len(inputs), train_epochs=updates, eval_mb_size=len(inputs),
        plugins=[trace], evaluator=EvaluationPlugin(loss_metrics(experience=True), loggers=[]),
        device="cpu", eval_every=-1,
    )
    # Avalanche 0.6 resets state on first adaptation if this mapping is None.
    # Seed the mapping, then exercise normal adaptation and verify its result
    # in before_training_exp, before the first gradient or optimizer step.
    strategy.optimized_param_id = dict(model.named_parameters())
    strategy.train(benchmark.train_stream[0], eval_streams=[], num_workers=0,
                   shuffle=False, drop_last=False, pin_memory=False)
    if len(trace.pre_losses) != updates or strategy.clock.train_iterations != updates:
        raise RuntimeError("Avalanche did not execute the exact requested update budget")
    final_loss = _mse(model, inputs, targets)
    # Deterministic FTNVectorQ, identical full batch each iteration. The next
    # pre-update loss is the preceding post-update loss, saving one forward.
    post_losses = trace.pre_losses[1:] + [final_loss]
    metrics = {name: _finite(value) for name, value in strategy.eval(
        benchmark.test_stream, num_workers=0, shuffle=False, pin_memory=False).items()}
    evaluation_loss = _metric(metrics, "Loss_Exp", 0)
    agreement = abs(evaluation_loss - final_loss)
    if agreement > 1e-7 + 1e-6 * abs(final_loss):
        raise RuntimeError("Avalanche evaluation loss disagrees with direct mean squared error")
    curve = [initial_loss] + post_losses
    auc = sum((left + right) / 2 for left, right in zip(curve, curve[1:]))
    return {
        "initial_weights_sha256": initial_weights,
        "initial_optimizer_sha256": optimizer_digest,
        "optimizer_state_preserved_after_adaptation": trace.adapted_steps is not None,
        "optimizer_steps": {"initial": initial_steps, "after_adaptation": trace.adapted_steps,
                            "final": _steps(q, optimizer)},
        "initial_loss": initial_loss, "pre_update_losses": trace.pre_losses,
        "per_update_loss": post_losses, "final_loss": final_loss,
        "loss_auc": auc, "time_average_loss": auc / updates,
        "updates": len(post_losses), "samples_processed": len(inputs) * updates,
        "avalanche_metrics": metrics, "avalanche_evaluation_loss": evaluation_loss,
        "direct_mse": final_loss, "evaluation_absolute_difference": agreement,
        "evaluation_agrees": True,
    }


def _keep_first_pair(q, optimizer):
    """Trim only the diagnostic copy, including Adam state for discarded heads."""
    q.heads = q.heads[:2]
    q.objective_ids = q.objective_ids[:2]
    kept = set(q.parameters())
    for group in optimizer.param_groups:
        group["params"] = [p for p in group["params"] if p in kept]
    optimizer.param_groups[:] = [g for g in optimizer.param_groups if g["params"]]
    for parameter in list(optimizer.state):
        if parameter not in kept:
            del optimizer.state[parameter]


def run_fitting_probe(agent, *, seed=0, samples=64, updates=20,
                      boundary_plasticity=False, fresh_cache=None) -> dict:
    """Fit isolated CPU branches to N fixed synthetic two-output targets.

    Bounds: 1 <= samples <= 1270; 1 <= updates <= 2000 per branch. Every
    full-batch epoch is exactly one Adam update. Loss curves include post-update
    MSE; AUC uses trapezoids at update indices 0..updates, not wall-clock time.
    Evaluation reuses the fitting panel and makes no generalization claim.
    """
    _check_q(agent)
    if type(seed) is not int or not 0 <= seed < 2 ** 63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    for name, value, limit in (("samples", samples, MAX_SAMPLES), ("updates", updates, MAX_UPDATES)):
        if type(value) is not int or not 1 <= value <= limit:
            raise ValueError(f"{name} must be an integer in [1, {limit}]")
    if type(agent.q_optimizer) is not torch.optim.Adam:
        raise TypeError("Fitting diagnostic requires the original Adam optimizer")
    with _diagnostic_rng(seed):
        from avalanche.benchmarks.scenarios.dataset_scenario import benchmark_from_datasets

        q, original_optimizer = _cpu_pair(agent.q, agent.q_optimizer)
        if _digest(original_optimizer.state_dict()["state"]) != _digest(agent.q_optimizer.state_dict()["state"]):
            raise RuntimeError("CPU copy changed original Adam moments or step counters")
        if boundary_plasticity:
            _keep_first_pair(q, original_optimizer)
        dtype = next(q.parameters()).dtype
        inputs, targets, panel = _fitting_panel(seed, samples, len(q.heads), dtype)
        dataset = _dataset(inputs, targets)
        benchmark = benchmark_from_datasets(train=[dataset], test=[dataset])
        # All branches share both the panel and teacher, including the two old
        # branches' exact initial parameters and Adam group hyperparameters.
        old_q = deepcopy(q)
        new_optimizer = _new_adam(old_q, q, original_optimizer)
        width = q.shared.layers[0].out_features
        embedding_size = q.preference_encoder.hidden_size
        with isolated_rng("cpu", seed + 1):
            fresh_q = FTNVectorQ(width, embedding_size).to(dtype=dtype)
            fresh_q.add_objectives(q.objective_ids)
        if {name: tuple(value.shape) for name, value in fresh_q.state_dict().items()} != {
                name: tuple(value.shape) for name, value in q.state_dict().items()}:
            raise ValueError("Fresh branch must have the same FTNVectorQ architecture")
        fresh_optimizer = _new_adam(fresh_q, q, original_optimizer)
        jobs = [
            ("old_weights_original_adam", q, original_optimizer),
            ("old_weights_new_adam", old_q, new_optimizer),
            ("fresh_weights_new_adam", fresh_q, fresh_optimizer),
        ]
        extra = {}
        if boundary_plasticity:
            zero_q = deepcopy(q)
            with torch.no_grad():
                for parameter in zero_q.heads.parameters():
                    parameter.zero_()
                _FittingQ(q)(inputs)
            extra = {"online_objective_ids": list(agent.q.objective_ids),
                     "representation": representation_metrics(q.shared)}
            jobs.append(("zero_heads_new_adam", zero_q, _new_adam(zero_q, q, original_optimizer)))
        branches, reused = {}, []
        for name, branch_q, optimizer in jobs:
            cacheable = boundary_plasticity and fresh_cache is not None and name == "fresh_weights_new_adam"
            if cacheable:
                key = _digest((inputs, targets, updates, branch_q.state_dict(), optimizer.state_dict()))
                if key in fresh_cache:
                    branches[name] = deepcopy(fresh_cache[key])
                    reused.append(name)
                    continue
            branches[name] = _fit_branch(branch_q, optimizer, benchmark, inputs, targets, updates)
            if cacheable:
                fresh_cache[key] = deepcopy(branches[name])
        return {
            "schema_version": 2 if boundary_plasticity else 1, **extra,
            "purpose": "avalanche_fixed_synthetic_ftn_fitting_no_rl",
            "training_engine": "avalanche.Naive", "device": "cpu", "seed": seed,
            "samples": samples, "updates_per_branch": updates, "reused_branches": reused,
            "total_updates": (len(jobs) - len(reused)) * updates,
            "task_label": 0, "target_objective_ids": list(q.objective_ids[:2]),
            "target_dimension": 2, "known_objective_ids": list(q.objective_ids),
            "input_length": inputs.shape[1], "preference_sequence_length": len(q.heads),
            "parameter_count": sum(parameter.numel() for parameter in q.parameters()),
            "width": width, "embedding_size": embedding_size,
            "panel": panel, "branches": branches,
            "loss_definition": "mean_squared_error_over_N_times_two_scalars",
            "auc_definition": "trapezoidal_loss_integral_over_update_indices_0_through_M",
            "optimizer_kernel": "cpu_nonfused_noncapturable_foreach_false",
            "versions": {package: version(package) for package in ("avalanche-lib", "torch", "numpy")},
            "limitations": [
                "same_finite_panel_for_fitting_and_evaluation_no_held_out_generalization",
                "synthetic_teacher_not_FTN_rewards_or_Bellman_targets",
                *(["probe_uses_first_pair_only_online_task_sequence_changes_with_age",
                   "zero_heads_control_also_resets_adam_and_blocks_first_trunk_gradient"]
                  if boundary_plasticity else [
                      "only_first_two_known_outputs_are_supervised_other_preferences_zero_padded",
                      "architecture_and_GRU_input_length_changes_confound_cross_phase_age_inference"]),
                "bounded_single_seed_diagnostic_does_not_establish_plasticity_loss",
            ],
        }


class _PolicyUtility(nn.Module):
    """Frozen copied policy; full FTN rewards exist only in this evaluator."""

    def __init__(self, q, definition, gamma):
        super().__init__()
        self.q = q.cpu().requires_grad_(False).eval()
        self.q.shared.activations = ()
        self.register_buffer("returns", torch.tensor(definition.leaf_rewards, dtype=torch.float64)
                             * gamma ** (definition.depth - 1))
        self.depth = definition.depth

    def forward(self, weights):
        count, known = len(weights), len(self.q.heads)
        dtype = next(self.q.parameters()).dtype
        preferences = weights[:, :known].to(dtype)
        nodes = torch.zeros(count, dtype=torch.long)
        actions = F.one_hot(torch.tensor([0, 1] * count), 2).to(dtype)
        for _ in range(self.depth):
            states = torch.tensor([node_coordinate(node) for node in nodes.tolist()], dtype=dtype)
            values = self.q(states.repeat_interleave(2, dim=0), actions,
                            preferences.repeat_interleave(2, dim=0)).reshape(count, 2, known)
            choices = (values * preferences.unsqueeze(1)).sum(-1).argmax(-1)
            nodes = 2 * nodes + 1 + choices
        leaves = nodes - (2 ** self.depth - 1)
        return (self.returns[leaves] * weights).sum(-1, keepdim=True)


def evaluate_policy(agent, definition, groups: dict) -> dict:
    """Evaluate fixed full-schema preference groups through real Avalanche eval.

    This explicitly privileged evaluation computes exact oracle regret on a
    depth-seven FTN tree. Future objective weights must be zero. No training or
    optimizer step is performed. Empty groups return undefined means and count 0.
    """
    from .evaluation import validate_preference

    _check_q(agent)
    if definition.depth != 7:
        raise ValueError("Policy evaluation requires a depth-seven FTN definition")
    known = len(agent.q.heads)
    if tuple(agent.q.objective_ids) != tuple(definition.objective_ids[:known]):
        raise ValueError("Q objectives must be a known prefix of the evaluation schema")
    gamma = agent.config.evaluation_gamma
    if not isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError("Evaluation discount must lie in [0, 1]")
    for name, weights_list in groups.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Preference group names must be nonempty strings")
        for weights in weights_list:
            validate_preference(weights, len(definition.objective_ids))
            if any(weights[known:]):
                raise ValueError("Future objectives cannot receive policy preference weight")
    with _diagnostic_rng(0):
        from avalanche.benchmarks.scenarios.dataset_scenario import benchmark_from_datasets
        from avalanche.evaluation import GenericPluginMetric
        from avalanche.evaluation.metrics import loss_metrics
        from avalanche.evaluation.metrics.mean import Mean
        from avalanche.training.plugins import EvaluationPlugin
        from avalanche.training.supervised import Naive

        class PolicyMean(GenericPluginMetric):
            def __init__(self, regret):
                super().__init__(Mean(), reset_at="experience", emit_at="experience", mode="eval")
                self.regret = regret

            def __str__(self):
                return "Regret_Exp" if self.regret else "Utility_Exp"

            def update(self, strategy):
                values = strategy.mb_y - strategy.mb_output if self.regret else strategy.mb_output
                # Weight by samples, including an unequal final minibatch.
                self._metric.update(_finite(values.mean()), weight=len(values))

        model = _PolicyUtility(deepcopy(agent.q), definition, gamma)
        datasets, names = [], []
        results, metrics = {}, {}
        for name, weights_list in groups.items():
            if not weights_list:
                results[name] = {"count": 0, "mean_regret": None, "mean_utility": None,
                                 "avalanche_metrics": {}}
                continue
            weights = torch.tensor(weights_list, dtype=torch.float64)
            oracle = (weights @ model.returns.T).max(-1, keepdim=True).values
            datasets.append(_dataset(weights, oracle))
            names.append(name)
        if datasets:
            benchmark = benchmark_from_datasets(test=datasets)
            strategy = Naive(
                model=model, optimizer=torch.optim.SGD(model.parameters(), lr=0.0),
                criterion=nn.MSELoss(), eval_mb_size=POLICY_BATCH_SIZE,
                evaluator=EvaluationPlugin(PolicyMean(True), PolicyMean(False),
                                           loss_metrics(experience=True), loggers=[]),
                device="cpu", eval_every=-1,
            )
            metrics = {name: _finite(value) for name, value in strategy.eval(
                benchmark.test_stream, num_workers=0, shuffle=False, pin_memory=False).items()}
            for index, name in enumerate(names):
                group_metrics = {key: value for key, value in metrics.items()
                                 if key.endswith(f"/Exp{index:03d}")}
                results[name] = {
                    "count": len(groups[name]), "mean_regret": _metric(group_metrics, "Regret_Exp", index),
                    "mean_utility": _metric(group_metrics, "Utility_Exp", index),
                    "avalanche_metrics": group_metrics,
                }
        return {
            "purpose": "avalanche_privileged_ftn_policy_evaluation", "device": "cpu",
            "evaluation_engine": "avalanche.Naive.eval", "privileged_rewards": True,
            "task_label": 0, "gradient_updates": 0, "evaluation_gamma": gamma,
            "eval_batch_size": POLICY_BATCH_SIZE, "groups": results, "metrics": metrics,
        }
