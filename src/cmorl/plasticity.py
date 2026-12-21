"""ReDo/CBP-style recycling for the explicit Linear/ReLU Q trunk.

Adam moments are reset by slice; its per-parameter step counter is retained.
Target slices are copied after recycling. These are explicit project choices.
Selection, age/utility statistics and replacement RNG stay on CPU; only reduced
activity/outgoing vectors cross back from the model device for this control path.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass
from math import isfinite, log, sqrt

import torch


RECOVERY_BIN_EDGES = (
    1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
    16384, 32768, 65536, 131072, 262144, 524288, 10**9,
)
RECOVERY_NAMES = (
    "outgoing_nonzero",
    "outgoing_threshold",
    "outgoing_median",
    "adam_threshold",
    "adam_median",
)


@dataclass(frozen=True)
class RecyclingConfig:
    method: str = "none"
    period: int = 100
    threshold: float = 0.025
    replacement_rate: float = 0.001
    maturity: int = 100
    decay: float = 0.99
    age_correction: bool = False
    outgoing_maturity: bool = False
    outgoing_fraction: float = 0.25
    adam_maturity: bool = False
    adam_fraction: float = 0.1
    retain_moments: bool = False
    decoupled: bool = False
    selection_policy: str = "utility"
    refresh_operation: str = "both"
    selection_seed: int = -1

    def __post_init__(self):
        if self.method not in ("none", "redo", "cbp"):
            raise ValueError("Recycling method must be none, redo, or cbp")
        if type(self.period) is not int or self.period < 1:
            raise ValueError("ReDo period must be a positive integer")
        if not isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("ReDo threshold must be finite and nonnegative")
        if not isfinite(self.replacement_rate) or not 0 <= self.replacement_rate <= 1:
            raise ValueError("CBP replacement rate must lie in [0, 1]")
        if type(self.maturity) is not int or self.maturity < 0:
            raise ValueError("CBP maturity must be a nonnegative integer")
        if not isfinite(self.decay) or not 0 <= self.decay < 1:
            raise ValueError("CBP decay must lie in [0, 1)")
        if type(self.age_correction) is not bool:
            raise ValueError("CBP age correction must be a boolean")
        for name in ("outgoing_maturity", "adam_maturity", "retain_moments"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"CBP {name} must be a boolean")
        for name in ("outgoing_fraction", "adam_fraction"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"CBP {name} must be finite and nonnegative")
        if type(self.decoupled) is not bool:
            raise ValueError("CBP decoupled must be a boolean")
        if self.selection_policy not in ("utility", "random"):
            raise ValueError("CBP selection_policy must be utility or random")
        if self.refresh_operation not in ("both", "parameters_only", "state_only"):
            raise ValueError("CBP refresh_operation must be both, parameters_only, or state_only")
        if type(self.selection_seed) is not int or self.selection_seed < -1:
            raise ValueError("CBP selection_seed must be -1 or a nonnegative integer")
        if self.decoupled and self.method != "cbp":
            raise ValueError("Decoupled CBP refresh requires method cbp")


def positive_median(values):
    positive = values[values > 0]
    return positive.median() if bool(positive.any()) else None


def relative_gate(values, fraction):
    """Positive per-unit values at or above a fraction of the positive median."""
    positive = values > 0
    reference = positive_median(values)
    if reference is None:
        return torch.zeros_like(values, dtype=torch.bool)
    return positive & (values >= fraction * reference)


def _clear_moments(optimizer, parameter, indices, dimension):
    for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer"):
        state = optimizer.state.get(parameter, {}).get(name)
        if state is not None:
            state.index_fill_(dimension, indices.to(state.device), 0)


def select_from_plan(plan, count, policy, generator=None):
    """Select positions from a decoupled layer plan with a declared policy."""
    candidate_indices = plan["candidate_indices"]
    count = min(int(count), len(candidate_indices))
    if count == 0:
        return candidate_indices[:0].to(torch.long)
    if policy == "utility":
        order = torch.argsort(plan["candidate_scores"], stable=True)
        chosen = order[:count]
    elif policy == "random":
        if generator is None:
            raise ValueError("Random selection requires an independent generator")
        chosen = torch.randperm(len(candidate_indices), generator=generator)[:count]
    else:
        raise ValueError(f"Unknown selection policy: {policy}")
    return candidate_indices[chosen].to(torch.long)


@torch.no_grad()
def recycle_units(model, target, optimizer, selections, generator, clear_moments=True,
                  reset_parameters=True, sync_target=True):
    """Apply all incoming resets before outgoing zeros, including adjacent layers."""
    if not reset_parameters:
        if not clear_moments:
            return
        for layer_index, indices in selections.items():
            incoming = model.shared.layers[layer_index]
            _clear_moments(optimizer, incoming.weight, indices, 0)
            _clear_moments(optimizer, incoming.bias, indices, 0)
            for consumer in model.consumers(layer_index):
                _clear_moments(optimizer, consumer.weight, indices, 1)
        return
    for layer_index, indices in selections.items():
        incoming = model.shared.layers[layer_index]
        bound = 1 / sqrt(incoming.in_features)
        # CPU draws preserve the dedicated generator's sequence on every device.
        incoming.weight[indices.to(incoming.weight.device)] = torch.empty(
            len(indices), incoming.in_features, device="cpu"
        ).uniform_(-bound, bound, generator=generator).to(incoming.weight)
        incoming.bias[indices.to(incoming.bias.device)] = torch.empty(
            len(indices), device="cpu"
        ).uniform_(-bound, bound, generator=generator).to(incoming.bias)
        if clear_moments:
            _clear_moments(optimizer, incoming.weight, indices, 0)
            _clear_moments(optimizer, incoming.bias, indices, 0)
    for layer_index, indices in selections.items():
        for consumer in model.consumers(layer_index):
            consumer.weight.index_fill_(1, indices.to(consumer.weight.device), 0)
            if clear_moments:
                _clear_moments(optimizer, consumer.weight, indices, 1)
    # Copy only changed slices after both passes; preserve other target weights.
    if sync_target:
        for layer_index, indices in selections.items():
            source, destination = model.shared.layers[layer_index], target.shared.layers[layer_index]
            for source_parameter, target_parameter in (
                (source.weight, destination.weight), (source.bias, destination.bias)
            ):
                target_parameter[indices.to(target_parameter.device)] = source_parameter[
                    indices.to(source_parameter.device)
                ].to(target_parameter)
            for source_consumer, target_consumer in zip(
                model.consumers(layer_index), target.consumers(layer_index)
            ):
                target_consumer.weight[:, indices.to(target_consumer.weight.device)] = (
                    source_consumer.weight[:, indices.to(source_consumer.weight.device)]
                    .to(target_consumer.weight)
                )


class NeuronRecycler:
    def __init__(self, model, config: RecyclingConfig, seed: int):
        self.config = config
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.ages = [torch.zeros(layer.out_features, dtype=torch.long, device="cpu")
                     for layer in model.shared.layers]
        self.utilities = [torch.zeros(layer.out_features, device="cpu")
                          for layer in model.shared.layers]
        self.budgets = [0.0 for _ in model.shared.layers]
        self.replaced = [0 for _ in model.shared.layers]
        self.gate_excluded = [0 for _ in model.shared.layers]
        self.age_eligible_counts = [0 for _ in model.shared.layers]
        self.candidate_pool_counts = [0 for _ in model.shared.layers]
        self.budget_shortfall_counts = [0 for _ in model.shared.layers]
        self.budget_shortfall_updates = [0 for _ in model.shared.layers]
        self.planned_counts = [0 for _ in model.shared.layers]
        self.executed_counts = [0 for _ in model.shared.layers]
        self.selection_seed = (seed + 1000003 if config.selection_seed < 0
                               else config.selection_seed)
        self.selection_generator = torch.Generator(device="cpu").manual_seed(self.selection_seed)
        self.last_accounting = {}
        self.recovery_histogram = {
            name: [[0] * len(RECOVERY_BIN_EDGES) for _ in model.shared.layers]
            for name in RECOVERY_NAMES
        }
        self.recovery_flags = {
            name: [torch.zeros(layer.out_features, dtype=torch.bool, device="cpu")
                   for layer in model.shared.layers]
            for name in RECOVERY_NAMES
        }
        self._recovery_edges = torch.tensor(RECOVERY_BIN_EDGES, dtype=torch.long)
        self.last_scores = []

    def describe(self):
        return {
            **asdict(self.config),
            "replaced_per_layer": list(self.replaced),
            "gate_excluded_per_layer": list(self.gate_excluded),
            "age_eligible_per_layer": list(self.age_eligible_counts),
            "candidate_pool_per_layer": list(self.candidate_pool_counts),
            "budget_shortfall_per_layer": list(self.budget_shortfall_counts),
            "budget_shortfall_updates_per_layer": list(self.budget_shortfall_updates),
            "planned_per_layer": list(self.planned_counts),
            "executed_per_layer": list(self.executed_counts),
            "selection_rng_seed": self.selection_seed,
            "recovery_age_histogram": {
                "bin_upper_edges": list(RECOVERY_BIN_EDGES),
                "categories": {
                    name: [list(counts) for counts in layers]
                    for name, layers in self.recovery_histogram.items()
                },
            },
            "recovery_category_definitions": {
                "outgoing_nonzero": "outgoing L1 > 0 after the most recent recycle",
                "outgoing_threshold": "outgoing L1 >= outgoing_fraction * positive layer median",
                "outgoing_median": "outgoing L1 >= positive layer median",
                "adam_threshold": "incoming weight exp_avg_sq row norm >= adam_fraction * positive layer median",
                "adam_median": "incoming weight exp_avg_sq row norm >= positive layer median",
            },
            "last_normalized_activity": self.last_scores,
            "adam_step_policy": (
                "retain_per_parameter_counter_retain_selected_moments"
                if self.config.retain_moments else
                "retain_per_parameter_counter_zero_selected_moments"
            ),
            "target_policy": "copy_recycled_slices_then_configured_periodic_update",
            "cbp_utility": (
                "age_corrected_ema_mean_abs_activation_times_sum_abs_outgoing_weights"
                if self.config.age_correction else
                "ema_mean_abs_activation_times_sum_abs_outgoing_weights"
            ),
        }

    def state_dict(self):
        return {"ages": self.ages, "utilities": self.utilities, "budgets": list(self.budgets),
                "replaced": list(self.replaced), "gate_excluded": list(self.gate_excluded),
                "age_eligible_counts": list(self.age_eligible_counts),
                "candidate_pool_counts": list(self.candidate_pool_counts),
                "budget_shortfall_counts": list(self.budget_shortfall_counts),
                "budget_shortfall_updates": list(self.budget_shortfall_updates),
                "planned_counts": list(self.planned_counts),
                "executed_counts": list(self.executed_counts),
                "selection_rng_state": self.selection_generator.get_state(),
                "recovery_histogram": deepcopy(self.recovery_histogram),
                "recovery_flags": {
                    name: [flag.clone() for flag in layers]
                    for name, layers in self.recovery_flags.items()
                },
                "last_scores": self.last_scores, "rng_state": self.generator.get_state()}

    def load_state_dict(self, state):
        # Checkpoint map_location may have moved these control tensors to the GPU.
        self.ages = [value.detach().cpu().clone() for value in state["ages"]]
        self.utilities = [value.detach().cpu().clone() for value in state["utilities"]]
        self.budgets = list(state["budgets"])
        self.replaced = list(state["replaced"])
        self.gate_excluded = list(state.get("gate_excluded", [0] * len(self.ages)))
        self.age_eligible_counts = list(state.get("age_eligible_counts", [0] * len(self.ages)))
        self.candidate_pool_counts = list(state.get("candidate_pool_counts", [0] * len(self.ages)))
        self.budget_shortfall_counts = list(state.get("budget_shortfall_counts", [0] * len(self.ages)))
        self.budget_shortfall_updates = list(state.get("budget_shortfall_updates", [0] * len(self.ages)))
        self.planned_counts = list(state.get("planned_counts", [0] * len(self.ages)))
        self.executed_counts = list(state.get("executed_counts", [0] * len(self.ages)))
        if "selection_rng_state" in state:
            self.selection_generator.set_state(state["selection_rng_state"].cpu())
        saved_histogram = state.get("recovery_histogram", {})
        self.recovery_histogram = {
            name: [list(layer) for layer in saved_histogram.get(
                name, [[0] * len(RECOVERY_BIN_EDGES) for _ in self.ages]
            )]
            for name in RECOVERY_NAMES
        }
        saved_flags = state.get("recovery_flags", {})
        self.recovery_flags = {
            name: [flag.detach().cpu().clone() for flag in saved_flags.get(
                name, [torch.zeros(len(age), dtype=torch.bool) for age in self.ages]
            )]
            for name in RECOVERY_NAMES
        }
        self.last_scores = state["last_scores"]
        self.generator.set_state(state["rng_state"].cpu())

    def _record_recovery(self, layer_index, ages, masks):
        for name, condition in masks.items():
            flags = self.recovery_flags[name][layer_index]
            newly = condition & ~flags
            if bool(newly.any()):
                bins = torch.bucketize(ages[newly], self._recovery_edges)
                counts = torch.bincount(bins, minlength=len(RECOVERY_BIN_EDGES))
                histogram = self.recovery_histogram[name][layer_index]
                for index, count in enumerate(counts.tolist()):
                    histogram[index] += count
                flags |= condition

    @torch.no_grad()
    def plan_step(self, model, optimizer):
        """Update age/utility and return decoupled budget and eligibility plans."""
        if self.config.method != "cbp":
            raise ValueError("Decoupled planning supports CBP only")
        plans, scores = [], []
        for layer_index, activation in enumerate(model.shared.activations):
            activity = activation.abs().mean(0).cpu()
            score = activity / activity.mean().clamp_min(1e-12)
            scores.append(score.tolist())
            age, utility = self.ages[layer_index], self.utilities[layer_index]
            age.add_(1)
            outgoing = sum(consumer.weight.abs().sum(0)
                           for consumer in model.consumers(layer_index)).cpu()
            utility.mul_(self.config.decay).add_(
                activity * outgoing, alpha=1 - self.config.decay
            )
            age_eligible_mask = age > self.config.maturity
            incoming = model.shared.layers[layer_index]
            moments = optimizer.state.get(incoming.weight, {}).get("exp_avg_sq")
            v_norm = (moments.detach().float().norm(dim=1).cpu()
                      if moments is not None else torch.zeros_like(outgoing))
            out_ref = positive_median(outgoing)
            v_ref = positive_median(v_norm)
            out_positive = outgoing > 0
            adam_positive = v_norm > 0
            out_threshold = (out_positive & (outgoing >= self.config.outgoing_fraction * out_ref)
                             if out_ref is not None else torch.zeros_like(age_eligible_mask))
            out_median = (out_positive & (outgoing >= out_ref)
                          if out_ref is not None else torch.zeros_like(age_eligible_mask))
            adam_threshold = (adam_positive & (v_norm >= self.config.adam_fraction * v_ref)
                              if v_ref is not None else torch.zeros_like(age_eligible_mask))
            adam_median = (adam_positive & (v_norm >= v_ref)
                           if v_ref is not None else torch.zeros_like(age_eligible_mask))
            self._record_recovery(layer_index, age, {
                "outgoing_nonzero": out_positive,
                "outgoing_threshold": out_threshold,
                "outgoing_median": out_median,
                "adam_threshold": adam_threshold,
                "adam_median": adam_median,
            })
            gate = torch.ones_like(age_eligible_mask)
            if self.config.outgoing_maturity:
                gate &= out_threshold
            if self.config.adam_maturity:
                gate &= adam_threshold
            candidate_mask = age_eligible_mask & gate
            candidate_indices = candidate_mask.nonzero().flatten()
            pool_count = int(age_eligible_mask.sum())
            candidate_count = int(len(candidate_indices))
            self.age_eligible_counts[layer_index] += pool_count
            self.gate_excluded[layer_index] += pool_count - candidate_count
            self.candidate_pool_counts[layer_index] += candidate_count
            budget_before = self.budgets[layer_index]
            self.budgets[layer_index] += pool_count * self.config.replacement_rate
            planned = int(self.budgets[layer_index])
            self.budgets[layer_index] -= planned
            budget_after = self.budgets[layer_index]
            shortfall = max(0, planned - candidate_count)
            self.planned_counts[layer_index] += planned
            self.budget_shortfall_counts[layer_index] += shortfall
            if shortfall:
                self.budget_shortfall_updates[layer_index] += 1
            candidates = utility[candidate_indices]
            if self.config.age_correction:
                ages_candidate = age[candidate_indices].to(torch.float64)
                if self.config.decay > 0:
                    correction = -torch.expm1(ages_candidate * log(self.config.decay))
                else:
                    correction = torch.ones_like(ages_candidate)
                candidates = candidates.to(torch.float64) / correction
            plans.append(dict(layer=layer_index, age_eligible_mask=age_eligible_mask,
                candidate_mask=candidate_mask, candidate_indices=candidate_indices,
                candidate_scores=candidates.cpu(), pool_count=pool_count,
                candidate_count=candidate_count,
                gate_excluded_count=pool_count - candidate_count,
                planned_count=planned, budget_before=budget_before,
                budget_after=budget_after, shortfall=shortfall))
        self.last_scores = scores
        return plans

    @torch.no_grad()
    def _step_decoupled(self, model, target, optimizer, update):
        plans = self.plan_step(model, optimizer)
        policy = self.config.selection_policy
        operation = self.config.refresh_operation
        reset_parameters = operation in ("both", "parameters_only")
        clear_moments = operation in ("both", "state_only")
        if operation == "both" and self.config.retain_moments:
            clear_moments = False
        selections, accounting = {}, {}
        for plan in plans:
            layer = plan["layer"]
            count = min(plan["planned_count"], plan["candidate_count"])
            indices = select_from_plan(
                plan, count, policy,
                self.selection_generator if policy == "random" else None,
            )
            executed = int(len(indices))
            accounting[layer] = dict(
                pool_count=plan["pool_count"], candidate_count=plan["candidate_count"],
                gate_excluded_count=plan["gate_excluded_count"],
                planned_count=plan["planned_count"], executed_count=executed,
                shortfall=plan["shortfall"], budget_before=plan["budget_before"],
                budget_after=plan["budget_after"], selection_policy=policy,
                refresh_operation=operation,
            )
            if executed:
                selections[layer] = indices
        self.last_accounting = accounting
        if not selections:
            return None
        if reset_parameters or clear_moments:
            recycle_units(model, target, optimizer, selections, self.generator,
                          clear_moments=clear_moments, reset_parameters=reset_parameters)
        for layer, indices in selections.items():
            self.ages[layer][indices] = 0
            self.utilities[layer][indices] = 0
            self.replaced[layer] += len(indices)
            self.executed_counts[layer] += len(indices)
            for name in RECOVERY_NAMES:
                self.recovery_flags[name][layer][indices] = False
        return {"update": update,
                "layers": {str(layer): indices.tolist() for layer, indices in selections.items()},
                "accounting": {str(layer): row for layer, row in accounting.items()}}

    @torch.no_grad()
    def step(self, model, target, optimizer, update):
        if self.config.method == "none":
            return None
        if self.config.decoupled:
            return self._step_decoupled(model, target, optimizer, update)
        selections = {}
        scores = []
        for layer_index, activation in enumerate(model.shared.activations):
            activity = activation.abs().mean(0).cpu()
            score = activity / activity.mean().clamp_min(1e-12)
            scores.append(score.tolist())
            if self.config.method == "redo":
                if update % self.config.period == 0:
                    indices = (score <= self.config.threshold).nonzero().flatten()
                else:
                    continue
            else:
                age, utility = self.ages[layer_index], self.utilities[layer_index]
                age.add_(1)
                outgoing = sum(consumer.weight.abs().sum(0)
                               for consumer in model.consumers(layer_index)).cpu()
                utility.mul_(self.config.decay).add_(
                    activity * outgoing, alpha=1 - self.config.decay
                )
                age_eligible = age > self.config.maturity
                self.age_eligible_counts[layer_index] += int(age_eligible.sum())
                out_ref = positive_median(outgoing)
                incoming = model.shared.layers[layer_index]
                moments = optimizer.state.get(incoming.weight, {}).get("exp_avg_sq")
                v_norm = (moments.detach().float().norm(dim=1).cpu()
                          if moments is not None else torch.zeros_like(outgoing))
                v_ref = positive_median(v_norm)
                out_positive = outgoing > 0
                adam_positive = v_norm > 0
                out_threshold = (out_positive & (outgoing >= self.config.outgoing_fraction * out_ref)
                                 if out_ref is not None else torch.zeros_like(age_eligible))
                out_median = (out_positive & (outgoing >= out_ref)
                              if out_ref is not None else torch.zeros_like(age_eligible))
                adam_threshold = (adam_positive & (v_norm >= self.config.adam_fraction * v_ref)
                                  if v_ref is not None else torch.zeros_like(age_eligible))
                adam_median = (adam_positive & (v_norm >= v_ref)
                               if v_ref is not None else torch.zeros_like(age_eligible))
                self._record_recovery(layer_index, age, {
                    "outgoing_nonzero": out_positive,
                    "outgoing_threshold": out_threshold,
                    "outgoing_median": out_median,
                    "adam_threshold": adam_threshold,
                    "adam_median": adam_median,
                })
                if self.config.outgoing_maturity or self.config.adam_maturity:
                    gate = torch.ones_like(age_eligible)
                    if self.config.outgoing_maturity:
                        gate &= out_threshold
                    if self.config.adam_maturity:
                        gate &= adam_threshold
                    self.gate_excluded[layer_index] += int((age_eligible & ~gate).sum())
                    eligible = (age_eligible & gate).nonzero().flatten()
                else:
                    eligible = age_eligible.nonzero().flatten()
                self.candidate_pool_counts[layer_index] += len(eligible)
                self.budgets[layer_index] += len(eligible) * self.config.replacement_rate
                pending = int(self.budgets[layer_index])
                if pending > len(eligible):
                    self.budget_shortfall_counts[layer_index] += pending - len(eligible)
                    self.budget_shortfall_updates[layer_index] += 1
                count = min(pending, len(eligible))
                if count == 0:
                    continue
                candidates = utility[eligible]
                if self.config.age_correction:
                    # Divide the raw EMA by 1 - decay^age so young units are not
                    # penalized only for starting from zero. Selection only; the
                    # stored utility stays the raw EMA.
                    ages_candidate = age[eligible].to(torch.float64)
                    if self.config.decay > 0:
                        correction = -torch.expm1(ages_candidate * log(self.config.decay))
                    else:
                        correction = torch.ones_like(ages_candidate)
                    candidates = candidates.to(torch.float64) / correction
                order = torch.argsort(candidates, stable=True)
                indices = eligible[order[:count]]
                self.budgets[layer_index] -= count
            if len(indices):
                selections[layer_index] = indices
        self.last_scores = scores
        if not selections:
            return None
        recycle_units(model, target, optimizer, selections, self.generator,
                      clear_moments=not self.config.retain_moments)
        for layer_index, indices in selections.items():
            self.ages[layer_index][indices] = 0
            self.utilities[layer_index][indices] = 0
            self.replaced[layer_index] += len(indices)
            for name in RECOVERY_NAMES:
                self.recovery_flags[name][layer_index][indices] = False
        return {"update": update, "layers": {
            str(layer_index): indices.tolist() for layer_index, indices in selections.items()
        }}
