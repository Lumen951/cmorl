"""ReDo/CBP-style recycling for the explicit Linear/ReLU Q trunk.

Adam moments are reset by slice; its per-parameter step counter is retained.
Target slices are copied after recycling. These are explicit project choices.
Selection, age/utility statistics and replacement RNG stay on CPU; only reduced
activity/outgoing vectors cross back from the model device for this control path.
"""

from dataclasses import asdict, dataclass
from math import isfinite, log, sqrt

import torch


@dataclass(frozen=True)
class RecyclingConfig:
    method: str = "none"
    period: int = 100
    threshold: float = 0.025
    replacement_rate: float = 0.001
    maturity: int = 100
    decay: float = 0.99
    age_correction: bool = False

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


def _clear_moments(optimizer, parameter, indices, dimension):
    for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer"):
        state = optimizer.state.get(parameter, {}).get(name)
        if state is not None:
            state.index_fill_(dimension, indices.to(state.device), 0)


@torch.no_grad()
def recycle_units(model, target, optimizer, selections, generator):
    """Apply all incoming resets before outgoing zeros, including adjacent layers."""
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
        _clear_moments(optimizer, incoming.weight, indices, 0)
        _clear_moments(optimizer, incoming.bias, indices, 0)
    for layer_index, indices in selections.items():
        for consumer in model.consumers(layer_index):
            consumer.weight.index_fill_(1, indices.to(consumer.weight.device), 0)
            _clear_moments(optimizer, consumer.weight, indices, 1)
    # Copy only changed slices after both passes; preserve other target weights.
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
        self.last_scores = []

    def describe(self):
        return {
            **asdict(self.config),
            "replaced_per_layer": list(self.replaced),
            "last_normalized_activity": self.last_scores,
            "adam_step_policy": "retain_per_parameter_counter_zero_selected_moments",
            "target_policy": "copy_recycled_slices_then_configured_periodic_update",
            "cbp_utility": (
                "age_corrected_ema_mean_abs_activation_times_sum_abs_outgoing_weights"
                if self.config.age_correction else
                "ema_mean_abs_activation_times_sum_abs_outgoing_weights"
            ),
        }

    def state_dict(self):
        return {"ages": self.ages, "utilities": self.utilities, "budgets": list(self.budgets),
                "replaced": list(self.replaced), "last_scores": self.last_scores,
                "rng_state": self.generator.get_state()}

    def load_state_dict(self, state):
        # Checkpoint map_location may have moved these control tensors to the GPU.
        self.ages = [value.detach().cpu().clone() for value in state["ages"]]
        self.utilities = [value.detach().cpu().clone() for value in state["utilities"]]
        self.budgets = list(state["budgets"])
        self.replaced = list(state["replaced"])
        self.last_scores = state["last_scores"]
        self.generator.set_state(state["rng_state"].cpu())

    @torch.no_grad()
    def step(self, model, target, optimizer, update):
        if self.config.method == "none":
            return None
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
                eligible = (age > self.config.maturity).nonzero().flatten()
                self.budgets[layer_index] += len(eligible) * self.config.replacement_rate
                count = min(int(self.budgets[layer_index]), len(eligible))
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
        recycle_units(model, target, optimizer, selections, self.generator)
        for layer_index, indices in selections.items():
            self.ages[layer_index][indices] = 0
            self.utilities[layer_index][indices] = 0
            self.replaced[layer_index] += len(indices)
        return {"update": update, "layers": {
            str(layer_index): indices.tolist() for layer_index, indices in selections.items()
        }}
