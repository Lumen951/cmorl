"""One frozen Phase 2B actor and one preference-specific residual column."""
from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

from .hopper_policy import PreferenceActor

# Midpoint of B and C. Only this exact request can use the new column.
BRANCH_REQUEST = (0.25, 0.25, 0.25, 0.25, 0.0)


class ResidualColumn(nn.Module):
    def __init__(self, inputs: int, width: int, actions: int) -> None:
        super().__init__()
        self.first = nn.Linear(inputs, width)
        self.second = nn.Linear(width, width)
        self.lateral1 = nn.Linear(width, width, bias=False)
        self.lateral2 = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, actions)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x: torch.Tensor, h1: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
        first = torch.relu(self.first(x) + self.lateral1(h1))
        second = torch.relu(self.second(first) + self.lateral2(h2))
        return self.output(second)


class FrozenExpansionActor(nn.Module):
    """Keep the caller's actor intact. Optimize only ``branch.parameters()``.

    The base runs on the original batch to preserve its arithmetic. Only exact
    matches receive an additive correction before tanh. For a batch without
    matches the output is frozen, so skip the actor optimizer step entirely.
    """

    def __init__(self, actor: PreferenceActor) -> None:
        super().__init__()
        meta = actor.meta
        if meta['layers'] != 2 or meta['preference_dim'] != len(BRANCH_REQUEST):
            raise ValueError('expected two hidden layers and five preference slots')
        self.base = deepcopy(actor).requires_grad_(False)
        self.base.zero_grad(set_to_none=True)
        self.branch = ResidualColumn(
            meta['obs_dim'] + meta['preference_dim'], meta['hidden_dim'], meta['action_dim']
        ).to(self.base.action_low)
        self.register_buffer('request', self.base.action_low.new_tensor(BRANCH_REQUEST), persistent=False)

    def forward(self, obs: torch.Tensor, preference: torch.Tensor) -> torch.Tensor:
        if (obs.ndim not in (1, 2) or obs.shape[:-1] != preference.shape[:-1]
                or obs.shape[-1] != self.base.meta['obs_dim']
                or preference.shape[-1] != self.request.numel()):
            raise ValueError('expected matching single or batched observations and preferences')
        active = (preference == self.request).all(dim=-1)
        with torch.no_grad():
            if not active.any():
                return self.base(obs, preference)
            x = torch.cat([obs, preference], dim=-1)
            net = self.base.net
            h1 = net[1](net[0](x))
            h2 = net[3](net[2](h1))
            raw = net[4](h2)
        # Index only the new rows. The old rows must not depend on the branch,
        # even when its activations are non-finite. A scalar mask also works
        # for an unbatched request (one selected row).
        delta = self.branch(x[active], h1[active], h2[active])
        corrected = raw.clone()
        corrected[active] = raw[active] + delta
        low, high = self.base.action_low, self.base.action_high
        return low + (torch.tanh(corrected) + 1.0) * 0.5 * (high - low)
