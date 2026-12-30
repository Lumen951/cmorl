"""Dense, function-preserving growth for the A -> B development fork."""
from __future__ import annotations

import copy
import torch
from torch import nn

from .hopper_activation_map import precompute
from .hopper_switch import Anchor, Fork, rms
from .mo_hopper_v2 import task_preference

SCHEDULE = {'Direct': {10000: 32}, 'AGN': {10000: 8, 100000: 8, 200000: 8, 300000: 8},
            'Frozen8': {10000: 8}}
GROW_SEED = 202604
CHECKS = (1, 10, 100, 500, 1000)


def region(p):
    return tuple(slice(0, n) for n in p.shape)


@torch.no_grad()
def extend(actor, amount, seed):
    """Only draw random numbers for new incoming rows. No global RNG changes."""
    if amount <= 0:
        raise ValueError('growth must be positive')
    old = actor.meta['hidden_dim']
    width = old + amount
    g = torch.Generator().manual_seed(seed)
    bigger = copy.deepcopy(actor)
    for i, (n, m) in enumerate(((16, width), (width, width), (width, 3))):
        layer = bigger.net[2*i]
        W = torch.zeros(m, n)
        b = torch.zeros(m)
        W[region(layer.weight)] = layer.weight
        b[region(layer.bias)] = layer.bias
        if i < 2:
            W[old:].normal_(0., (2/(n+m))**.5, generator=g)
        layer.weight, layer.bias = nn.Parameter(W), nn.Parameter(b)
        layer.in_features, layer.out_features = n, m
    bigger.meta['hidden_dim'] = width
    return bigger


@torch.no_grad()
def migrate(optimizer, old, new, frozen=False):
    """Keep the tensor clock; new entries start at zero m,v, not zero step."""
    state = copy.deepcopy(optimizer.state_dict())
    for idx, p, q in zip(state['param_groups'][0]['params'], old.parameters(), new.parameters(), strict=True):
        entry = state['state'][idx]
        for key in ('exp_avg', 'exp_avg_sq'):
            v = torch.zeros_like(q)
            v[region(p)] = entry[key]
            entry[key] = v
    opt = torch.optim.Adam(new.parameters())
    opt.load_state_dict(state)
    if frozen:
        # A zero gradient alone would still move parameters through Adam's momentum.
        for p, q in zip(old.parameters(), new.parameters()):
            def mask(grad, sl=region(p)):
                result = grad.clone()
                result[sl] = 0
                return result
            q.register_hook(mask)
            for key in ('exp_avg', 'exp_avg_sq'):
                opt.state[q][key][region(p)].zero_()
    return opt


class GrowthFork(Fork):
    def snapshot_state(self):
        state = super().snapshot_state()
        state.update(format='hopper-growth-v1', actor_meta=self.actor.meta.copy())
        return state


class GrowthAnchor(Anchor):
    @torch.no_grad()
    def expand(self, t, amount, frozen=False):
        old = t.actor.meta['hidden_dim']
        seed = GROW_SEED + old
        errors = []
        for key in ('actor', 'actor_target'):
            net = getattr(t, key)
            bigger = extend(net, amount, seed)
            for a in (0., .25, .5, .75, 1.):
                pref = torch.tensor([.5*(1-a), .5*a, .5, 0., 0.]).repeat(len(self.obs), 1)
                errors.append(float((net(self.obs,pref) - bigger(self.obs,pref)).abs().max()))
            if max(errors) > 5e-5 or not all(x <= 5e-5 for x in errors):
                raise ValueError(f'function mismatch {errors}')
            if key == 'actor':
                t.actor_optimizer = migrate(t.actor_optimizer, net, bigger, frozen)
            setattr(t, key, bigger)
        # Each coordinate is measured from its own birth. Keep the original A outputs.
        t._last_actor_parameters = t._parameter_snapshot(t.actor.parameters())
        origin = copy.deepcopy(t.actor)
        for q, p in zip(origin.parameters(), self.origin):
            q[region(p)] = p
        self.origin = t._parameter_snapshot(origin.parameters())
        self.baseline = precompute(origin, self.obs, self.pref)
        self.last = t.actor(self.obs, self.pref)
        return dict(step=t.stats.env_steps, update=t.stats.actor_updates, old=old, width=old+amount,
                    seed=seed, max_error=max(errors), parameters=sum(p.numel() for p in t.actor.parameters()))

    @torch.no_grad()
    def cohort(self, t, birth):
        a = t.actor
        lo, hi = birth['old'], birth['width']
        row = dict(step=t.stats.env_steps, update=t.stats.actor_updates, start=lo, end=hi,
                   age=t.stats.actor_updates-birth['update'])
        for task in 'AB':
            pref = torch.as_tensor(task_preference(task), dtype=torch.float32).repeat(len(self.obs), 1)
            z = precompute(a, self.obs, pref)
            for i in (1, 2):
                h = z[f'h{i}'][:,lo:hi]
                row[f'{task}_h{i}_activity'] = float((h>0).float().mean())
                row[f'{task}_h{i}_out_rms'] = rms(h @ a.net[2*i].weight[:,lo:hi].T)
        for i in (1, 2):
            w = a.net[2*i-2].weight
            row[f'h{i}_grad'] = float(w.grad[lo:hi].norm()) if w.grad is not None else None
        return row
