"""Single-task forks of the Phase 2B actor. Diagnostics never supply training data."""
from __future__ import annotations

import math
from statistics import mean

import numpy as np
import torch

from .hopper_activation_map import decode, masked_raw, precompute
from .hopper_phase2b import Phase2BTrainer, Phase2BTrainerConfig, SNAPSHOT_FORMAT
from .mo_hopper_v2 import task_preference, task_visible_mask

STEPS = 500_000
INTERVAL = 25_000
EARLY = (1, 10, 100, 500)
SEEDS = tuple(range(10000, 10032))
SHORT = SEEDS[:8]
PANELS = 1 + STEPS // INTERVAL
EPISODES = 2 * (PANELS * len(SEEDS) + len(EARLY) * len(SHORT))
DROP = 8  # descriptive warning, not a hypothesis test


class Fork(Phase2BTrainer):
    observer = None

    @classmethod
    def from_parent(cls, state, task):
        if (task not in ('A', 'B') or state['format'] != SNAPSHOT_FORMAT
                or list(state['tasks']) != ['A'] or state['config']['task'] != 'A'
                or not np.array_equal(state['visible_mask'], task_visible_mask(('A',)))):
            raise ValueError('expected an A-only Phase 2B parent and A/B destination')
        cfg = Phase2BTrainerConfig(**{**state['config'], 'task': task})
        t = cls(cfg)
        try:
            if t.reward_config.to_dict() != state['reward_config']:
                raise ValueError('parent reward mismatch')
            for name in ('actor', 'actor_target', 'q1', 'q2', 'q1_target', 'q2_target'):
                net = getattr(t, name)
                net.load_state_dict(state['models'][name])
                if not all(torch.isfinite(p).all() for p in net.parameters()):
                    raise ValueError('nonfinite parent')
            for name in ('actor', 'critic'):
                optimizer = getattr(t, name + '_optimizer')
                optimizer.load_state_dict(state['optimizers'][name])
                expected = state['stats'][name + '_updates']
                for group in optimizer.param_groups:
                    for p in group['params']:
                        if int(optimizer.state[p]['step']) != expected:
                            raise ValueError('Adam clock mismatch')
            rng = state['rng']
            for name in ('exploration', 'preference', 'replay'):
                getattr(t, name + '_rng').bit_generator.state = rng[name]
            t.noise_generator.set_state(rng['noise_generator'])
            t.env.set_rng_state(rng['environment'])
            t._last_actor_parameters = t._parameter_snapshot(t.actor.parameters())
            t._last_critic_parameters = t._parameter_snapshot([*t.q1.parameters(), *t.q2.parameters()])
            return t
        except BaseException:
            t.env.close()
            raise

    def act(self, observation, preference, *, explore=True):
        if not explore or self.stats.env_steps >= self.config.warmup_steps:
            return super().act(observation, preference, explore=explore)
        # Warm up using the parent's policy at the current task, not uniform actions.
        action = super().act(observation, preference, explore=False)
        scale = self.config.exploration_noise
        if self.config.scale_exploration_noise:
            scale = scale * self.env.action_high
        noise = self.exploration_rng.normal(0., scale, size=self.action_dim).astype(np.float32)
        return np.clip(action + noise, self.env.action_low, self.env.action_high).astype(np.float32)

    def _record_metric(self, name, value):
        if not math.isfinite(value):
            raise FloatingPointError(name)
        if name in ('actor_grad_norm', 'critic_grad_norm'):
            setattr(self, name, float(value))
        super()._record_metric(name, value)

    def update_actor(self):
        if self.observer is None:
            return super().update_actor()
        before = self._parameter_snapshot(self.actor.parameters())
        loss = super().update_actor()
        self.observer(self, before)
        return loss


def rms(x):
    return float((x * x).mean().sqrt())


def layer_distances(actor, before):
    params = list(actor.parameters())
    return [math.sqrt(sum(float(((params[j] - before[j]) ** 2).sum())
                          for j in (i, i + 1))) for i in (0, 2, 4)]


class Anchor:
    """Read-only A observations sampled from AA warmup, never from evaluation."""
    @torch.no_grad()
    def __init__(self, t, obs):
        self.obs = obs.clone()
        self.pref = torch.as_tensor(task_preference('A'), dtype=torch.float32).repeat(len(obs), 1)
        self.widths = t.actor.action_high - t.actor.action_low
        self.initial = t.actor(self.obs, self.pref)
        self.last = self.initial
        self.origin = t._parameter_snapshot(t.actor.parameters())
        self.baseline = precompute(t.actor, self.obs, self.pref)

    @torch.no_grad()
    def step(self, t, before):
        current = t.actor(self.obs, self.pref)
        change = (current - self.last) / self.widths
        self.last = current
        shifts = layer_distances(t.actor, before)
        size = math.hypot(*shifts)
        jump = rms(change)
        row = dict(step=t.stats.env_steps, update=t.stats.actor_updates,
                   actor_loss=t.stats.actor_loss, critic_loss=t.stats.critic_loss,
                   actor_grad=t.actor_grad_norm, critic_grad=t.critic_grad_norm,
                   l1_delta=shifts[0], l2_delta=shifts[1], output_delta=shifts[2],
                   parameter_l2=size, action_rms=jump, max_action_change=float(change.abs().max()),
                   drift_rms=rms((current - self.initial) / self.widths),
                   sensitivity=jump / size if size else None)
        if not all(math.isfinite(v) for v in row.values() if v is not None):
            raise FloatingPointError('nonfinite actor diagnostic')
        return row

    @torch.no_grad()
    def inspect(self, t):
        actor = t.actor
        pre = precompute(actor, self.obs, self.pref)
        action = decode(actor, pre['raw'])
        delta = layer_distances(actor, self.origin)
        row = dict(step=t.stats.env_steps, actor_updates=t.stats.actor_updates,
                   drift_rms=rms((action - self.initial) / self.widths),
                   l1_from_parent=delta[0], l2_from_parent=delta[1], output_from_parent=delta[2])
        for name in ('q1', 'q2'):
            q = getattr(t, name)
            for what, a in [('old', self.initial), ('current', action)]:
                row[f'{name}_A_{what}'] = float((q(self.obs, a, self.pref) * self.pref).sum(1).mean())
        units = []
        for i in (1, 2):
            key = f'h{i}'
            h = pre[key]
            rates = (h > 0).float().mean(0)
            row[key + '_inactive'] = float((rates == 0).float().mean())
            row[key + '_activation'] = float(rates.mean())
            row[key + '_activation_drift'] = rms(h - self.baseline[key])
            effects = []
            for unit in range(h.shape[1]):
                masked = masked_raw(actor, pre, f'hidden{i}', unit)
                effect = (action - decode(actor, masked)) / self.widths
                effects.append(rms(effect))
                units.append(dict(step=t.stats.env_steps, layer=i, unit=unit,
                                  active=float(rates[unit]), mask_rms=effects[-1],
                                  **{f'joint{j}': float(x) for j, x in enumerate(effect.mean(0))}))
            row[key + '_mean_mask_rms'] = mean(effects)
        # Sum over states and joints. Bias is excluded; exact cancellation gives 1.
        w = actor.net[4].weight
        gross = float((pre['h2'] @ w.abs().T).sum())
        net = float((pre['h2'] @ w.T).abs().sum())
        row.update(gross=gross, net=net, cancellation=1 - net / gross if gross else None)
        return row, units


def trajectory(rows):
    """One task, full panels only. Times are stage environment steps."""
    points = [(int(r['step']), int(r['success_count'])) for r in rows if r['panel'] == 'full']
    times, hits = zip(*points)
    if tuple(times) != tuple(range(0, STEPS + 1, INTERVAL)):
        raise ValueError('missing or duplicate full panel')
    changes = np.diff(hits)
    first_low = next((i for i, n in enumerate(hits) if n < 26), None)
    recovery = next((t for t, n in points if first_low is not None and t > times[first_low]
                     and n >= 26), None)
    def area(values):
        return sum((a + b) * .5 for a, b in zip(values, values[1:])) / (len(values) - 1) / 32
    return dict(initial=hits[0], final=hits[-1], peak=max(hits), worst=min(hits),
                max_loss_from_start=hits[0] - min(hits), final_loss=hits[0] - hits[-1],
                max_drawdown=max(max(hits[:i+1]) - n for i, n in enumerate(hits)),
                deficit_auc=area([max(0, hits[0] - n) for n in hits]),
                success_auc=area(hits), gain_auc=area(hits) - hits[0] / 32,
                mean_abs_change=float(np.abs(changes).mean()),
                biggest_drop=max(0, -int(min(changes))),
                drop_steps=[times[i+1] for i, v in enumerate(changes) if v <= -DROP],
                first_pass=next((t for t, n in points if n >= 26), None),
                first_three_end=next((times[i] for i in range(2, len(hits))
                                      if min(hits[i-2:i+1]) >= 26), None),
                last_three_pass=min(hits[-3:]) >= 26,
                first_below=times[first_low] if first_low is not None else None,
                recovery_step=recovery,
                recovery_delay=recovery - times[first_low] if recovery is not None else None)
