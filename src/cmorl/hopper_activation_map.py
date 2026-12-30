"""Frozen actor activation interventions for Hopper neuron mapping and recall.

The 2x256 ReLU actor is treated as a fixed function.  All helpers run under
``torch.no_grad`` at callers; no optimizer or parameter update is created here.
"""
from __future__ import annotations

import math

import numpy as np
import torch

RECOVERY_PREFERENCE = (0.35, 0.15, 0.15, 0.35, 0.0)
LAYERS = ('hidden1', 'hidden2')
SIZES = (8, 32, 64)
RANDOM_SEEDS = (11, 22, 33)
MAIN_LAYER = 'hidden2'
MAIN_SIZE = 32
BUDGET = dict(combos=59, episodes=1888, control_steps=944000)


def layers(actor, obs, preference):
    net = actor.net
    x = torch.cat([obs, preference], dim=-1)
    h1 = torch.relu(net[0](x))
    h2 = torch.relu(net[2](h1))
    raw = net[4](h2)
    return h1, h2, raw


def decode(actor, raw):
    low, high = actor.action_low, actor.action_high
    return low + (torch.tanh(raw) + 1.0) * 0.5 * (high - low)


def precompute(actor, obs, preference):
    net = actor.net
    x = torch.cat([obs, preference], dim=-1)
    h1 = torch.relu(net[0](x))
    pre2 = net[2](h1)
    h2 = torch.relu(pre2)
    raw = net[4](h2)
    return dict(h1=h1, pre2=pre2, h2=h2, raw=raw)


def action(actor, obs, preference):
    return decode(actor, layers(actor, obs, preference)[2])


def replaced_action(actor, obs, base_preference, other_preference, layer,
                    units=None):
    """Run the network with one layer's chosen activations taken from other.

    ``units=None`` replaces the whole layer; otherwise ``units`` is an index
    list/tensor into the 256 units.  Only one layer is ever modified.
    """
    net = actor.net
    x_base = torch.cat([obs, base_preference], dim=-1)
    h1_base = torch.relu(net[0](x_base))
    if layer == 'hidden1':
        x_other = torch.cat([obs, other_preference], dim=-1)
        h1_other = torch.relu(net[0](x_other))
        if units is None:
            h1 = h1_other
        else:
            h1 = h1_base.clone()
            h1[:, units] = h1_other[:, units]
        h2 = torch.relu(net[2](h1))
        raw = net[4](h2)
    elif layer == 'hidden2':
        h2_base = torch.relu(net[2](h1_base))
        x_other = torch.cat([obs, other_preference], dim=-1)
        h2_other = torch.relu(net[2](torch.relu(net[0](x_other))))
        if units is None:
            h2 = h2_other
        else:
            h2 = h2_base.clone()
            h2[:, units] = h2_other[:, units]
        raw = net[4](h2)
    else:
        raise ValueError(f'unknown layer: {layer}')
    return decode(actor, raw)


def replaced_raw(actor, base, other, layer, unit):
    """Raw pre-tanh output after replacing one unit, using cached activations."""
    net = actor.net
    if layer == 'hidden1':
        delta = (other['h1'][:, unit:unit + 1] - base['h1'][:, unit:unit + 1]) * net[2].weight[:, unit].unsqueeze(0)
        return net[4](torch.relu(base['pre2'] + delta))
    if layer == 'hidden2':
        delta = (other['h2'][:, unit:unit + 1] - base['h2'][:, unit:unit + 1]) * net[4].weight[:, unit].unsqueeze(0)
        return base['raw'] + delta
    raise ValueError(f'unknown layer: {layer}')


def masked_raw(actor, pre, layer, unit):
    """Raw pre-tanh output after setting one ReLU unit activation to zero."""
    net = actor.net
    if layer == 'hidden1':
        delta = pre['h1'][:, unit:unit + 1] * net[2].weight[:, unit].unsqueeze(0)
        return net[4](torch.relu(pre['pre2'] - delta))
    if layer == 'hidden2':
        return pre['raw'] - pre['h2'][:, unit:unit + 1] * net[4].weight[:, unit].unsqueeze(0)
    raise ValueError(f'unknown layer: {layer}')


def masked_action(actor, pre, layer, unit):
    return decode(actor, masked_raw(actor, pre, layer, unit))


def normalized_action_rms(first, second, widths):
    delta = (first - second) / widths
    return float(torch.sqrt(torch.mean(delta * delta)))


@torch.no_grad()
def unit_selection_scores(actor, obs, base_preference, other_preference, layer,
                          group_ids, n_groups):
    """Per-unit score used to lock the I2 candidate groups.

    For every episode group, average ``d_i . d`` over its states; then average
    the episode means.  Actions are normalized per joint by the full range.
    """
    widths = actor.action_high - actor.action_low
    base = precompute(actor, obs, base_preference)
    other = precompute(actor, obs, other_preference)
    a_base = decode(actor, base['raw'])
    a_other = decode(actor, other['raw'])
    d = (a_other - a_base) / widths
    ids = np.asarray(group_ids, dtype=np.int64)
    counts = np.bincount(ids, minlength=n_groups)
    if np.any(counts == 0):
        raise ValueError('empty selection episode group')
    scores = []
    for unit in range(actor.meta['hidden_dim']):
        a_unit = decode(actor, replaced_raw(actor, base, other, layer, unit))
        d_unit = (a_unit - a_base) / widths
        dot = (d_unit * d).sum(dim=1).cpu().numpy().astype(np.float64)
        sums = np.bincount(ids, weights=dot, minlength=n_groups)
        scores.append(float(np.mean(sums / counts)))
    return torch.tensor(scores, dtype=torch.float64)


def rank_units(scores):
    """Descending score order; exact ties fall back to unit index."""
    values = [float(value) for value in scores]
    return tuple(sorted(range(len(values)), key=lambda unit: (-values[unit], unit)))


def random_permutations(layers=LAYERS, seeds=RANDOM_SEEDS, width=256):
    """Independent full permutations per layer, one per registered seed."""
    result = {}
    for layer in layers:
        result[layer] = {}
        for seed in seeds:
            generator = torch.Generator().manual_seed(int(seed))
            result[layer][seed] = tuple(int(v) for v in torch.randperm(width, generator=generator).tolist())
    return result


def make_groups(rankings, permutations, sizes=SIZES):
    """Build selected top-k groups and random prefix groups per layer."""
    groups = {}
    for layer in rankings:
        selected = tuple(int(v) for v in rankings[layer])
        groups[layer] = {}
        for size in sizes:
            if not 1 <= size <= len(selected):
                raise ValueError(f'invalid group size: {size}')
            groups[layer][('selected', size)] = selected[:size]
            for seed in permutations[layer]:
                group = permutations[layer][seed][:size]
                if len(set(group)) != size:
                    raise ValueError('random group is not a prefix of a permutation')
                groups[layer][('random_' + str(seed), size)] = tuple(int(v) for v in group)
    return groups


def matched_alpha(rms_main, rms_full):
    """Interpolation coefficient; return None when matching is unavailable."""
    if not (math.isfinite(rms_main) and math.isfinite(rms_full) and rms_full > 0):
        return None
    alpha = rms_main / rms_full
    return alpha if 0.0 <= alpha <= 1.0 else None


def gate_a(successes, threshold=26):
    return bool(successes >= threshold)


def gate_c(successes, height_gap, threshold=26, height_threshold=-.10):
    return bool(successes >= threshold and height_gap <= height_threshold)


def reference_gates(a_successes, c_successes, r_successes, height_gap_c, height_gap_r):
    a_ok = gate_a(a_successes)
    c_qualified = gate_c(c_successes, height_gap_c)
    r_qualified = gate_c(r_successes, height_gap_r)
    return dict(a_gate=a_ok, c_qualified=c_qualified, r_qualified=r_qualified,
                references_ok=bool(a_ok and not c_qualified and r_qualified))


def build_combos(groups, alphas):
    """Return the 59-row closed-loop table (controls omitted if unmatchable)."""
    combos = [
        dict(combo_id='ref_A', kind='reference', input='A', scoring='A', direction='none',
             layer='', group='', size='', base_input='A', other_input='', reference_input='A'),
        dict(combo_id='ref_C', kind='reference', input='C', scoring='C', direction='none',
             layer='', group='', size='', base_input='C', other_input='', reference_input='C'),
        dict(combo_id='ref_R', kind='reference', input='R', scoring='C', direction='none',
             layer='', group='', size='', base_input='R', other_input='', reference_input='C'),
    ]
    for layer in LAYERS:
        for direction in ('forward', 'reverse'):
            base, other = ('C', 'R') if direction == 'forward' else ('R', 'C')
            combos.append(dict(
                combo_id=f'whole_{layer}_{direction}', kind='whole_layer', input='',
                scoring='C', direction=direction, layer=layer, group='', size='',
                base_input=base, other_input=other,
                reference_input='C' if direction == 'forward' else 'R'))
    for layer in LAYERS:
        combos.append(dict(
            combo_id=f'self_{layer}_C', kind='self_replace', input='', scoring='C',
            direction='none', layer=layer, group='', size='', base_input='C',
            other_input='C', reference_input='C'))
    for layer in LAYERS:
        for size in SIZES:
            for direction in ('forward', 'reverse'):
                base, other = ('C', 'R') if direction == 'forward' else ('R', 'C')
                keys = [('selected', size)] + [('random_' + str(seed), size) for seed in RANDOM_SEEDS]
                for key in keys:
                    group_name = key[0]
                    combos.append(dict(
                        combo_id=f'group_{layer}_{size}_{direction}_{group_name}', kind='group',
                        input='', scoring='C', direction=direction, layer=layer,
                        group=group_name, size=size, base_input=base, other_input=other,
                        reference_input='C' if direction == 'forward' else 'R',
                        units=list(groups[layer][key])))
    for direction in ('forward', 'reverse'):
        base, other = ('C', 'R') if direction == 'forward' else ('R', 'C')
        alpha = alphas.get(direction)
        if alpha is not None:
            combos.append(dict(
                combo_id=f'equal_{MAIN_LAYER}_{MAIN_SIZE}_{direction}', kind='equal_action',
                input='', scoring='C', direction=direction, layer=MAIN_LAYER,
                group='selected', size=MAIN_SIZE, base_input=base, other_input=other,
                reference_input='C' if direction == 'forward' else 'R', alpha=float(alpha)))
    if len(combos) > BUDGET['combos']:
        raise ValueError('combo budget exceeded')
    return combos


def check_budget(combos, episodes, control_steps):
    if len(combos) > BUDGET['combos'] or episodes > BUDGET['episodes'] or control_steps > BUDGET['control_steps']:
        raise ValueError('evaluation budget exceeded')
