"""Stage 1: frozen Hopper neuron map (I1) and activation recall (I2).

Run as ``python -m scripts.probe_hopper_activation_recovery --output runs/<new>``.
I1 writes offline tables and locks the unit groups and equal-action alphas before
the new panel 33000-33031 is opened.  I2 adds closed-loop evaluations only;
no trainer, optimizer or parameter update is created.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import subprocess
from statistics import mean

import numpy as np
import torch

from cmorl.hopper_activation_map import (
    BUDGET, LAYERS, MAIN_LAYER, MAIN_SIZE, RECOVERY_PREFERENCE, RANDOM_SEEDS,
    SIZES, action, build_combos, check_budget, decode, gate_a, gate_c, make_groups,
    masked_raw, matched_alpha, normalized_action_rms, precompute,
    random_permutations, rank_units, reference_gates, replaced_action,
    unit_selection_scores,
)
from cmorl.mo_hopper_v2 import MOHopperV2Env, RewardV2Config, V2_OBJECTIVES, task_preference
from scripts import probe_hopper_925k as r1a
from scripts.probe_hopper_925k_retrieval import R1A, R1A_AUDIT
from scripts.visualize_hopper_phase2b import ROOT, TASKS, require, sha, write_csv

RUNS = ROOT / 'runs'
SOURCE = RUNS / 'hopper-phase2b-shared-s202-20261227'
REFERENCE = R1A / 'reference.npz'
DEV_SEEDS = tuple(range(10000, 10032))
PANEL_SEEDS = tuple(range(33000, 33032))
PRIOR_PANELS = {
    'dev_10000': tuple(range(10000, 10032)),
    'acceptance_10100': tuple(range(10100, 10132)),
    'calibration_32000': tuple(range(32000, 32032)),
    'holdout_32100': tuple(range(32100, 32132)),
    'panel_33000': PANEL_SEEDS,
}
PHASES = ('air', 'touch', 'support')
TASK_CODES = {task: index for index, task in enumerate(TASKS)}
PREFERENCES = {name: tuple(float(v) for v in task_preference(name)) for name in TASKS}
PREFERENCES['R'] = tuple(float(v) for v in RECOVERY_PREFERENCE)
PREF_T = {name: torch.tensor([value], dtype=torch.float32) for name, value in PREFERENCES.items()}
WIDTHS = (4., 4., 8.)
ACTORS = {925000: 'best_dev.pt', 1000000: 'step_1000000.pt'}
FIXED_THRESHOLD = 1e-6


def pref_batch(name, n):
    return PREF_T[name].repeat(n, 1)


def episode_groups(task, phase, seed, with_phase=True):
    task_idx = np.array([TASK_CODES[t] for t in task], dtype=np.int64)
    seed_idx = np.searchsorted(np.asarray(DEV_SEEDS), seed)
    require(bool(np.all(seed == np.asarray(DEV_SEEDS)[seed_idx])), 'unknown reset seed')
    if with_phase:
        gid = (task_idx * len(PHASES) + phase.astype(np.int64)) * len(DEV_SEEDS) + seed_idx
        return gid, len(TASKS) * len(PHASES) * len(DEV_SEEDS)
    gid = task_idx * len(DEV_SEEDS) + seed_idx
    return gid, len(TASKS) * len(DEV_SEEDS)


def group_means(values, gid, n_groups, counts):
    array = values.detach().cpu().numpy() if hasattr(values, 'detach') else np.asarray(values)
    array = array.astype(np.float64)
    sums = np.bincount(gid, weights=array, minlength=n_groups)
    return sums / np.maximum(counts, 1)


def phase_stat(group_values, counts, task_index, phase_index):
    base = (task_index * len(PHASES) + phase_index) * len(DEV_SEEDS)
    subset_counts = counts[base:base + len(DEV_SEEDS)]
    present = subset_counts > 0
    coverage = int(present.sum())
    if coverage == 0:
        return coverage, 0, None
    return coverage, int(subset_counts.sum()), float(np.mean(group_values[base:base + len(DEV_SEEDS)][present]))


def verify_inputs():
    r1a.verify(R1A / 'audit.json', R1A_AUDIT)
    recorded = json.loads((R1A / 'audit.json').read_text())
    require(recorded['status'] == 'completed' and recorded['training_updates'] == 0
            and recorded['episodes'] == 3360 and recorded['reference_steps'] == 47822,
            'invalid R1a audit')
    for name in ('episodes.csv', 'directions.csv', 'action_drift.csv', 'reference.npz'):
        r1a.verify(R1A / name, recorded['outputs'][name])
    with np.load(REFERENCE) as archive:
        data = {key: archive[key] for key in archive.files}
    obs, pref, action_stored = data['obs'], data['preference'], data['action']
    contact, reset_seed, task, step, phase = (
        data['contact'], data['reset_seed'], data['task'], data['step'], data['phase'])
    require(obs.shape == (47822, 11) and pref.shape == (47822, 5)
            and action_stored.shape == (47822, 3) and contact.shape == (47822,)
            and reset_seed.shape == (47822,) and task.shape == (47822,)
            and step.shape == (47822,) and phase.shape == (47822,), 'reference shape')
    require(set(task.tolist()) == set(TASKS), 'reference tasks')
    require(np.array_equal(phase, r1a.phases(contact)), 'phase labels changed')
    phase_counts = {code: int(np.sum(phase == code)) for code in range(len(PHASES))}
    task_counts = {name: int(np.sum(task == name)) for name in TASKS}
    for name in TASKS:
        mask = task == name
        expected = np.tile(np.asarray(PREFERENCES[name], dtype=np.float32), (int(mask.sum()), 1))
        require(np.array_equal(pref[mask], expected), f'preference mismatch: {name}')
        seeds = tuple(sorted(set(reset_seed[mask].tolist())))
        require(seeds == DEV_SEEDS, f'reset seeds changed: {name}')
        for seed in DEV_SEEDS:
            index = np.flatnonzero(mask & (reset_seed == seed))
            require(len(index) > 0 and len(index) <= 500
                    and np.array_equal(step[index], np.arange(len(index))),
                    f'step sequence changed: {name} {seed}')
    env = MOHopperV2Env(reward=RewardV2Config(), seed=DEV_SEEDS[0])
    max_obs_error = 0.
    contact_mismatch = 0
    try:
        for seed in DEV_SEEDS:
            initial = env.reset(seed=seed)
            initial_contact = bool(env._has_ground_contact())
            for name in TASKS:
                mask = (task == name) & (reset_seed == seed)
                first = np.flatnonzero(mask & (step == 0))
                require(len(first) == 1, f'missing initial row: {name} {seed}')
                max_obs_error = max(max_obs_error, float(np.abs(obs[first[0]] - initial).max()))
                contact_mismatch += int(bool(contact[first[0]]) != initial_contact)
    finally:
        env.close()
    require(max_obs_error <= 1e-6 and contact_mismatch == 0, 'initial state mismatch')
    actors, _, _, fingerprints, _ = r1a.inputs()
    with torch.no_grad():
        batch = actors[925000](torch.as_tensor(obs), torch.as_tensor(pref)).numpy()
    roundoff = float(np.abs(batch - action_stored).max())
    require(roundoff <= 5e-5, 'reference action mismatch')
    verification = dict(
        reference_steps=47822, episodes=96, tasks=task_counts, phases=phase_counts,
        max_initial_obs_error=max_obs_error, initial_contact_mismatches=contact_mismatch,
        action_roundoff=roundoff, phase_rule='0 airborne, 1 first observed contact after air, 2 support',
        note='reference states are 925k development-evaluation pre-action observations; no physics state was reconstructed from speed observations',
    )
    return actors, data, fingerprints, verification


def check_panel():
    mentions = []
    for path in sorted((ROOT / 'configs').glob('*.toml')):
        text = path.read_text()
        for seed in PANEL_SEEDS:
            if str(seed) in text:
                mentions.append((path.name, seed))
    require(not mentions, f'panel seeds already registered: {mentions}')
    env = MOHopperV2Env(reward=RewardV2Config(), seed=DEV_SEEDS[0])
    seen = {}
    try:
        for label, seeds in PRIOR_PANELS.items():
            for seed in seeds:
                env.reset(seed=seed)
                key = env.data.qpos.tobytes() + env.data.qvel.tobytes()
                require(key not in seen, f'duplicate initial state: {label} {seed} vs {seen.get(key)}')
                seen[key] = (label, seed)
    finally:
        env.close()
    require(len(seen) == 160, 'unexpected panel state count')
    return dict(seeds=list(PANEL_SEEDS), config_mentions=len(mentions),
                prior_panels={key: len(value) for key, value in PRIOR_PANELS.items()},
                distinct_initial_states=len(seen), duplicate_initial_states=0)


@torch.no_grad()
def function_map(actor, data, model_name):
    obs = torch.as_tensor(data['obs'], dtype=torch.float32)
    pref = torch.as_tensor(data['preference'], dtype=torch.float32)
    gid, n_groups = episode_groups(data['task'], data['phase'], data['reset_seed'])
    counts = np.bincount(gid, minlength=n_groups)
    pre = precompute(actor, obs, pref)
    rows = []
    for layer in LAYERS:
        active = (pre['h1'] if layer == 'hidden1' else pre['h2']).gt(0).numpy().astype(np.float64)
        for unit in range(actor.meta['hidden_dim']):
            raw_off = masked_raw(actor, pre, layer, unit)
            raw_diff = pre['raw'] - raw_off
            action_diff = .5 * (torch.tanh(pre['raw']) - torch.tanh(raw_off))
            squared = (action_diff * action_diff).sum(dim=1)
            act_group = group_means(active[:, unit], gid, n_groups, counts)
            raw_group = [group_means(raw_diff[:, joint], gid, n_groups, counts).astype(np.float64)
                         for joint in range(3)]
            action_group = [group_means(action_diff[:, joint], gid, n_groups, counts).astype(np.float64)
                            for joint in range(3)]
            rms_group = np.sqrt(group_means(squared, gid, n_groups, counts).astype(np.float64) / 3.0)
            for task_index, task in enumerate(TASKS):
                for phase_index, phase in enumerate(PHASES):
                    coverage, samples, rate = phase_stat(act_group, counts, task_index, phase_index)
                    values = {}
                    for joint in range(3):
                        values[f'raw_contrib_j{joint}'] = phase_stat(
                            raw_group[joint], counts, task_index, phase_index)[2]
                        values[f'action_contrib_j{joint}'] = phase_stat(
                            action_group[joint], counts, task_index, phase_index)[2]
                    rms = phase_stat(rms_group, counts, task_index, phase_index)[2]
                    rows.append(dict(
                        model=model_name, layer=layer, unit=unit, task=task, phase=phase,
                        coverage_episodes=coverage, samples=samples, activation_rate=rate,
                        **values, action_diff_rms=rms))
    return rows


def coverage_rows(data):
    counts_by = {}
    for name in TASKS:
        for code, phase in enumerate(PHASES):
            mask = (data['task'] == name) & (data['phase'] == code)
            seeds = data['reset_seed'][mask]
            counts_by[(name, phase)] = (len(set(seeds.tolist())), int(mask.sum()))
    rows = []
    for model in ACTORS.values():
        for name in TASKS:
            for phase in PHASES:
                episodes, samples = counts_by[(name, phase)]
                rows.append(dict(model=model, task=name, phase=phase,
                                 coverage_episodes=episodes, samples=samples))
    return rows


@torch.no_grad()
def swap_analysis(actor, data, model_name):
    obs = torch.as_tensor(data['obs'], dtype=torch.float32)
    original_pref = torch.as_tensor(data['preference'], dtype=torch.float32)
    original = precompute(actor, obs, original_pref)
    original_action = decode(actor, original['raw'])
    widths = actor.action_high - actor.action_low
    gid, n_groups = episode_groups(data['task'], data['phase'], data['reset_seed'], with_phase=False)
    counts = np.bincount(gid, minlength=n_groups)
    members = [np.flatnonzero(gid == group) for group in range(n_groups)]
    summary, units = [], []
    rates = {}
    for eval_name in ('A', 'B', 'C', 'R'):
        pref = pref_batch(eval_name, len(obs))
        pre = precompute(actor, obs, pref)
        action_new = decode(actor, pre['raw'])
        delta = (action_new - original_action) / widths
        squared = (delta * delta).sum(dim=1)
        rms_group = np.sqrt(group_means(squared, gid, n_groups, counts).astype(np.float64) / 3.0)
        for task_index, task in enumerate(TASKS):
            base = task_index * len(DEV_SEEDS)
            present = counts[base:base + len(DEV_SEEDS)] > 0
            value = float(np.mean(rms_group[base:base + len(DEV_SEEDS)][present])) if present.any() else None
            summary.append(dict(model=model_name, state_task=task, eval_preference=eval_name,
                                coverage_episodes=int(present.sum()), action_diff_rms=value))
        for layer in LAYERS:
            active = (pre['h1'] if layer == 'hidden1' else pre['h2']).gt(0).numpy().astype(np.float64)
            group_rates = np.zeros((n_groups, active.shape[1]), dtype=np.float64)
            for group in range(n_groups):
                if members[group].size:
                    group_rates[group] = active[members[group]].mean(axis=0)
            for task_index, task in enumerate(TASKS):
                base = task_index * len(DEV_SEEDS)
                present = counts[base:base + len(DEV_SEEDS)] > 0
                if not present.any():
                    continue
                avg = group_rates[base:base + len(DEV_SEEDS)][present].mean(axis=0)
                rates[(layer, task, eval_name)] = avg
                for unit, value in enumerate(avg):
                    units.append(dict(model=model_name, layer=layer, unit=unit, state_task=task,
                                      eval_preference=eval_name, activation_rate=float(value)))
    response = []
    for layer in LAYERS:
        for unit in range(actor.meta['hidden_dim']):
            pref_ranges, state_ranges = [], []
            for task in TASKS:
                values = [rates[(layer, task, name)][unit] for name in ('A', 'B', 'C', 'R')]
                pref_ranges.append(max(values) - min(values))
            for eval_name in ('A', 'B', 'C', 'R'):
                values = [rates[(layer, task, eval_name)][unit] for task in TASKS
                          if (layer, task, eval_name) in rates]
                state_ranges.append(max(values) - min(values))
            response.append(dict(model=model_name, layer=layer, unit=unit,
                                 preference_response_range=float(np.mean(pref_ranges)),
                                 state_range=float(np.mean(state_ranges))))
    return summary, units, response


@torch.no_grad()
def selection_and_alphas(actor, data):
    obs = torch.as_tensor(data['obs'], dtype=torch.float32)
    mask = data['task'] == 'C'
    obs_c = obs[mask]
    seeds_c = data['reset_seed'][mask]
    seed_index = np.searchsorted(np.asarray(DEV_SEEDS), seeds_c)
    require(bool(np.all(seeds_c == np.asarray(DEV_SEEDS)[seed_index])), 'unknown C seed')
    require(len(obs_c) == 15822 and len(np.unique(seed_index)) == len(DEV_SEEDS), 'C state panel changed')
    pref_c = pref_batch('C', len(obs_c))
    pref_r = pref_batch('R', len(obs_c))
    scores = {}
    for layer in LAYERS:
        scores[layer] = unit_selection_scores(
            actor, obs_c, pref_c, pref_r, layer, seed_index, len(DEV_SEEDS))
    rankings = {layer: rank_units(scores[layer]) for layer in LAYERS}
    groups = make_groups(rankings, random_permutations())
    widths = actor.action_high - actor.action_low
    # The equal-action coefficient uses the full I1 fixed-state set, not only C states.
    pref_all_c = pref_batch('C', len(obs))
    pref_all_r = pref_batch('R', len(obs))
    a_c = action(actor, obs, pref_all_c)
    a_r = action(actor, obs, pref_all_r)
    rms_full = normalized_action_rms(a_r, a_c, widths)
    main_units = list(groups[MAIN_LAYER][('selected', MAIN_SIZE)])
    a_main_forward = replaced_action(actor, obs, pref_all_c, pref_all_r, MAIN_LAYER, main_units)
    a_main_reverse = replaced_action(actor, obs, pref_all_r, pref_all_c, MAIN_LAYER, main_units)
    rms_main_forward = normalized_action_rms(a_main_forward, a_c, widths)
    rms_main_reverse = normalized_action_rms(a_main_reverse, a_r, widths)
    alphas = {'forward': matched_alpha(rms_main_forward, rms_full),
              'reverse': matched_alpha(rms_main_reverse, rms_full)}

    def condition(rms_main):
        if rms_full <= 0:
            return 'unavailable: zero full-difference RMS'
        ratio = rms_main / rms_full
        return 'available' if 0 <= ratio <= 1 else 'unavailable: ratio outside [0, 1]'

    forward_info = dict(rms_main=rms_main_forward, rms_full=rms_full,
                        ratio=(rms_main_forward / rms_full if rms_full > 0 else None),
                        alpha=alphas['forward'], available=alphas['forward'] is not None,
                        reason=condition(rms_main_forward))
    reverse_info = dict(rms_main=rms_main_reverse, rms_full=rms_full,
                        ratio=(rms_main_reverse / rms_full if rms_full > 0 else None),
                        alpha=alphas['reverse'], available=alphas['reverse'] is not None,
                        reason=condition(rms_main_reverse))
    score_rows = []
    for layer in LAYERS:
        rank_of = {unit: index + 1 for index, unit in enumerate(rankings[layer])}
        for unit, value in enumerate(scores[layer].tolist()):
            score_rows.append(dict(model='step_1000000', layer=layer, unit=unit,
                                   score=float(value), rank=rank_of[unit]))
    group_rows = []
    for layer in LAYERS:
        for size in SIZES:
            for group_name in ('selected', 'random_11', 'random_22', 'random_33'):
                members = groups[layer][(group_name, size)]
                group_rows.append(dict(model='step_1000000', layer=layer, size=size,
                                       group=group_name, units=';'.join(str(v) for v in members)))
    alpha_info = dict(
        panel='all 47,822 I1 fixed states in reference.npz (925k development A/B/C trajectories)',
        selection_panel='925k development C states in reference.npz (task == C; 15,822 states)',
        normalization='per-joint full action range [4,4,8]',
        rms_full=rms_full,
        forward=forward_info, reverse=reverse_info,
        main_units=main_units,
    )
    return score_rows, group_rows, groups, alphas, alpha_info


@torch.no_grad()
def fixed_checks(actor, data):
    obs = torch.as_tensor(data['obs'], dtype=torch.float32)
    pref_c = pref_batch('C', len(obs))
    pref_r = pref_batch('R', len(obs))
    a_c = action(actor, obs, pref_c)
    a_r = action(actor, obs, pref_r)
    rows = []
    for layer in LAYERS:
        cases = [
            ('self_C', pref_c, pref_c, a_c),
            ('self_R', pref_r, pref_r, a_r),
            ('whole_forward', pref_c, pref_r, a_r),
            ('whole_reverse', pref_r, pref_c, a_c),
        ]
        for name, base, other, target in cases:
            got = replaced_action(actor, obs, base, other, layer, None)
            error = float((got - target).abs().max())
            rows.append(dict(check='fixed_input', case=f'{layer}_{name}',
                             metric='max_abs_action_error', value=error,
                             threshold=FIXED_THRESHOLD, passed=error <= FIXED_THRESHOLD))
    return rows


@torch.no_grad()
def evaluate_episode(env, actor, combo, seed):
    pref_base = PREF_T[combo['base_input']]
    pref_other = PREF_T[combo['other_input']] if combo['other_input'] else None
    units = (torch.tensor(combo['units'], dtype=torch.long)
             if combo['kind'] == 'group' else None)
    widths_np = np.asarray(WIDTHS, dtype=np.float64)
    obs = env.reset(seed=seed)
    initial_x = float(env.data.qpos[0])
    returns = np.zeros(len(V2_OBJECTIVES), dtype=np.float64)
    speeds, heights = [], []
    effort_sum = 0.
    max_angle = 0.
    change_square_sum = 0.
    term = trunc = False
    kind = combo['kind']
    for _ in range(env.max_episode_steps):
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        if kind == 'reference':
            a_t = action(actor, obs_t, PREF_T[combo['input']])
            base_t = a_t
        elif kind == 'self_replace':
            a_t = replaced_action(actor, obs_t, pref_base, pref_other, combo['layer'], None)
            base_t = action(actor, obs_t, pref_base)
        elif kind in ('whole_layer', 'group'):
            a_t = replaced_action(actor, obs_t, pref_base, pref_other,
                                  combo['layer'], units)
            base_t = action(actor, obs_t, pref_base)
        elif kind == 'equal_action':
            a_base = action(actor, obs_t, pref_base)
            a_other = action(actor, obs_t, pref_other)
            a_t = a_base + combo['alpha'] * (a_other - a_base)
            base_t = a_base
        else:
            raise ValueError(f'unknown combo kind: {kind}')
        delta = (a_t - base_t).squeeze(0).numpy().astype(np.float64) / widths_np
        change_square_sum += float(np.sum(delta * delta))
        obs, rewards, term, trunc, info = env.step(a_t.squeeze(0).numpy())
        returns += rewards
        speeds.append(float(info['speed']))
        heights.append(float(info['height']))
        effort_sum += float(info['action_sq'])
        max_angle = max(max_angle, float(np.abs(env.data.qpos[2:6]).max()))
        if term or trunc:
            break
    length = len(speeds)
    final_qpos = env.data.qpos.copy()
    distance = float(final_qpos[0] - initial_x)
    healthy_full = bool(trunc and not term and length == env.max_episode_steps)
    if not term:
        cause = 'time_limit'
    else:
        height_bad = bool(final_qpos[1] <= .4)
        angle_bad = bool(np.any(np.abs(final_qpos[2:6]) >= np.pi / 2))
        cause = ('height+angle' if height_bad and angle_bad else
                 'height' if height_bad else 'angle' if angle_bad else 'other')
    target_speed = 1.0
    mae = mean(abs(value - target_speed) for value in speeds) if speeds else None
    distance_threshold = .75 * target_speed * env.dt * env.max_episode_steps
    base_success = bool(healthy_full and mae is not None and mae <= .3 and distance >= distance_threshold)
    return dict(
        combo_id=combo['combo_id'], kind=combo['kind'], scoring=combo['scoring'],
        layer=combo['layer'], direction=combo['direction'], group=combo['group'],
        size=combo['size'], base_input=combo['base_input'], other_input=combo['other_input'],
        reset_seed=int(seed), length=int(length), healthy_full=healthy_full,
        terminated=bool(term), truncated=bool(trunc), termination_cause=cause,
        failure_step=int(length) if term else '', distance_m=distance,
        mean_speed_mps=distance / (length * env.dt) if length else None,
        mean_abs_speed_error_mps_C=mae, C_base_success=base_success,
        A_base_success=base_success,
        weighted_return_C=float(returns @ np.asarray(PREFERENCES['C'])),
        weighted_return_A=float(returns @ np.asarray(PREFERENCES['A'])),
        mean_torso_height_m=mean(heights) if heights else None,
        min_torso_height_m=min(heights) if heights else None,
        max_abs_joint_angle_rad=max_angle, effort_sum=effort_sum,
        effort_per_step=effort_sum / length if length else None,
        cost_per_forward_metre=effort_sum / distance if distance > .1 else None,
        action_change_rms=(math.sqrt(change_square_sum / (length * 3)) if length else None),
    )


def add_pairing(row, direct_c, direct_r):
    seed = row['reset_seed']
    current = bool(row['C_base_success'])
    c_ok = bool(direct_c[seed]['C_base_success'])
    r_ok = bool(direct_r[seed]['C_base_success'])
    row['rescued_vs_C'] = int((not c_ok) and current)
    row['lost_vs_C'] = int(c_ok and not current)
    row['gained_vs_R'] = int((not r_ok) and current)
    row['lost_vs_R'] = int(r_ok and not current)
    return row


def summarize(combo, rows, direct_a_rows, direct_c, direct_r):
    successes_c = sum(bool(row['C_base_success']) for row in rows)
    successes_a = sum(bool(row['A_base_success']) for row in rows)
    heights = [row['mean_torso_height_m'] for row in rows]
    height_a = mean(row['mean_torso_height_m'] for row in direct_a_rows)
    height_gap = mean(heights) - height_a
    causes = Counter(row['termination_cause'] for row in rows)
    failure_steps = [row['failure_step'] for row in rows if row['failure_step'] != '']
    costs = [row['cost_per_forward_metre'] for row in rows if row['cost_per_forward_metre'] is not None]
    c_successes = sum(bool(row['C_base_success']) for row in direct_c.values())
    r_successes = sum(bool(row['C_base_success']) for row in direct_r.values())
    c_gate = gate_c(successes_c, height_gap)
    a_gate = gate_a(successes_a)
    return dict(
        combo_id=combo['combo_id'], kind=combo['kind'], scoring=combo['scoring'],
        layer=combo['layer'], direction=combo['direction'], group=combo['group'],
        size=combo['size'], base_input=combo['base_input'], other_input=combo['other_input'],
        reference_input=combo['reference_input'], episodes=len(rows),
        C_successes=successes_c, A_successes=successes_a,
        healthy_full=sum(bool(row['healthy_full']) for row in rows),
        C_successes_delta_vs_C=successes_c - c_successes,
        rescued_vs_C=sum(row['rescued_vs_C'] for row in rows),
        lost_vs_C=sum(row['lost_vs_C'] for row in rows),
        C_successes_delta_vs_R=successes_c - r_successes,
        gained_vs_R=sum(row['gained_vs_R'] for row in rows),
        lost_vs_R=sum(row['lost_vs_R'] for row in rows),
        mean_return_C=mean(row['weighted_return_C'] for row in rows),
        mean_return_A=mean(row['weighted_return_A'] for row in rows),
        mean_abs_speed_error_mps_C=mean(row['mean_abs_speed_error_mps_C'] for row in rows),
        mean_speed_mps=mean(row['mean_speed_mps'] for row in rows),
        mean_distance_m=mean(row['distance_m'] for row in rows),
        mean_torso_height_m=mean(heights), height_gap_vs_A=height_gap,
        mean_length=mean(row['length'] for row in rows),
        terminated=sum(bool(row['terminated']) for row in rows),
        failure_step_mean=(mean(failure_steps) if failure_steps else ''),
        failure_step_n=len(failure_steps),
        angle_terminations=causes['angle'],
        height_terminations=causes['height'],
        height_angle_terminations=causes['height+angle'],
        other_terminations=causes['other'],
        mean_effort_per_step=mean(row['effort_per_step'] for row in rows),
        mean_cost_per_forward_metre=(mean(costs) if costs else ''),
        cost_metre_n=len(costs),
        mean_action_change_rms=mean(row['action_change_rms'] for row in rows),
        C_gate_pass=c_gate, A_gate_pass=a_gate,
        primary_gate_pass=(a_gate if combo['scoring'] == 'A' else c_gate),
    )


def consistency_check(label, rows, reference):
    require([row['reset_seed'] for row in rows] == [row['reset_seed'] for row in reference],
            f'unpaired consistency check: {label}')
    length_bad = sum(int(a['length']) != int(b['length']) for a, b in zip(rows, reference))
    success_bad = sum(bool(a['C_base_success']) != bool(b['C_base_success'])
                      for a, b in zip(rows, reference))
    full_bad = sum(bool(a['healthy_full']) != bool(b['healthy_full'])
                   for a, b in zip(rows, reference))
    cause_bad = sum(a['termination_cause'] != b['termination_cause']
                    for a, b in zip(rows, reference))
    return dict(check='closed_loop_consistency', case=label, metric='mismatched_episodes',
                value=length_bad + success_bad + full_bad + cause_bad,
                length_mismatches=length_bad, success_mismatches=success_bad,
                full_mismatches=full_bad, cause_mismatches=cause_bad,
                threshold=0, passed=(length_bad + success_bad + full_bad + cause_bad) == 0)


def write_lock(path, payload):
    with path.open('x') as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write('\n')
    return sha(path)


def run(output):
    r1a.check_output(output)
    torch.set_num_threads(1)
    actors, data, fingerprints, verification = verify_inputs()
    actor925, actor1m = actors[925000], actors[1000000]
    before_state = {name: {k: v.detach().clone() for k, v in actor.named_parameters()}
                    for name, actor in (('925k', actor925), ('1M', actor1m))}
    panel_check = check_panel()
    output.mkdir()
    scripts = [Path(__file__).resolve(), ROOT / 'src/cmorl/hopper_activation_map.py',
               ROOT / 'scripts/probe_hopper_925k.py',
               ROOT / 'scripts/probe_hopper_925k_retrieval.py',
               ROOT / 'scripts/visualize_hopper_phase2b.py',
               ROOT / 'src/cmorl/hopper_policy.py', ROOT / 'src/cmorl/mo_hopper_v2.py']
    code_hashes = {str(path.relative_to(ROOT)): sha(path) for path in scripts}
    meta = dict(
        status='running', stage='I1+I2', source=str(SOURCE.relative_to(ROOT)),
        r1a=str(R1A.relative_to(ROOT)), hashes=fingerprints, r1a_audit=R1A_AUDIT,
        reference_sha256=sha(REFERENCE), code_sha256=code_hashes,
        commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT)),
        versions=json.loads((SOURCE / 'manifest.json').read_text())['versions'],
        torch_threads=1, training_updates=0, parameter_optimizations=0,
        reference_verification=verification, panel_conflict_check=panel_check,
        inputs={name: list(value) for name, value in PREFERENCES.items()},
        budget=dict(BUDGET, episodes_evaluated=0, control_steps=0, combos_evaluated=0),
        checks=[], gates={}, i1={}, i2={},
    )
    rows_by_combo = {}
    order_written = False
    env = None

    def persist_tables():
        nonlocal order_written
        if order_written or not rows_by_combo:
            return
        direct_c = {row['reset_seed']: row for row in rows_by_combo.get('ref_C', [])}
        direct_r = {row['reset_seed']: row for row in rows_by_combo.get('ref_R', [])}
        require(len(direct_c) == 32 and len(direct_r) == 32, 'missing direct references')
        all_rows = []
        summaries = []
        direct_a_rows = rows_by_combo.get('ref_A', [])
        for combo in combos:
            rows = rows_by_combo.get(combo['combo_id'], [])
            if not rows:
                continue
            for row in rows:
                add_pairing(row, direct_c, direct_r)
            all_rows.extend(rows)
            summaries.append(summarize(combo, rows, direct_a_rows, direct_c, direct_r))
        write_csv(output / 'episodes.csv', all_rows)
        write_csv(output / 'summary.csv', summaries)
        meta['episodes_written'] = len(all_rows)
        order_written = True

    try:
        with torch.no_grad():
            # I1 function map, swap analysis, selection scores and lock data.
            i1_rows = function_map(actor925, data, 'step_925000') + function_map(actor1m, data, 'step_1000000')
            cov_rows = coverage_rows(data)
            write_csv(output / 'function_map.csv', i1_rows)
            write_csv(output / 'coverage.csv', cov_rows)
            swap_summary, swap_units, response = [], [], []
            for model_name, actor in (('step_925000', actor925), ('step_1000000', actor1m)):
                summary_rows, unit_rows, response_rows = swap_analysis(actor, data, model_name)
                swap_summary += summary_rows
                swap_units += unit_rows
                response += response_rows
            write_csv(output / 'swap_summary.csv', swap_summary)
            write_csv(output / 'swap_units.csv', swap_units)
            write_csv(output / 'response_summary.csv', response)
            score_rows, group_rows, groups, alphas, alpha_info = selection_and_alphas(actor1m, data)
            write_csv(output / 'selection_scores.csv', score_rows)
            write_csv(output / 'selection_groups.csv', group_rows)
            combos = build_combos(groups, alphas)
            meta['i1'] = dict(
                models=[ACTORS[925000], ACTORS[1000000]], layers=list(LAYERS),
                units=actor1m.meta['hidden_dim'], function_rows=len(i1_rows),
                coverage_rows=len(cov_rows), swap_summary_rows=len(swap_summary),
                swap_unit_rows=len(swap_units), response_rows=len(response),
                selection='1M network on 925k dev C states; score = mean over 32 episodes of mean dot(d_i, d); descending score, ties by unit index',
                random_permutation='torch.randperm(256, torch.Generator().manual_seed(seed)) per layer; seeds 11,22,33; prefix length',
                main_comparison=dict(layer=MAIN_LAYER, size=MAIN_SIZE),
                alpha=alpha_info,
                selection_scores_sha256=sha(output / 'selection_scores.csv'),
                selection_groups_sha256=sha(output / 'selection_groups.csv'),
            )
            checks = fixed_checks(actor1m, data)
            meta['checks'].extend(checks)
            write_csv(output / 'checks.csv', checks)
            if not all(row['passed'] for row in checks):
                meta['status'] = 'stopped_fixed_check'
                return
            lock = dict(
                stage='I1 locked before opening panel 33000-33031',
                commit=meta['commit'], dirty=meta['dirty'], code_sha256=code_hashes,
                hashes=fingerprints, reference_sha256=meta['reference_sha256'],
                r1a_audit=R1A_AUDIT,
                preferences={name: list(value) for name, value in PREFERENCES.items()},
                selection=meta['i1']['selection'],
                random_permutation=meta['i1']['random_permutation'],
                sizes=list(SIZES), random_seeds=list(RANDOM_SEEDS),
                main_comparison=meta['i1']['main_comparison'],
                selection_scores_sha256=meta['i1']['selection_scores_sha256'],
                selection_groups_sha256=meta['i1']['selection_groups_sha256'],
                matrix_formula='d = (a_R - a_C) / [4,4,8]; d_i = replacing only unit i from C to R; score per episode = mean(d_i . d); then average over 32 episodes',
                alpha=alpha_info, panel_check=panel_check,
                fixed_checks={row['case']: row['value'] for row in checks},
            )
            meta['lock_sha256'] = write_lock(output / 'lock.json', lock)
            require(sha(output / 'lock.json') == meta['lock_sha256'], 'lock changed before panel')
            require(sha(REFERENCE) == meta['reference_sha256'], 'reference changed before panel')
            # Open the new panel only after the lock is written.
            env = MOHopperV2Env(reward=RewardV2Config(), seed=PANEL_SEEDS[0])

            def evaluate_combo(combo):
                rows = []
                for seed in PANEL_SEEDS:
                    row = evaluate_episode(env, actor1m, combo, seed)
                    rows.append(row)
                    meta['budget']['episodes_evaluated'] += 1
                    meta['budget']['control_steps'] += row['length']
                meta['budget']['combos_evaluated'] += 1
                check_budget(combos, meta['budget']['episodes_evaluated'],
                             meta['budget']['control_steps'])
                rows_by_combo[combo['combo_id']] = rows
                successes = sum(bool(row['C_base_success']) for row in rows)
                print('eval', combo['combo_id'], successes, mean(row['length'] for row in rows),
                      meta['budget']['episodes_evaluated'], meta['budget']['control_steps'], flush=True)
                return rows

            reference_combos = [c for c in combos if c['kind'] == 'reference']
            for combo in reference_combos:
                evaluate_combo(combo)
            direct_a = {row['reset_seed']: row for row in rows_by_combo['ref_A']}
            direct_c = {row['reset_seed']: row for row in rows_by_combo['ref_C']}
            direct_r = {row['reset_seed']: row for row in rows_by_combo['ref_R']}
            height_a = mean(row['mean_torso_height_m'] for row in direct_a.values())
            a_successes = sum(bool(row['A_base_success']) for row in direct_a.values())
            c_successes = sum(bool(row['C_base_success']) for row in direct_c.values())
            r_successes = sum(bool(row['C_base_success']) for row in direct_r.values())
            gap_c = mean(row['mean_torso_height_m'] for row in direct_c.values()) - height_a
            gap_r = mean(row['mean_torso_height_m'] for row in direct_r.values()) - height_a
            ref_status = reference_gates(a_successes, c_successes, r_successes, gap_c, gap_r)
            gates = [
                dict(object='direct_A', successes=a_successes, height_gap_vs_A=0.,
                     rule='A_successes >= 26', passed=ref_status['a_gate']),
                dict(object='direct_C', successes=c_successes, height_gap_vs_A=gap_c,
                     rule='not (C_successes >= 26 and height_gap <= -0.10)',
                     passed=not ref_status['c_qualified']),
                dict(object='full_R', successes=r_successes, height_gap_vs_A=gap_r,
                     rule='C_successes >= 26 and height_gap <= -0.10',
                     passed=ref_status['r_qualified']),
            ]
            meta['gates'] = ref_status
            write_csv(output / 'gates.csv', gates)
            if not ref_status['references_ok']:
                meta['status'] = 'stopped_reference_gate'
                persist_tables()
                return
            # Self replacement and whole-layer replacement are the implementation checks.
            for combo in combos:
                if combo['kind'] in ('whole_layer', 'self_replace'):
                    evaluate_combo(combo)
            consistency_rows = [
                consistency_check('self_hidden1_C_vs_ref_C', rows_by_combo['self_hidden1_C'], rows_by_combo['ref_C']),
                consistency_check('self_hidden2_C_vs_ref_C', rows_by_combo['self_hidden2_C'], rows_by_combo['ref_C']),
                consistency_check('whole_hidden1_forward_vs_ref_R', rows_by_combo['whole_hidden1_forward'], rows_by_combo['ref_R']),
                consistency_check('whole_hidden2_forward_vs_ref_R', rows_by_combo['whole_hidden2_forward'], rows_by_combo['ref_R']),
                consistency_check('whole_hidden1_reverse_vs_ref_C', rows_by_combo['whole_hidden1_reverse'], rows_by_combo['ref_C']),
                consistency_check('whole_hidden2_reverse_vs_ref_C', rows_by_combo['whole_hidden2_reverse'], rows_by_combo['ref_C']),
            ]
            write_csv(output / 'closed_loop_checks.csv', consistency_rows)
            if not all(row['passed'] for row in consistency_rows):
                meta['status'] = 'stopped_consistency'
                persist_tables()
                return
            for combo in combos:
                if combo['kind'] in ('group', 'equal_action'):
                    evaluate_combo(combo)
            persist_tables()
            require(meta['budget']['combos_evaluated'] <= BUDGET['combos']
                    and meta['budget']['episodes_evaluated'] <= BUDGET['episodes']
                    and meta['budget']['control_steps'] <= BUDGET['control_steps'],
                    'evaluation budget exceeded')
            meta['i2'] = dict(
                planned_combos=59, evaluated_combos=meta['budget']['combos_evaluated'],
                episodes=meta['budget']['episodes_evaluated'],
                control_steps=meta['budget']['control_steps'],
                equal_action_alpha=alpha_info,
                fixed_check_max_error=max(row['value'] for row in checks if row['check'] == 'fixed_input'),
                closed_loop_checks_passed=all(row['passed'] for row in consistency_rows),
                reference_gates=ref_status,
            )
            # Parameter immutability and snapshot hashes.
            for name, actor in (('925k', actor925), ('1M', actor1m)):
                for key, value in actor.named_parameters():
                    require(torch.equal(value.detach(), before_state[name][key]), f'parameter changed: {name} {key}')
            for step, filename in ACTORS.items():
                r1a.verify(SOURCE / 'snapshots' / filename, fingerprints['snapshots/' + filename])
            meta['status'] = 'completed'
    except BaseException as exc:
        meta['status'] = 'failed'
        meta['error'] = str(exc)
        raise
    finally:
        if env is not None:
            env.close()
        if output.exists():
            meta['outputs'] = {path.name: sha(path) for path in sorted(output.iterdir())
                               if path.is_file() and path.name != 'audit.json'}
            (output / 'audit.json').write_text(json.dumps(meta, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
