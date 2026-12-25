"""SPEC-026. Compare first actions and whole policies on trusted local Hopper runs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from cmorl.hopper_trainer import HopperTrainer, resolve_stage
from cmorl.mo_hopper import DEFAULT_MODEL, OBJECTIVES, preference_vector
from scripts.probe_hopper_snapshots import PAIRS, SEEDS, digest, discounted, save_csv

EPS = 1e-6
OLD = 'forward_energy'


def snapshot(run, relative, audit):
    manifest = run / 'manifest.json'
    m = json.loads(manifest.read_text())
    hashes = {a['path']: a['sha256'] for a in m['artifacts']}
    if m['status'] != 'completed':
        raise ValueError(f'incomplete run: {run}')
    files = [relative, 'config.resolved.toml', 'evaluation/scalars.csv', 'summary.json']
    for name in files:
        if digest(run / name) != hashes[name]:
            raise ValueError(f'checksum mismatch: {run / name}')
    audit[str(run / relative)] = dict(manifest=digest(manifest), dirty=m['code']['dirty'],
                                     files={name: hashes[name] for name in files})
    return HopperTrainer.from_snapshot(run / relative)


@torch.no_grad()
def values(trainer, state, action, pref):
    inputs = [torch.from_numpy(v).unsqueeze(0) for v in (state, action, pref)]
    return [model(*inputs)[0].numpy().astype(float) for model in (trainer.q1, trainer.q2)]


@torch.no_grad()
def rollout(trainer, seed, pref, *, first=None, prefix=0, old=None):
    """Rebuild the physical initial state. Prefix actions use fresh observations each step."""
    if first is not None and prefix:
        raise ValueError('choose one first action or a policy prefix')
    env = type(trainer.env)(seed=seed)
    try:
        obs = env.reset()
        start = obs.copy()
        physical = np.concatenate([env.data.qpos, env.data.qvel])
        rewards, heights, effort = [], [], []
        while True:
            if not rewards and first is not None:
                action = first
            else:
                policy = old if len(rewards) < prefix else pref
                action = trainer.act(obs, policy, explore=False)
            if not (np.all(action >= env.action_low) and np.all(action <= env.action_high)):
                raise ValueError('invalid action')
            if not rewards:
                initial = action.copy()
            obs, reward, terminated, truncated, info = env.step(action)
            rewards.append(reward)
            heights.append(info['height'])
            effort.append(float(action @ action))
            if terminated or truncated:
                break
    finally:
        env.close()
    rewards = np.stack(rewards)
    totals = rewards.sum(axis=0, dtype=float)
    returns = discounted(rewards, trainer.config.gamma)
    if not np.all(np.isfinite(totals)):
        raise ValueError('nonfinite rollout')
    row = dict(reset_seed=seed, state_hash=hashlib.sha256(physical.tobytes()).hexdigest(),
               length=len(rewards), terminated=terminated, truncated=truncated,
               mean_height=mean(heights), mean_effort=mean(effort),
               **{f'a{i}': float(x) for i, x in enumerate(initial)},
               **dict(zip(OBJECTIVES, totals)),
               **{f'g_{name}': x for name, x in zip(OBJECTIVES, returns)},
               utility=totals @ pref, realized_w=returns @ pref)
    return row, start, initial


def compare(a, b):
    if a['state_hash'] != b['state_hash']:
        raise ValueError('unpaired initial states')
    row = dict(left=a['candidate'], right=b['candidate'],
               horizon='timeout' if a['truncated'] or b['truncated'] else 'terminal')
    real = a['realized_w'] - b['realized_w']
    row['delta_g'] = real
    for name in ('q1', 'q2'):
        diff = a[name + '_w'] - b[name + '_w']
        if not np.isfinite([real, diff]).all():
            raise ValueError('nonfinite comparison')
        row['delta_' + name] = diff
        row[name + '_correct'] = None if min(abs(diff), abs(real)) <= EPS else int(diff * real > 0)
    return row


def rank_summary(pairs, name, horizon):
    by_seed = {}
    ties = 0
    for row in pairs:
        if row['horizon'] != horizon:
            continue
        correct = row[name + '_correct']
        if correct is None:
            ties += 1
        else:
            by_seed.setdefault(row['reset_seed'], []).append(correct)
    return dict(critic=name, horizon=horizon, seeds=len(by_seed), ties=ties,
                comparable=sum(map(len, by_seed.values())), correct=sum(map(sum, by_seed.values())),
                agreement=mean(mean(x) for x in by_seed.values()) if by_seed else None)


def run_group(trainer, stage, pair, seeds, reference=None):
    w = preference_vector(resolve_stage(pair))
    z = preference_vector(resolve_stage(OLD))
    actions, pairs, policy_rows, local = [], [], [], []
    for seed in seeds:
        base, start, direct = rollout(trainer, seed, w)
        old = trainer.act(start, z, explore=False)
        key = dict(stage=stage, pair=pair, reset_seed=seed)
        if reference is not None:
            prev = reference[stage, pair, seed]
            for field in ('length', 'forward', 'energy', 'low', 'realized_w'):
                if abs(float(prev[field]) - base[field]) > 1e-6:
                    raise ValueError(f'baseline mismatch: {key}, {field}')
        group = []
        for name, action in [('direct', direct), ('old', old), ('zero', np.zeros_like(old)),
                             ('toward_old_1pct', direct + 0.01 * (old - direct))]:
            result = base if name == 'direct' else rollout(trainer, seed, w, first=action)[0]
            if result['state_hash'] != base['state_hash']:
                raise ValueError('state mismatch')
            row = dict(**key, candidate=name)
            row.update(result)
            for i, q in enumerate(values(trainer, start, action, w), 1):
                row[f'q{i}_w'] = q @ w
                row[f'q{i}_error'] = q @ w - result['realized_w']
                for j in resolve_stage(pair):
                    obj = OBJECTIVES[j]
                    row[f'q{i}_{obj}_pred'] = q[j]
                    row[f'q{i}_{obj}_error'] = q[j] - result['g_' + obj]
            if name.startswith('toward'):
                local.append({**key, **compare(row, group[0]), **row})
            else:
                group.append(row)
        actions.extend(group)
        pairs.extend({**key, **compare(a, b)} for a, b in combinations(group, 2))
        # Re-score each policy under w. Only a full continuation has a matching Q(s,a,z).
        for prefix in (0, 1, 5, 10, 'all'):
            if prefix in (0, 1):
                result = {k: group[int(prefix)][k] for k in base}
            else:
                n = trainer.env.max_episode_steps if prefix == 'all' else prefix
                result = rollout(trainer, seed, w, prefix=n, old=z)[0]
            if result['state_hash'] != base['state_hash']:
                raise ValueError('prefix state mismatch')
            # Q for the first action is already in actions.csv. A full old-policy
            # rollout has no single matching preference-conditioned value, so no
            # Q column is written here.
            policy_rows.append({**key, 'old_steps': prefix, **result})
    return actions, pairs, policy_rows, local


def write_table(path, rows):
    # Active objective columns differ across preferences.
    names = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True, help='prior probe directory')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if any(args.out.resolve().is_relative_to(p.resolve()) for p in (args.history, args.reference)):
        parser.error('use an independent output directory')
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    t0 = perf_counter()
    with (args.reference / 'episodes.csv').open() as f:
        reference = {(r['stage'], r['pair'], int(r['reset_seed'])): r for r in csv.DictReader(f)}
    sources, actions, pairs, policies, local, summary = {}, [], [], [], [], []
    for i in (2, 3):
        trainer = snapshot(args.history, f'snapshots/stage_{i}_{PAIRS[i-1]}.pt', sources)
        if trainer.stage_index != i - 1 or trainer.encountered != {0, 3, 4}:
            raise ValueError('expected a D3 parent')
        for pair in PAIRS[1:]:
            a, p, c, l = run_group(trainer, f'H{i}', pair, SEEDS, reference)
            actions.extend(a)
            pairs.extend(p)
            policies.extend(c)
            local.extend(l)
            for name in ('q1', 'q2'):
                for horizon in ('terminal', 'timeout'):
                    summary.append(dict(stage=f'H{i}', pair=pair, **rank_summary(p, name, horizon)))
        del trainer
    write_table(args.out / 'actions.csv', actions)
    write_table(args.out / 'local.csv', local)
    save_csv(args.out / 'rank-pairs.csv', pairs)
    save_csv(args.out / 'policies.csv', policies)
    save_csv(args.out / 'summary.csv', summary)
    audit = dict(sources=sources, script=digest(Path(__file__)), helper=digest(Path(__file__).with_name('probe_hopper_snapshots.py')),
                 xml=digest(DEFAULT_MODEL), reference=digest(args.reference / 'episodes.csv'),
                 eps=EPS, primary_episodes=len(actions), primary_steps=sum(r['length'] for r in actions),
                 extra_episodes=len(local)+sum(r['old_steps'] not in (0, 1) for r in policies),
                 extra_steps=sum(r['length'] for r in local)+sum(r['length'] for r in policies if r['old_steps'] not in (0, 1)),
                 seconds=perf_counter()-t0)
    (args.out / 'audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    print([r for r in summary if r['comparable']])


if __name__ == '__main__':
    main()
