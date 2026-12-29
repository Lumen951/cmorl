"""Offline structural controls on 925k inputs and stability of the logged shared run."""
from __future__ import annotations

import argparse
from copy import deepcopy
from itertools import groupby
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from cmorl.hopper_expansion import BRANCH_REQUEST, FrozenExpansionActor
from cmorl.mo_hopper_v2 import task_preference
from scripts import probe_hopper_925k as probe
from scripts.probe_hopper_925k_retrieval import R1A, R1A_AUDIT
from scripts.visualize_hopper_phase2b import ROOT, TASKS, read_csv, require, sha, write_csv

SEED = 925
BIAS = (0.125, -0.125, 0.125)


def stability(curve, logs):
    panels = {}
    for row in curve:
        step, task = int(row['env_step']), row['request']
        panel = panels.setdefault(step, {})
        require(task in TASKS and task not in panel and int(row['episodes']) == 32,
                'duplicate request or invalid panel')
        panel[task] = row
    windows = {int(r['env_steps']): r for r in logs}
    require(len(windows) == len(logs), 'duplicate log window')
    rows = []
    for step, p in sorted(panels.items()):
        require(set(p) == set(TASKS), 'missing request')
        span = [windows[t] for t in range(step - 20000, step + 1, 5000)]
        speed = float(p['B']['mean_speed_mps']) - float(p['A']['mean_speed_mps'])
        height = float(p['C']['mean_torso_height_m']) - float(p['A']['mean_torso_height_m'])
        counts = {t: int(p[t]['success_count']) for t in TASKS}
        row = dict(step=step, **counts, speed_gap=speed, height_gap=height,
                   joint=probe.gates(counts.values(), speed, height))
        for t in TASKS:
            row[t + '_full'] = int(p[t]['healthy_full_count'])
            require(0 <= counts[t] <= row[t + '_full'] <= 32, 'invalid counts')
            row[t + '_steps'] = sum(round(5000 * float(w['behavior_fraction_' + t])) for w in span)
        require(sum(row[t + '_steps'] for t in TASKS) == 25000, 'inconsistent exposure')
        rows.append(row)
    return rows


def history(rows):
    flags = [r['joint'] for r in rows]
    result = {'joint_steps': [r['step'] for r in rows if r['joint']],
              'longest_streak': max((len(list(g)) for passed, g in groupby(flags) if passed), default=0)}
    for task in TASKS:
        passed = [r['step'] for r in rows if r[task] >= 26]
        result[task] = {'base_passes': len(passed), 'first': min(passed, default=None),
                        'last': max(passed, default=None), 'steps': sum(r[task + '_steps'] for r in rows)}
    return result


@torch.no_grad()
def compare(actor, later, obs, prefs, tasks):
    """Use identical batch shapes in every comparison, including the mixed batch."""
    expanded = FrozenExpansionActor(actor).eval()
    frozen = deepcopy(actor).requires_grad_(False)
    stressed = deepcopy(expanded)
    stressed.branch.output.bias.copy_(obs.new_tensor(BIAS))
    n = len(obs)
    extra = min(256, n)
    x = torch.cat([obs, obs[:extra]])
    w = torch.cat([prefs, prefs.new_tensor(BRANCH_REQUEST).expand(extra, -1)])
    reference = actor(x, w)
    require(torch.isfinite(reference).all(), 'nonfinite reference')
    rows = []
    for label, model in [('frozen', frozen), ('inserted', expanded), ('bias_test', stressed),
                         ('historical_1M', later)]:
        out = model(x, w)
        require(torch.isfinite(out).all(), f'nonfinite actions: {label}')
        delta = out - reference
        for task in (*TASKS, 'D'):
            if task == 'D' and label == 'historical_1M':
                continue
            diff = delta[n:] if task == 'D' else delta[:n][tasks == task]
            changed = int((diff != 0).any(dim=1).sum())
            require(len(diff) > 0, f'empty request: {task}')
            if label == 'bias_test' and task == 'D':
                require(changed > 0, 'branch was not exercised')
            elif label != 'historical_1M':
                require(changed == 0, f'unexpected drift: {label}/{task}')
            rows.append(dict(model=label, task=task, samples=len(diff), changed=changed,
                             max_abs=float(diff.abs().max()),
                             rms_full_range=float(((diff / (actor.action_high - actor.action_low))
                                                   .square().mean()).sqrt())))
    sizes = {name: sum(p.numel() for p in module.parameters())
             for name, module in [('base', actor), ('branch', expanded.branch)]}
    return rows, sizes


def run(output: Path):
    probe.check_output(output)
    torch.set_num_threads(1)
    actors, _, _, hashes, manifest = probe.inputs()
    probe.verify(R1A / 'audit.json', R1A_AUDIT)
    audit = json.loads((R1A / 'audit.json').read_text())
    require(audit['status'] == 'completed' and audit['training_updates'] == 0, 'invalid R1a audit')
    probe.verify(R1A / 'reference.npz', audit['outputs']['reference.npz'])
    with np.load(R1A / 'reference.npz') as archive:
        obs, prefs = torch.from_numpy(archive['obs']), torch.from_numpy(archive['preference'])
        tasks, stored = archive['task'], torch.from_numpy(archive['action'])
    require(len(tasks) == len(obs) == audit['reference_steps'] == 47822 and set(tasks) == set(TASKS),
            'incomplete reference')
    for t in TASKS:
        require((prefs[tasks == t] == torch.as_tensor(task_preference(t))).all(), 'preference mismatch')
    with torch.no_grad():
        rounding = float((actors[925000](obs, prefs) - stored).abs().max())
    require(rounding <= 5e-5, 'reference mismatch')
    torch.manual_seed(SEED)
    actions, sizes = compare(actors[925000], actors[1000000], obs, prefs, tasks)
    curve = stability(read_csv(probe.SOURCE / 'evaluation/dev_curve.csv'),
                      read_csv(probe.SOURCE / 'train/scalars.csv'))
    require([r['step'] for r in curve] == list(range(25000, 1500001, 25000)), 'incomplete history')
    files = ['src/cmorl/hopper_expansion.py', 'scripts/check_hopper_expansion.py',
             'scripts/probe_hopper_925k.py', 'scripts/probe_hopper_925k_retrieval.py',
             'scripts/visualize_hopper_phase2b.py']
    meta = dict(source=str(probe.SOURCE.relative_to(ROOT)), hashes=hashes, r1a_audit=R1A_AUDIT,
                reference_sha256=audit['outputs']['reference.npz'], versions=manifest['versions'],
                commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT)),
                code_sha256={name: sha(ROOT / name) for name in files},
                seed=SEED, request=BRANCH_REQUEST, test_bias=BIAS, parameters=sizes,
                reference_roundoff=rounding, history=history(curve), environment_steps=0,
                training_updates=0, status='completed')
    output.mkdir()
    write_csv(output / 'actions.csv', actions)
    write_csv(output / 'history.csv', curve)
    meta['outputs'] = {name: sha(output / name) for name in ('actions.csv', 'history.csv')}
    with (output / 'audit.json').open('x') as handle:
        json.dump(meta, handle, indent=2, allow_nan=False)
    print(meta['history'], sizes)
    for row in actions:
        print(row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
