"""R1a: frozen Phase 2B actor contrasts. Run as python -m scripts.probe_hopper_925k."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import platform
from statistics import mean
import subprocess

import gymnasium
import numpy as np
import torch

from cmorl.hopper_phase2b import load_actor_from_snapshot
from cmorl.mo_hopper import DEFAULT_MODEL
from cmorl.mo_hopper_v2 import MOHopperV2Env, RewardV2Config, TARGET_SPEED, task_preference
from scripts.visualize_hopper_phase2b import ROOT, TASKS, audit, read_csv, require, sha, write_csv

RUNS = ROOT / 'runs'
SOURCE = RUNS / 'hopper-phase2b-shared-s202-20261227'
OLD = RUNS / 'hopper-925k-probe-20261228'
MANIFEST = '24e897f7d80cecae850799db8e8b530c7b71437cda13bfe82c68797f2422b6e6'
PROBE = '592fdf5a6d3046e88dbf0d1546576d51e64a851ca821ae73fc6e70de7afc6f69'
FILES = {750000: 'step_0750000.pt', 925000: 'best_dev.pt', 1000000: 'step_1000000.pt'}
SEEDS = tuple(range(10000, 10032))
ALPHAS = (-.1, -.025, .025, .1)
LAYERS = {'hidden1': 'net.0.', 'hidden2': 'net.2.', 'output': 'net.4.'}
METRICS = ('distance_m', 'weighted_return', 'mean_abs_speed_error_mps')


def verify(path, expected):
    require(sha(path) == expected, f'hash mismatch: {path}')


def check_output(path):
    require(not path.is_symlink() and path.resolve().parent == RUNS.resolve(),
            'output must be a direct child of runs')
    if path.exists():
        raise FileExistsError(path)


def inputs():
    verify(SOURCE / 'manifest.json', MANIFEST)
    m = audit(SOURCE)
    c = m['config']
    require(m['task'] == c['task'] == 'shared' and m['progress']['step'] == c['steps'] == 1500000
            and m['dev_best']['step'] == 925000 and c['dev_seeds'] == list(SEEDS)
            and c['request_tasks'] == list(TASKS) and c['seed'] == 202, 'wrong run or panel')
    require(c['reward_version'] == 'cmorl-mo-hopper-phase2b-v6'
            and c['reward'] == RewardV2Config().to_dict(), 'wrong reward')
    require(platform.python_version() == m['versions']['python']
            and gymnasium.__version__ == m['versions']['gymnasium'], 'runtime mismatch')
    verify(DEFAULT_MODEL, m['model_xml_sha256'])
    fingerprints = {'manifest.json': MANIFEST, 'xml': m['model_xml_sha256'], **m['code_sha256']}
    fingerprints.update({name: v['sha256'] for name, v in m['artifacts'].items()})
    actors = {}
    for step, filename in FILES.items():
        rel = 'snapshots/' + filename
        verify(SOURCE / rel, m['artifacts'][rel]['sha256'])
        actor, state = load_actor_from_snapshot(SOURCE / rel)
        require(state['stats']['env_steps'] == step and state['config'] == c['trainer']
                and state['reward_config'] == c['reward'] and list(state['tasks']) == list(TASKS)
                and list(state['visible_mask']) == [True, True, True, True, False], filename)
        require(actor.meta == dict(obs_dim=11, action_dim=3, preference_dim=5, hidden_dim=256,
                                   layers=2, action_low=[-2, -2, -4], action_high=[2, 2, 4])
                and actor.action_high.tolist() == [2, 2, 4] and actor.action_low.tolist() == [-2, -2, -4]
                and all(torch.isfinite(t).all() for t in actor.parameters()), 'actor mismatch')
        actors[step] = actor
    previous = {}
    if OLD.exists():
        verify(OLD / 'probe.py', PROBE)
        old = json.loads((OLD / 'audit.json').read_text())
        require(old['manifest_sha256'] == MANIFEST and old['script_sha256'] == PROBE, 'wrong probe')
        for filename in ('episodes.csv', 'audit.json', 'probe.py'):
            fingerprints['previous/' + filename] = sha(OLD / filename)
        for row in read_csv(OLD / 'episodes.csv'):
            key = (row['direction'], float(row['alpha']), row['task'], int(row['reset_seed']))
            require(key not in previous, f'duplicate previous row: {key}')
            previous[key] = row
        require(len(previous) == old['episodes'] == 2496, 'incomplete previous probe')
    dev = {}
    for row in read_csv(SOURCE / 'evaluation/dev_episodes.csv'):
        key = (int(row['env_step']), row['task'], int(row['reset_seed']))
        if key[0] in FILES:
            require(key not in dev, f'duplicate endpoint row: {key}')
            dev[key] = row
    require(len(dev) == 288, 'expected 288 endpoint episodes')
    return actors, dev, previous, fingerprints, m


def norm(tensors, prefix=''):
    return sum(float(t.double().square().sum()) for n, t in tensors.items() if n.startswith(prefix)) ** .5


def match(source, target):
    size = norm(source)
    require(size > 0 and target > 0, 'unnormalizable direction: zero norm; do not resample')
    return {n: v * (target / size) for n, v in source.items()}


def directions(early, late):
    require(norm(late) > 0, 'unnormalizable late direction')
    yield 'late', late
    yield 'early', match(early, norm(late))
    for label, prefix in LAYERS.items():
        yield label, {n: v for n, v in late.items() if n.startswith(prefix)}
    for seed in (11, 22, 33):
        rng = torch.Generator().manual_seed(seed)
        noise = {n: torch.randn(v.shape, generator=rng) for n, v in late.items()}
        for n, d in noise.items():
            require(d.norm() > 0 and late[n].norm() > 0, f'unnormalizable random_{seed}: {n}')
            d.mul_(late[n].norm() / d.norm())  # Match the historical float32 construction exactly.
        yield f'random_{seed}', noise


def parameters(actor):
    return {n: v.detach() for n, v in actor.named_parameters()}


def diff(actor, origin):
    return {n: v - origin[n] for n, v in parameters(actor).items()}


def perturb(base, delta, alpha):
    actor = deepcopy(base)
    with torch.no_grad():
        for n, v in actor.named_parameters():
            if n in delta:
                v.copy_(v + alpha * delta[n])
    return actor


def candidates(actors):
    base = actors[925000]
    origin = parameters(base)
    for step in (925000, 750000, 1000000):  # Record the reference once, before any contrasts.
        yield f'step_{step}', 'endpoint', None, actors[step], step
    for name, delta in directions(diff(actors[750000], origin), diff(actors[1000000], origin)):
        for a in ALPHAS:
            yield f'{name}_{a:+.3f}', name, a, perturb(base, delta, a), None


def check_episode(row, expected):
    for key in ('task', 'reset_seed', 'length', 'termination_cause', 'base_success', 'healthy_full'):
        require(str(row[key]) == str(expected[key]), f"{row['candidate']} {row['task']} {row['reset_seed']}: {key}")
    errors = [abs(row[k] - float(expected[k])) for k in METRICS]
    require(all(x <= 1e-6 for x in errors), f"{row['candidate']} replay differences: {errors}")
    return max(errors)


def score(full, mae, distance, target):
    return full and mae <= .3 and distance >= .75 * target


def phases(contact):
    # 0 airborne, 1 first observed contact after air, 2 continuing contact.
    labels = np.zeros(len(contact), dtype=np.int8)
    labels[contact] = 2
    labels[1:][contact[1:] & ~contact[:-1]] = 1
    return labels


def episode(env, actor, task, seed, name):
    pref = task_preference(task)
    pt = torch.as_tensor(pref).unsqueeze(0)
    obs = env.reset(seed=seed)
    initial_x = float(env.data.qpos[0])
    rewards = np.zeros(5, dtype=np.float64)
    speeds, heights, states, actions, contacts = [], [], [], [], []
    contact = env._has_ground_contact()
    for _ in range(env.max_episode_steps):
        action = actor(torch.as_tensor(obs).unsqueeze(0), pt).squeeze(0).numpy()
        states.append(obs)
        actions.append(action)
        contacts.append(contact)
        obs, r, term, trunc, info = env.step(action)
        contact = info['ground_contact']
        speeds.append(info['speed'])
        heights.append(info['height'])
        rewards += r
        if term or trunc:
            break
    length = len(states)
    full = bool(trunc and not term and length == 500)
    cause = 'time_limit'
    if term:
        flags = []
        if env.data.qpos[1] <= .4:
            flags.append('height')
        if np.any(np.abs(env.data.qpos[2:6]) >= np.pi / 2):
            flags.append('angle')
        cause = '+'.join(flags) or 'other'
    target = TARGET_SPEED[task] * env.dt * env.max_episode_steps
    mae = mean(abs(v - TARGET_SPEED[task]) for v in speeds)
    distance = float(env.data.qpos[0]) - initial_x
    row = dict(candidate=name, task=task, reset_seed=seed, length=length, healthy_full=full,
               terminated=term, truncated=trunc, termination_cause=cause,
               base_success=score(full, mae, distance, target), weighted_return=float(rewards @ pref),
               mean_abs_speed_error_mps=mae, mean_speed_mps=distance / (length * env.dt),
               distance_m=distance, mean_torso_height_m=mean(heights),
               length_margin=length - 500, mae_margin=.3 - mae, distance_margin=distance - .75 * target)
    trace = dict(obs=np.asarray(states), action=np.asarray(actions), contact=np.asarray(contacts, dtype=bool),
                 preference=np.tile(pref, (length, 1)), reset_seed=np.full(length, seed),
                 task=np.full(length, task), step=np.arange(length))
    trace['phase'] = phases(trace['contact'])
    return row, trace


def gates(counts, speed, height):
    return min(counts) >= 26 and speed >= .5 and height <= -.1


def summarize(name, group, alpha, actor, origin, rows):
    delta = diff(actor, origin)
    result = dict(candidate=name, direction=group, alpha=alpha, layer=group if group in LAYERS else 'all',
                  l2=norm(delta), relative_l2=norm(delta) / norm(origin))
    for label, prefix in LAYERS.items():
        result[label + '_l2'] = norm(delta, prefix)
        result[label + '_relative_l2'] = norm(delta, prefix) / norm(origin, prefix)
    for task in TASKS:
        panel = [r for r in rows if r['task'] == task]
        require([r['reset_seed'] for r in panel] == list(SEEDS), 'unpaired panel')
        causes = Counter(r['termination_cause'] for r in panel)
        result[task] = sum(r['base_success'] for r in panel)
        result[task + '_margin'] = result[task] - 26
        result[task + '_full'] = sum(r['healthy_full'] for r in panel)
        result[task + '_full_rate'] = result[task + '_full'] / len(panel)
        for cause in ('angle', 'height', 'height+angle', 'other'):
            result[task + '_' + cause] = causes[cause]
        for key in (*METRICS, 'length', 'mean_speed_mps', 'mean_torso_height_m', 'mae_margin', 'distance_margin'):
            result[task + '_' + key] = mean(r[key] for r in panel)
    speed = result['B_mean_speed_mps'] - result['A_mean_speed_mps']
    height = result['C_mean_torso_height_m'] - result['A_mean_torso_height_m']
    result.update(speed_gap=speed, height_gap=height, speed_margin=speed - .5, height_margin=-.1 - height,
                  passed=gates([result[t] for t in TASKS], speed, height))
    return result


def drift_metrics(d):
    if not len(d):
        return dict(n_steps=0, rms=None, p95=None, maximum=None)
    return dict(n_steps=len(d), rms=float(np.sqrt(np.mean(d ** 2))),
                p95=float(np.percentile(np.abs(d), 95)), maximum=float(np.max(np.abs(d))))


def paired_posture(ref, other):
    # Same clock, NOT same state: track path separation around first reference touchdown.
    hits = np.flatnonzero(ref['phase'] == 1)
    t = int(hits[0]) if len(hits) else None
    result = {'ref_touch_step': t}
    for dt in (-5, 0, 5, 20, 50, 100):
        val = None
        if t is not None and 0 <= t + dt < min(len(ref['obs']), len(other['obs'])):
            a = ref['obs'][t + dt, 1:5].astype(float)
            b = other['obs'][t + dt, 1:5].astype(float)
            val = float(np.sqrt(np.mean((a - b) ** 2)))
        result[f'angle_rms_{dt:+d}'] = val
    return result


def drift(name, actor, reference, base_actions, rows):
    obs, pref = torch.as_tensor(reference['obs']), torch.as_tensor(reference['preference'])
    action = actor(obs, pref).numpy()
    widths = (actor.action_high - actor.action_low).numpy()
    d = (action.astype(float) - base_actions) / widths
    out = []
    for task in TASKS:
        mask = reference['task'] == task
        for i, label in enumerate(('air', 'touch', 'support', 'all')):
            selected = mask if label == 'all' else mask & (reference['phase'] == i)
            out.append(dict(candidate=name, task=task, phase=label, **drift_metrics(d[selected])))
        for row in rows:
            if row['task'] == task:
                subset = mask & (reference['reset_seed'] == row['reset_seed'])
                row['fixed_action_rms'] = drift_metrics(d[subset])['rms']
    return out


def run(output):
    check_output(output)
    torch.set_num_threads(1)
    actors, dev, old, fingerprints, m = inputs()
    scripts = [Path(__file__).resolve(), ROOT / 'scripts/visualize_hopper_phase2b.py',
               ROOT / 'scripts/plot_hopper_phase2a.py', ROOT / 'src/cmorl/hopper_trainer.py']
    meta = dict(status='running', source=str(SOURCE.relative_to(ROOT)), hashes=fingerprints,
                code_sha256={str(p.relative_to(ROOT)): sha(p) for p in scripts},
                commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT)),
                parent_git=m['git'], versions=m['versions'], config=m['config'], training_updates=0,
                seeds=SEEDS, coefficients=ALPHAS, random_seeds=[11, 22, 33], torch_threads=1,
                action_scale='full range [4,4,8]; pooled components; batched baseline',
                phases=['air', 'touch', 'support'], reference='step_925000, pre-action, evaluation only',
                endpoint_checks=0, overlap_checks=0, max_error=0., episodes=0, control_steps=0)
    output.mkdir()
    all_rows, summaries, drifts, refs = [], [], [], {}
    env = MOHopperV2Env(reward=RewardV2Config(), seed=SEEDS[0])
    try:
        with torch.no_grad():
            for name, group, alpha, actor, step in candidates(actors):
                if step is None:
                    require(meta['endpoint_checks'] == 288, 'endpoints not verified')
                rows = []
                for task in TASKS:
                    for seed in SEEDS:
                        key = task, seed
                        row, trace = episode(env, actor, task, seed, name)
                        meta['episodes'] += 1
                        meta['control_steps'] += row['length']
                        if step is not None:
                            err = check_episode(row, dev[step, task, seed])
                            meta['max_error'] = max(meta['max_error'], err)
                            meta['endpoint_checks'] += 1
                        if step == 925000:
                            refs[key] = trace
                        require(np.array_equal(refs[key]['obs'][0], trace['obs'][0]), 'initial state mismatch')
                        row.update(paired_posture(refs[key], trace))
                        rows.append(row)
                summaries.append(summarize(name, group, alpha, actor, parameters(actors[925000]), rows))
                all_rows.append(rows)
                print(name, *(summaries[-1][t] for t in TASKS), summaries[-1]['passed'], flush=True)
                if step == 925000:
                    reference = {k: np.concatenate([t[k] for t in refs.values()]) for k in trace}
                    np.savez_compressed(output / 'reference.npz', **reference)
                    base_actions = actors[925000](torch.as_tensor(reference['obs']),
                                                  torch.as_tensor(reference['preference'])).numpy()
                    meta['batch_max_abs_roundoff'] = float(np.abs(base_actions - reference['action']).max())
                    meta['reference_steps'] = len(base_actions)
                drifts.extend(drift(name, actor, reference, base_actions, rows))
                if old:
                    # Check old-probe overlap only AFTER all three endpoints have passed.
                    overlap = []
                    if step == 1000000:
                        overlap = [('chord', 0., all_rows[0]), ('chord', 1., rows)]
                    elif group == 'late' and alpha != -.025:
                        overlap = [('chord', alpha, rows)]
                    elif group.startswith('random_') and abs(alpha) == .1:
                        overlap = [(group, alpha, rows)]
                    for label, a, panel in overlap:
                        for r in panel:
                            err = check_episode(r, old[label, a, r['task'], r['reset_seed']])
                            meta['max_error'] = max(meta['max_error'], err)
                            meta['overlap_checks'] += 1
        flat = [r for panel in all_rows for r in panel]
        require(len({s['candidate'] for s in summaries}) == len(summaries) == 35
                and len(flat) == 3360 and len(drifts) == 420 and meta['control_steps'] <= 1680000,
                'unexpected evaluation budget')
        require(not old or meta['overlap_checks'] == 1056, 'incomplete overlap')
        for n, filename in FILES.items():
            verify(SOURCE / 'snapshots' / filename, fingerprints['snapshots/' + filename])
        write_csv(output / 'episodes.csv', flat)
        write_csv(output / 'directions.csv', summaries)
        write_csv(output / 'action_drift.csv', drifts)
        meta.update(status='completed', candidates=len(summaries),
                    outputs={p.name: sha(p) for p in output.iterdir() if p.is_file()})
    except BaseException as exc:
        meta.update(status='failed', error=str(exc))
        raise
    finally:
        env.close()
        (output / 'audit.json').write_text(json.dumps(meta, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
