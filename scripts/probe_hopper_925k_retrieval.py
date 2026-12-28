"""R1b: frozen-actor preference retrieval for the 925k contrast objects.

Run as python -m scripts.probe_hopper_925k_retrieval. Calibration and holdout
seeds are disjoint. Choices are written and hashed before holdout is evaluated,
so no holdout result can influence the selected preference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
import subprocess

import numpy as np
import torch

from cmorl.mo_hopper_v2 import MOHopperV2Env, RewardV2Config, TARGET_SPEED, V2_OBJECTIVES, task_preference
from scripts import probe_hopper_925k as r1a
from scripts.visualize_hopper_phase2b import ROOT, TASKS, read_csv, require, sha, write_csv

RUNS = ROOT / 'runs'
SOURCE = RUNS / 'hopper-phase2b-shared-s202-20261227'
R1A = RUNS / 'hopper-925k-r1a-20261228'
R1A_AUDIT = 'd7e0195efd41602e3085347c85cb66b67503166930b73efc394c738d120a3bf3'
CAL = tuple(range(32000, 32032))
HOLD = tuple(range(32100, 32132))
LAMBDAS = (.05, .15, .30)
BASES = {'A': (.5, 0., .5, 0., 0.), 'B': (0., .5, .5, 0., 0.),
         'C': (.5, 0., 0., .5, 0.)}
OBJECTS = ('step_925000', 'step_1000000', 'late_+0.100', 'hidden1_+0.100')
SLOTS = tuple(V2_OBJECTIVES)
SOURCES = ('direct', 'seen', 'extended')


def preferences():
    items, seen = [], {}
    for name, weights in BASES.items():
        seen[weights] = name
        items.append(dict(input=name, preference=weights, kind='seen'))
    for first in TASKS:
        for second in TASKS:
            if first == second:
                continue
            for weight in LAMBDAS:
                vector = tuple(round((1 - weight) * a + weight * b, 12)
                               for a, b in zip(BASES[first], BASES[second]))
                require(vector not in seen, f'duplicate preference {first}>{second}@{weight:g}')
                seen[vector] = True
                items.append(dict(input=f'{first}>{second}@{weight:.2f}', preference=vector, kind='mixed'))
    require(len(items) == 21 and len({item['input'] for item in items}) == 21,
            'wrong preference grid')
    require(all(abs(sum(item['preference']) - 1) < 1e-12 and item['preference'][4] == 0
                for item in items), 'grid must sum to one and keep jump at zero')
    return items


def drift_rms(delta, tasks, task):
    return float(np.sqrt(np.mean(delta[tasks == task] ** 2)))


def objects(actors):
    base = actors[925000]
    origin = r1a.parameters(base)
    late = r1a.diff(actors[1000000], origin)
    first = {n: v for n, v in late.items() if n.startswith(r1a.LAYERS['hidden1'])}
    return {'step_925000': base, 'step_1000000': actors[1000000],
            'late_+0.100': r1a.perturb(base, late, .1),
            'hidden1_+0.100': r1a.perturb(base, first, .1)}


def check_objects(objs):
    require(sha(R1A / 'audit.json') == R1A_AUDIT, 'R1a audit changed')
    recorded_audit = json.loads((R1A / 'audit.json').read_text())
    require(recorded_audit['status'] == 'completed' and recorded_audit['training_updates'] == 0
            and recorded_audit['episodes'] == 3360 and recorded_audit['candidates'] == 35
            and recorded_audit['endpoint_checks'] == 288 and recorded_audit['overlap_checks'] == 1056,
            'R1a incomplete')
    for name in ('episodes.csv', 'directions.csv', 'action_drift.csv', 'reference.npz'):
        require(sha(R1A / name) == recorded_audit['outputs'][name], 'R1a output changed: ' + name)
    recorded = {row['candidate']: row for row in read_csv(R1A / 'directions.csv')}
    origin = r1a.parameters(objs['step_925000'])
    for name in OBJECTS[1:]:
        delta = r1a.diff(objs[name], origin)
        require(abs(r1a.norm(delta) - float(recorded[name]['l2'])) <= 1e-9
                and abs(r1a.norm(delta) / r1a.norm(origin) - float(recorded[name]['relative_l2'])) <= 1e-12,
                f'{name} differs from the R1a displacement')
    with np.load(R1A / 'reference.npz') as archive:
        obs, preference, stored, tasks = (archive['obs'], archive['preference'],
                                          archive['action'], archive['task'])
    require(len(obs) == recorded_audit['reference_steps'] == 47822, 'reference samples changed')
    inputs, preferences_t = torch.as_tensor(obs), torch.as_tensor(preference)
    with torch.no_grad():
        base = objs['step_925000'](inputs, preferences_t).numpy()
        require(np.abs(base - stored).max() <= 5e-5, '925k batched actions changed')
        widths = (objs['step_925000'].action_high - objs['step_925000'].action_low).numpy()
        drift = {(row['candidate'], row['task'], row['phase']): row
                 for row in read_csv(R1A / 'action_drift.csv')}
        for name in OBJECTS[1:]:
            delta = (objs[name](inputs, preferences_t).numpy().astype(float) - base) / widths
            for task in TASKS:
                require(abs(drift_rms(delta, tasks, task) - float(drift[name, task, 'all']['rms'])) <= 1e-9,
                        f'{name} {task} differs from the R1a action drift')


def check_panels():
    for path in sorted((ROOT / 'configs').glob('*.toml')):
        text = path.read_text()
        for seed in (CAL[0], CAL[-1], HOLD[0], HOLD[-1]):
            require(str(seed) not in text, f'{path.name} already registers panel seed {seed}')
    env = MOHopperV2Env(reward=RewardV2Config(), seed=CAL[0])
    try:
        seen = {}
        for seed in CAL + HOLD + tuple(range(10000, 10032)) + tuple(range(10100, 10132)):
            env.reset(seed=seed)
            key = env.data.qpos.tobytes() + env.data.qvel.tobytes()
            require(key not in seen, f'initial state duplicates seed {seen.get(key)}: {seed}')
            seen[key] = seed
    finally:
        env.close()
    return len(seen)


def trajectory(object_name, input_name, seed, returns, speeds, heights, distance,
               length, limit, dt, term, trunc, cause):
    full = bool(trunc and not term and length == limit)
    row = dict(object=object_name, input=input_name, reset_seed=seed, length=length,
               healthy_full=full, terminated=term, truncated=trunc, termination_cause=cause,
               distance_m=distance, mean_speed_mps=distance / (length * dt),
               mean_torso_height_m=mean(heights))
    for slot, value in zip(SLOTS, returns):
        row['reward_' + slot] = float(value)
    for task in TASKS:
        target_speed = TARGET_SPEED[task]
        mae = mean(abs(value - target_speed) for value in speeds)
        target = target_speed * dt * limit
        row[task + '_mean_abs_speed_error_mps'] = mae
        row[task + '_weighted_return'] = float(returns @ task_preference(task))
        row[task + '_base_success'] = r1a.score(full, mae, distance, target)
        row[task + '_mae_margin'] = .3 - mae
        row[task + '_distance_margin'] = distance - .75 * target
    return row


def episode(env, actor, preference, object_name, input_name, seed):
    pref = torch.as_tensor(np.asarray(preference), dtype=torch.float32).unsqueeze(0)
    obs = env.reset(seed=seed)
    initial_x = float(env.data.qpos[0])
    returns = np.zeros(5, dtype=np.float64)
    speeds, heights = [], []
    term = trunc = False
    for _ in range(env.max_episode_steps):
        action = actor(torch.as_tensor(obs).unsqueeze(0), pref).squeeze(0).numpy()
        obs, reward, term, trunc, info = env.step(action)
        returns += reward
        speeds.append(info['speed'])
        heights.append(info['height'])
        if term or trunc:
            break
    cause = 'time_limit'
    if term:
        flags = []
        if env.data.qpos[1] <= .4:
            flags.append('height')
        if np.any(np.abs(env.data.qpos[2:6]) >= np.pi / 2):
            flags.append('angle')
        cause = '+'.join(flags) or 'other'
    return trajectory(object_name, input_name, seed, returns, speeds, heights,
                      float(env.data.qpos[0]) - initial_x, len(speeds), env.max_episode_steps,
                      env.dt, bool(term), bool(trunc), cause)


def selection(panel, object_name, task, source, allowed, vectors, order):
    stats = []
    for name in allowed:
        rows = panel[name]
        require([int(row['reset_seed']) for row in rows] == list(CAL), 'unpaired calibration panel')
        stats.append(dict(input=name,
                          successes=sum(bool(row[task + '_base_success']) for row in rows),
                          mean_return=mean(row[task + '_weighted_return'] for row in rows)))
    passing = [entry for entry in stats if entry['successes'] >= 26]
    pool = passing or stats
    best = max(entry['mean_return'] for entry in pool)
    tied = [entry for entry in pool if entry['mean_return'] >= best - 1e-6]
    if any(entry['input'] == task for entry in tied):
        chosen = next(entry for entry in tied if entry['input'] == task)
    else:
        request = np.asarray(task_preference(task))
        chosen = min(tied, key=lambda entry: (
            round(float(np.abs(request - np.asarray(vectors[entry['input']])).sum()), 9),
            order[entry['input']]))
    return dict(object=object_name, task=task, source=source, input=chosen['input'],
                input_preference=','.join(f'{value:g}' for value in vectors[chosen['input']]),
                successes=chosen['successes'], mean_return=chosen['mean_return'],
                qualified=bool(passing), candidates=len(allowed))


def holdout_inputs(picks):
    names = list(TASKS)
    for task in TASKS:
        require(picks['seen'][task]['input'] in TASKS, 'seen choice outside the direct panel')
        name = picks['extended'][task]['input']
        if name not in names:
            names.append(name)
    require(len(names) <= 6, 'too many holdout inputs')
    return names


def bootstrap(values, seed=925, draws=10000):
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(array), size=(draws, len(array)))
    means = array[index].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate(object_name, panels, picks, vectors, reference):
    a_rows = panels['A']
    a_speed = mean(row['mean_speed_mps'] for row in a_rows)
    a_height = mean(row['mean_torso_height_m'] for row in a_rows)
    a_gate = sum(bool(row['A_base_success']) for row in a_rows) >= 26
    direct_rows = {task: panels[task] for task in TASKS}
    ref_count = {task: sum(bool(row[task + '_base_success']) for row in reference[task]) for task in TASKS}
    ref_return = {task: mean(row[task + '_weighted_return'] for row in reference[task]) for task in TASKS}
    out = []
    for task in TASKS:
        direct = direct_rows[task]
        for source in SOURCES:
            input_name = task if source == 'direct' else picks[source][task]['input']
            rows = panels[input_name]
            require([int(row['reset_seed']) for row in rows] == list(HOLD),
                    f'wrong holdout panel: {object_name} {input_name}')
            successes = sum(bool(row[task + '_base_success']) for row in rows)
            mean_return = mean(row[task + '_weighted_return'] for row in rows)
            success_gain = [int(bool(row[task + '_base_success'])) - int(bool(base[task + '_base_success']))
                            for row, base in zip(rows, direct)]
            return_gain = [row[task + '_weighted_return'] - base[task + '_weighted_return']
                           for row, base in zip(rows, direct)]
            return_low, return_high = bootstrap(return_gain)
            success_low, success_high = bootstrap(success_gain)
            if task == 'B':
                gap = mean(row['mean_speed_mps'] for row in rows) - a_speed
                threshold, cross = .5, gap >= .5
            elif task == 'C':
                gap = mean(row['mean_torso_height_m'] for row in rows) - a_height
                threshold, cross = -.1, gap <= -.1
            else:
                gap = threshold = cross = None
            out.append(dict(object=object_name, task=task, source=source, input=input_name,
                            input_preference=','.join(f'{value:g}' for value in vectors[input_name]),
                            same_as_direct=input_name == task, successes=successes,
                            healthy_full=sum(bool(row['healthy_full']) for row in rows),
                            angle=sum('angle' in row['termination_cause'] for row in rows),
                            length=mean(row['length'] for row in rows), weighted_return=mean_return,
                            mean_abs_speed_error_mps=mean(
                                row[task + '_mean_abs_speed_error_mps'] for row in rows),
                            distance_m=mean(row['distance_m'] for row in rows),
                            torso_height_m=mean(row['mean_torso_height_m'] for row in rows),
                            mean_speed_mps=mean(row['mean_speed_mps'] for row in rows),
                            gate=successes >= 26,
                            successes_delta=successes - sum(
                                bool(row[task + '_base_success']) for row in direct),
                            return_delta=mean_return - mean(
                                row[task + '_weighted_return'] for row in direct),
                            return_ci_low=return_low, return_ci_high=return_high,
                            success_ci_low=success_low, success_ci_high=success_high,
                            rescued=sum(gain > 0 for gain in success_gain),
                            lost=sum(gain < 0 for gain in success_gain),
                            cross_gap=gap, cross_threshold=threshold, cross_ok=cross,
                            direct_a_gate=a_gate, reference_object='step_925000',
                            vs_reference_successes=successes - ref_count[task],
                            vs_reference_return=mean_return - ref_return[task]))
    return out


def mapping_row(object_name, source, lookup):
    rows = {task: lookup[object_name, task, source] for task in TASKS}
    speed, height = rows['B']['cross_gap'], rows['C']['cross_gap']
    joint = (bool(rows['A']['direct_a_gate'])
             and all(rows[task]['successes'] >= 26 for task in TASKS)
             and speed >= .5 and height <= -.1)
    return dict(object=object_name, source=source,
                A_input=rows['A']['input'], B_input=rows['B']['input'], C_input=rows['C']['input'],
                A_successes=rows['A']['successes'], B_successes=rows['B']['successes'],
                C_successes=rows['C']['successes'], speed_gap=speed, height_gap=height,
                direct_a_gate=rows['A']['direct_a_gate'], joint_pass=bool(joint))


def run(output):
    r1a.check_output(output)
    torch.set_num_threads(1)
    actors, _, _, fingerprints, recorded = r1a.inputs()
    objs = objects(actors)
    check_objects(objs)
    states = check_panels()
    grid = preferences()
    names = [item['input'] for item in grid]
    vectors = {item['input']: item['preference'] for item in grid}
    order = {name: index for index, name in enumerate(names)}
    origin = r1a.parameters(objs['step_925000'])
    scripts = [Path(__file__).resolve(), ROOT / 'scripts/probe_hopper_925k.py',
               ROOT / 'scripts/visualize_hopper_phase2b.py']
    meta = dict(status='running', source=str(SOURCE.relative_to(ROOT)),
                r1a=str(R1A.relative_to(ROOT)), hashes=fingerprints, r1a_audit=R1A_AUDIT,
                code_sha256={str(path.relative_to(ROOT)): sha(path) for path in scripts},
                commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT)),
                versions=recorded['versions'], config=recorded['config'],
                objects={name: dict(l2=r1a.norm(r1a.diff(actor, origin)),
                                    relative_l2=r1a.norm(r1a.diff(actor, origin)) / r1a.norm(origin))
                         for name, actor in objs.items()},
                inputs=dict(count=len(grid), names=names, jump_weight_zero=True),
                calibration_seeds=list(CAL), holdout_seeds=list(HOLD), initial_states=states,
                training_updates=0, calibration_episodes=0, holdout_episodes=0, control_steps=0)
    output.mkdir()
    env = MOHopperV2Env(reward=RewardV2Config(), seed=CAL[0])
    calibration, holdout_rows, held = [], [], {}
    try:
        with torch.no_grad():
            calibrated = {}
            for object_name in OBJECTS:
                for input_name in names:
                    rows = [episode(env, objs[object_name], vectors[input_name],
                                    object_name, input_name, seed) for seed in CAL]
                    calibrated[object_name, input_name] = rows
                    calibration += rows
                    meta['calibration_episodes'] += len(rows)
                    meta['control_steps'] += sum(row['length'] for row in rows)
                    print('cal', object_name, input_name,
                          *(sum(bool(row[task + '_base_success']) for row in rows) for task in TASKS),
                          flush=True)
            chosen = {}
            for object_name in OBJECTS:
                panel = {name: calibrated[object_name, name] for name in names}
                for task in TASKS:
                    for source in ('seen', 'extended'):
                        allowed = list(TASKS) if source == 'seen' else names
                        chosen[object_name, task, source] = selection(
                            panel, object_name, task, source, allowed, vectors, order)
            write_csv(output / 'calibration.csv', calibration)
            write_csv(output / 'choices.csv',
                      [chosen[object_name, task, source] for object_name in OBJECTS
                       for task in TASKS for source in ('seen', 'extended')])
            meta['choices_sha256'] = sha(output / 'choices.csv')
            for object_name in OBJECTS:
                picks = {source: {task: chosen[object_name, task, source] for task in TASKS}
                         for source in ('seen', 'extended')}
                inputs = holdout_inputs(picks)
                panels = {}
                for input_name in inputs:
                    rows = [episode(env, objs[object_name], vectors[input_name],
                                    object_name, input_name, seed) for seed in HOLD]
                    panels[input_name] = rows
                    holdout_rows += rows
                    meta['holdout_episodes'] += len(rows)
                    meta['control_steps'] += sum(row['length'] for row in rows)
                held[object_name] = (panels, picks, inputs)
                print('holdout', object_name, inputs, flush=True)
        require(sha(output / 'choices.csv') == meta['choices_sha256'], 'choices changed after freeze')
        require(len(calibration) == meta['calibration_episodes'] == 2688, 'calibration budget')
        require(len({(row['object'], row['input'], row['reset_seed'])
                     for row in calibration}) == 2688, 'duplicate calibration rows')
        require(len(holdout_rows) == meta['holdout_episodes'] and len(holdout_rows) <= 768
                and len({(row['object'], row['input'], row['reset_seed'])
                         for row in holdout_rows}) == len(holdout_rows), 'holdout budget')
        require(all(3 <= len(held[name][2]) <= 6 for name in OBJECTS), 'holdout input count')
        require(meta['control_steps'] <= 1728000, 'control-step budget')
        for step, filename in r1a.FILES.items():
            r1a.verify(SOURCE / 'snapshots' / filename, fingerprints['snapshots/' + filename])
        write_csv(output / 'holdout.csv', holdout_rows)
        reference = {task: held['step_925000'][0][task] for task in TASKS}
        summary = []
        for object_name in OBJECTS:
            panels, picks, _ = held[object_name]
            summary += evaluate(object_name, panels, picks, vectors, reference)
        write_csv(output / 'holdout_summary.csv', summary)
        lookup = {(row['object'], row['task'], row['source']): row for row in summary}
        write_csv(output / 'mapping.csv', [mapping_row(object_name, source, lookup)
                                           for object_name in OBJECTS for source in SOURCES])
        meta.update(status='completed', holdout_inputs={name: held[name][2] for name in OBJECTS},
                    outputs={path.name: sha(path) for path in output.iterdir() if path.is_file()})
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
