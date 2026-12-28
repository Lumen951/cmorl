"""Read-only SPEC-027 2A audit. Load only the project's own trusted local runs."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
from statistics import mean, median

from train import resolve

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ('score', 'length', 'distance_m', 'speed_mps')


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    with path.open('x', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify_inputs(run, algo):
    m = json.loads((run / 'manifest.json').read_text())
    cfg = json.loads((run / 'config.resolved.json').read_text())
    require(m['status'] == 'completed' and m == json.loads((run / 'summary.json').read_text()), 'incomplete run')
    require(cfg == resolve(algo), 'not the seed 201 development protocol')
    for pkg, expected in m['versions'].items():
        require(version(pkg) == expected, pkg)
    for base, key in [(ROOT, 'code'), (run, 'artifacts')]:
        for name, sha in m[key].items():
            with (base / name).open('rb') as f:
                require(hashlib.file_digest(f, 'sha256').hexdigest() == sha, name)
    required = {'config.resolved.json', 'evaluation/episodes.csv', 'evaluation/scalars.csv',
                'train/scalars.csv', 'snapshots/check_replay.pkl'}
    required.update(f'snapshots/step_{step}.zip' for step in range(100000, 1000001, 100000))
    require(required <= m['artifacts'].keys(), 'missing artifact')
    train = read_csv(run / 'train/scalars.csv')
    require(len(train) == 200, 'training log length')
    for i, row in enumerate(train, 1):
        step = i * 5000
        updates = max(0, step - 10000) // cfg['n_envs']
        require(int(row['step']) == int(row['replay']) == step and int(row['critic_updates']) == updates
                and int(row['actor_updates']) == updates // cfg['kwargs'].get('policy_delay', 1), row)
    require(all(float(train[-1][k]) == v for k, v in m['progress'].items()), 'manifest progress')
    return m, cfg


def audit_panels(run, m, cfg):
    groups = defaultdict(dict)
    for r in read_csv(run / 'evaluation/episodes.csv'):
        key = r['panel'], int(r['step'])
        seed, length = int(r['seed']), int(r['length'])
        require(seed not in groups[key], (key, seed))
        require({r['terminated'], r['truncated']} <= {'True', 'False'}, r)
        term = r['terminated'] == 'True'
        require(0 < length <= 1000 and (length == 1000) == (r['truncated'] == 'True') and (term or length == 1000), r)
        x, effort = float(r['distance_m']), float(r['effort'])
        require(0 <= effort <= 3 * length and abs(x - .008 * length * float(r['speed_mps'])) < 1e-7, r)
        require(abs(float(r['score']) - (125*x + length - int(term) - .001*effort)) < 1e-6, r)
        groups[key][seed] = r
    scalars = read_csv(run / 'evaluation/scalars.csv')
    require(len(scalars) == len(groups) == 204, 'missing or extra panels')
    stats = {}
    for s in scalars:
        key = s['panel'], int(s['step'])
        require(key in groups and key not in stats, key)
        group = groups[key]
        require(set(group) == set(cfg['dev' if key[0] == 'dev' else 'check']) and int(s['episodes']) == len(group), key)
        rows = list(group.values())
        n_full = sum(r['terminated'] == 'False' and float(r['distance_m']) > 0 for r in rows)
        require(int(s['full_forward']) == n_full, key)
        means = {k: mean(float(r[k]) for r in rows) for k in FIELDS}
        require(all(abs(float(s[k]) - v) < 1e-7 for k,v in means.items()), key)
        stats[key] = dict(panel=key[0], step=key[1], episodes=len(rows), **means, full_forward=n_full)
    dev = [stats['dev', i] for i in range(5000, 1000001, 5000)]
    best = max(dev, key=lambda s: s['score'])
    require(m['best'] == best, 'best must come from development data')
    checks = {}
    for name, step in [('zero', 0), ('check', 100000), ('best', best['step']), ('final', 1000000)]:
        require(stats[name, step] == m['best_check' if name == 'best' else name], name)
        checks[name] = groups[name, step]
    return dev, checks


def fluctuations(dev):
    # Descriptive only: leave a perfect panel, then find the next perfect panel.
    # Right-censored drops have no recovery step (never impute a duration).
    events = []
    for prev, cur in zip(dev, dev[1:]):
        if prev['full_forward'] == 50 and cur['full_forward'] < 50:
            events.append(dict(start=cur['step'], min_full=cur['full_forward'],
                               entry_loss=prev['score'] - cur['score'], return_step=None, recovery_steps=None))
        if events and events[-1]['return_step'] is None:
            e = events[-1]
            e['min_full'] = min(e['min_full'], cur['full_forward'])
            if cur['full_forward'] == 50:
                e.update(return_step=cur['step'], recovery_steps=cur['step']-e['start'])
    return events


def terminal_flags(height, angle, rest):
    flags = []
    if not .7 < height < math.inf:
        flags.append('height')
    if not -.2 < angle < .2:
        flags.append('angle')
    if not all(-100 < v < 100 for v in rest):
        flags.append('state')
    return '+'.join(flags) or 'time_limit'


def replay(run, m, cfg, checks):
    import gymnasium as gym
    import numpy as np
    import torch
    from stable_baselines3 import SAC, TD3

    torch.set_num_threads(1)
    algo = SAC if cfg['algo'] == 'sac' else TD3
    records = []
    with closing(gym.make('Hopper-v5')) as env:
        for panel, group in checks.items():
            step = int(next(iter(group.values()))['step'])
            name = f'snapshots/step_{step}.zip'
            if step:
                require(name in m['artifacts'], name)
            model = algo.load(run / name, device='cpu') if step else None
            for seed, row in group.items():
                obs, info = env.reset(seed=seed)
                x0 = float(info['x_position'])
                total = effort = peak = 0.
                for length in range(1, 1001):
                    action = model.predict(obs, deterministic=True)[0] if step else np.zeros(3, dtype=np.float32)
                    require(env.action_space.contains(action), (name, seed, length))
                    obs, score, term, trunc, info = env.step(action)
                    total += float(score)
                    effort += float(action @ action)
                    peak = max(peak, float(np.max(np.abs(action))))
                    if term or trunc:
                        break
                distance = float(info['x_position']) - x0
                z, angle = map(float, env.unwrapped.data.qpos[1:3])
                cause = terminal_flags(z, angle, env.unwrapped.state_vector()[2:])
                require((cause != 'time_limit') == bool(term), (panel, seed, cause))
                require((str(term), str(trunc), str(length)) == (row['terminated'], row['truncated'], row['length'])
                        and abs(total - float(row['score'])) < 1e-6 and abs(distance - float(row['distance_m'])) < 1e-7
                        and abs(effort - float(row['effort'])) < 1e-6, (panel, seed, 'replay mismatch'))
                records.append(dict(**row, cause=cause, final_z=z, final_angle=angle, peak_action=peak,
                                    effort_per_step=effort/length))
    return records


def report(dev, checks, records, events):
    panels = {}
    for name in checks:
        rows = [r for r in records if r['panel'] == name]
        panels[name] = dict(causes=dict(Counter(r['cause'] for r in rows)),
                            peak=max(r['peak_action'] for r in rows),
                            effort_per_step=mean(r['effort_per_step'] for r in rows),
                            mean_effort=mean(float(r['effort']) for r in rows),
                            **{k:mean(float(r[k]) for r in rows) for k in FIELDS},
                            full_forward=sum(r['cause']=='time_limit' and float(r['distance_m'])>0 for r in rows))
    pairs = Counter()
    for seed, final in checks['final'].items():
        for panel in ('best','zero','check'):
            diff = float(final['score']) - float(checks[panel][seed]['score'])
            pairs[panel + ('_higher_than_final' if diff<0 else '_equal' if diff==0 else '_lower_than_final')] += 1
    recoveries = [e['recovery_steps'] for e in events if e['return_step'] is not None]
    return dict(panels=panels, paired=dict(pairs), first_perfect=next((s['step'] for s in dev if s['full_forward']==50),None),
                perfect=sum(s['full_forward']==50 for s in dev), drops=len(events), drops_to_zero=sum(e['min_full']==0 for e in events),
                recovered=len(recoveries), median_recovery=median(recoveries) if recoveries else None,
                last_100k_perfect=sum(s['full_forward']==50 for s in dev[-20:]),
                last_100k_full=sum(s['full_forward'] for s in dev[-20:]),
                last_100k_score=mean(s['score'] for s in dev[-20:]),
                last_100k_range=[min(s['score'] for s in dev[-20:]), max(s['score'] for s in dev[-20:])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algo', choices=['sac','td3'], required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    require(args.out.resolve().parent == (ROOT/'runs').resolve(), 'use new directory under runs/')
    require(not args.out.exists(), 'destination exists')
    m, cfg = verify_inputs(args.run, args.algo)
    dev, checks = audit_panels(args.run, m, cfg)
    events = fluctuations(dev)
    records = replay(args.run, m, cfg, checks)
    result = report(dev, checks, records, events)
    result.update(source=str(args.run), inputs=len(m['artifacts']), code=len(m['code']),
                  best_step=m['best']['step'], replayed=len(records), progress=m['progress'])
    args.out.mkdir(exist_ok=False)
    save_csv(args.out/'replay.csv', records)
    save_csv(args.out/'curve.csv',dev)
    if events:
        save_csv(args.out/'drops.csv',events)
    with (args.out/'audit.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
