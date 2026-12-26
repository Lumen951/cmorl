"""SPEC-027. Read-only paired D3 evaluation. Use only trusted local runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from cmorl.mo_hopper import DEFAULT_MODEL, OBJECTIVES, preference_vector
from scripts.eval_hopper_fixed_panel import PROFILE_PAIRS, PROFILE_WEIGHTS, digest, write_csv
from scripts.rank_hopper_actions import rollout, snapshot

CALIBRATION = tuple(range(9400, 9432))
HOLDOUT = tuple(range(9500, 9532))
# Exploratory mean-speed bands in m/s. These do not measure speed tracking.
BANDS = {'stationary': (-0.1, 0.1), 'slow': (0.75, 1.25), 'fast': (1.75, 2.25)}
MIN_RATE = 0.8


def source(root, seed, stage):
    pair = PROFILE_PAIRS[(stage - 1) % 3][0]
    if seed == 102:
        run = 'hopper-d3-age3m-history-s102'
    elif seed == 101 and stage <= 3:
        run = 'hopper-d3-history-s101'
    elif seed == 101:
        run = f"hopper-d3-age3m-s{stage}-{pair.replace('_', '-')}-500k-s101"
    else:
        raise ValueError('unknown D3 history')
    return root / run, f'snapshots/stage_{stage}_{pair}.pt'


def load_parent(root, seed, stage, audit):
    run, relative = source(root, seed, stage)
    model = snapshot(run, relative, audit)
    pair = PROFILE_PAIRS[(stage - 1) % 3][1]
    expected = {0, 3} if stage == 1 else {0, 3, 4}
    if (model.config.seed != seed or model.stage_index != stage - 1
            or model.stats.env_steps != stage * 500_000 or model.encountered != expected
            or tuple(model.visible_objectives) != pair):
        raise ValueError(f'unexpected training history: {run / relative}')
    if seed == 101 and stage > 3:
        previous, name = source(root, seed, stage - 1)
        restored = json.loads((run / 'summary.json').read_text())['restored_snapshot']
        if Path(restored).resolve() != (previous / name).resolve():
            raise ValueError(f'wrong parent: {run}')
    audit[str(run / relative)].update(seed=seed, stage=stage, env_steps=model.stats.env_steps,
                                     critic_updates=model.stats.critic_updates,
                                     actor_updates=model.stats.actor_updates,
                                     reward_updates=model.stats.reward_updates)
    model.actor.eval()
    return model


def panel(common):
    """Grid on common objectives only. Both ages share canonical vertex labels."""
    candidates, requests, seen = {}, [], set()
    for name, pair in PROFILE_PAIRS:
        if not set(pair) <= common:
            continue
        for weight in PROFILE_WEIGHTS:
            pref = preference_vector(pair, weight)
            if pref.tobytes() in seen:
                continue
            seen.add(pref.tobytes())
            label = f'{name}_{round(weight * 100):02d}'
            candidates[label] = pref
            if weight == 0.5 or (name == 'forward_energy' and weight == 0.7):
                requests.append(label)
    if not requests:
        raise ValueError('no common request')
    return candidates, requests


def measure(model, seed, pref):
    row, _, _ = rollout(model, seed, pref)
    # Invert the native forward reward; the action cost uses the same bounded actions.
    steps = row['length']
    speed = (row['forward'] / steps - 1 + 2e-4 * row['mean_effort']) / 1.5
    distance = speed * model.env.dt * steps
    return dict(row, speed_mps=speed, distance_m=distance,
                effort_per_m=row['mean_effort'] * steps / distance if distance > 0.1 else None)


def success(row, band):
    low, high = BANDS[band]
    return (row['length'] == 500 and not row['terminated']
            and low <= row['speed_mps'] <= high)


def summarize(data, candidates, requests, calibration, holdout):
    """Choose one condition per request on calibration, then score paired holdout rows."""
    seeds = (*calibration, *holdout)
    if not calibration or not holdout or len(set(seeds)) != len(seeds):
        raise ValueError('need disjoint, nonempty sets of unique reset seeds')
    if set(data) != set(candidates) or any(set(rows) != set(seeds) for rows in data.values()):
        raise ValueError('incomplete candidate panel')
    for seed in seeds:
        if len({rows[seed]['state_hash'] for rows in data.values()}) != 1:
            raise ValueError('unpaired starts')

    def average(label, score, split):
        return mean(score(data[label][seed]) for seed in split)

    choices, scores, bands = [], {}, {}
    for target in requests:
        weights = candidates[target]

        def utility(row):
            return sum(float(w) * row[name] for w, name in zip(weights, OBJECTIVES) if w)

        # Prefer direct on exact ties, then the fixed grid order.
        selected = max(candidates, key=lambda z: (average(z, utility, calibration), z == target))
        rows = []
        for seed in holdout:
            direct = utility(data[target][seed])
            available = utility(data[selected][seed])
            rows.append(dict(target=target, selected=selected, reset_seed=seed,
                             direct=direct, available=available, gap=available - direct,
                             uniform=mean(utility(by_seed[seed]) for by_seed in data.values())))
        choices.extend(rows)
        scores[target] = dict(selected=selected, **{
            key: mean(row[key] for row in rows) for key in ('direct', 'available', 'gap', 'uniform')})
    for band in BANDS:
        def hit(row):
            return int(success(row, band))

        selected = max(candidates, key=lambda z: average(z, hit, calibration))
        rate = average(selected, hit, holdout)
        bands[band] = dict(selected=selected, calibration=average(selected, hit, calibration),
                           holdout=rate, covered=rate >= MIN_RATE)
    return choices, scores, bands


def compare(young, old):
    y_scores, y_bands = young
    o_scores, o_bands = old
    before = {k for k, v in y_bands.items() if v['covered']}
    after = {k for k, v in o_bands.items() if v['covered']}
    return dict(k_young=len(before), k_old=len(after), retained=sorted(before & after),
                lost=sorted(before - after), gained=sorted(after - before),
                old_minus_young={target: {key: o_scores[target][key] - values[key]
                                         for key in ('direct', 'available', 'gap', 'uniform')}
                                 for target, values in y_scores.items()})


def evaluate(root, out, calibration=CALIBRATION, holdout=HOLDOUT):
    started = perf_counter()
    inputs, results, starts, episodes, choices, grids = {}, {}, {}, [], [], {}
    if out is not None:
        for seed in (101, 102):
            for stage in range(1, 7):
                if out.resolve().is_relative_to(source(root, seed, stage)[0].resolve()):
                    raise ValueError('use an independent output directory')
        out.mkdir(parents=True, exist_ok=False)
    for seed in (101, 102):
        for phase in (1, 2, 3):
            stages = (phase, phase + 3)
            models = [load_parent(root, seed, stage, inputs) for stage in stages]
            candidates, requests = panel(models[0].encountered & models[1].encountered)
            grids[phase] = {label: pref.tolist() for label, pref in candidates.items()}
            if out is None:
                del models
                continue
            summaries = []
            for stage, model in zip(stages, models):
                data = {z: {} for z in candidates}
                for split, seeds in (('calibration', calibration), ('holdout', holdout)):
                    for reset in seeds:
                        for z, pref in candidates.items():
                            row = measure(model, reset, pref)
                            if starts.setdefault(reset, row['state_hash']) != row['state_hash']:
                                raise ValueError('initial state changed across snapshots')
                            data[z][reset] = row
                            episodes.append(dict(train_seed=seed, stage=stage, split=split, z=z, **row))
                paired, scores, bands = summarize(data, candidates, requests, calibration, holdout)
                choices.extend(dict(train_seed=seed, stage=stage, **row) for row in paired)
                summaries.append((scores, bands))
                results[f'{seed}/H{stage}'] = dict(scores=scores, speed_bands=bands)
                print(f'seed {seed} H{stage} complete', flush=True)
            results[f'{seed}/H{phase}-H{phase+3}'] = compare(*summaries)
            del model, models
    audit = dict(sources=inputs, grids=grids, calibration=calibration, holdout=holdout,
                 speed_bands=BANDS, min_rate=MIN_RATE, xml=digest(DEFAULT_MODEL),
                 code={p: digest(Path(p)) for p in (__file__, 'scripts/eval_hopper_fixed_panel.py',
                       'scripts/rank_hopper_actions.py', 'scripts/probe_hopper_snapshots.py',
                       'src/cmorl/mo_hopper.py', 'src/cmorl/hopper_trainer.py',
                       'src/cmorl/hopper_policy.py', 'uv.lock')},
                 episodes=len(episodes), choices=len(choices), seconds=perf_counter() - started)
    if out is not None:
        write_csv(out / 'episodes.csv', episodes)
        write_csv(out / 'choices.csv', choices)
        for name, payload in [('summary', results), ('audit', audit)]:
            (out / f'{name}.json').write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-only', action='store_true', help='verify inputs without rolling out')
    mode.add_argument('--out', type=Path, help='new evaluation directory outside source runs')
    args = parser.parse_args()
    torch.set_num_threads(1)
    audit = evaluate(Path('runs'), args.out)
    print(json.dumps(dict(snapshots=len(audit['sources']), episodes=audit['episodes'],
                          choices=audit['choices'], grids=[len(g) for g in audit['grids'].values()])))


if __name__ == '__main__':
    main()
