"""Retrospective SPEC-026 check. Local trusted snapshots only, no online updates."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch

from cmorl.hopper_trainer import resolve_stage
from cmorl.mo_hopper import DEFAULT_MODEL, OBJECTIVES, preference_vector
from scripts.probe_hopper_snapshots import (PAIRS, SEEDS, TEACHERS, digest, episode,
                                            fit_probe, save_csv)
from scripts.rank_hopper_actions import rollout, snapshot, values

JUMP = 'energy_jump'
PANEL = range(9300, 9316)


def area(points):
    """Time average under linear interpolation, without extrapolating to zero."""
    points = sorted(points)
    if len(points) < 2 or len({x for x, _ in points}) != len(points):
        raise ValueError('need distinct observations')
    return sum((b-a)*(y+x)/2 for (a, x), (b, y) in zip(points, points[1:])) / (points[-1][0]-points[0][0])


def utility(row, pair, prefix=''):
    return mean(float(row[prefix + OBJECTIVES[i]]) for i in resolve_stage(pair))


def select(rows, target, cutoff=9308):
    """Choose one fixed conditioning vector by calibration returns, never holdout returns."""
    groups = {}
    for row in rows:
        if row['reset_seed'] < cutoff:
            groups.setdefault(row['policy'], []).append(utility(row, target))
    return max(groups, key=lambda policy: mean(groups[policy]))


def grid(trainer, stage, after):
    # Three old edges including endpoints. Identical vertex preferences share rollouts.
    result = []
    for seed in PANEL:
        cache = {}
        for pair in (*PAIRS, JUMP):
            for i in ([5] if pair == JUMP else range(11)):
                pref = preference_vector(resolve_stage(pair), i/10)
                if pref.tobytes() not in cache:
                    row, state, act = rollout(trainer, seed, pref)
                    # Do not use estimates for unseen objectives or unseen policy conditions.
                    pred = {}
                    if after or pair != JUMP:
                        for k, vec in enumerate(values(trainer, state, act, pref), 1):
                            pred.update({f'q{k}_{OBJECTIVES[j]}': vec[j] for j in trainer.encountered})
                    cache[pref.tobytes()] = row, pred
                row, pred = cache[pref.tobytes()]
                result.append(dict(stage=stage, steps=25000 if after else 0, pair=pair,
                                   weight=i/10, policy=f'{pair}-{i}', **row, **pred))
    return result


def heldout(rows, after):
    output = []
    for target in (*PAIRS, JUMP):
        # At step zero the novel condition is allowed only as a direct new-task baseline.
        pool = [r for r in rows if after or r['pair'] != JUMP or target == JUMP]
        chosen = select(pool, target)
        for seed in PANEL[8:]:
            by_name = {r['policy']: r for r in pool if r['reset_seed'] == seed}
            if len({r['state_hash'] for r in by_name.values()}) != 1:
                raise ValueError('non-identical starts')
            direct = by_name[target+'-5']
            candidates = {'direct': direct, 'calibrated': by_name[chosen]}
            if after or target != JUMP:
                for k in ('q1_', 'q2_'):
                    candidates[k+'choice'] = max(by_name.values(), key=lambda r: utility(r, target, k))
            for rule, row in candidates.items():
                output.append(dict(stage=row['stage'], steps=row['steps'], target=target,
                                   reset_seed=seed, rule=rule, policy=row['policy'],
                                   length=row['length'], utility=utility(row, target),
                                   discounted=utility(row, target, 'g_'),
                                   dominates=all(row[OBJECTIVES[i]] > direct[OBJECTIVES[i]]
                                                 for i in resolve_stage(target))))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('history', 'h2', 'h3', 'reference', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    if any(args.out.resolve().is_relative_to(p.resolve()) for p in (args.history, args.h2, args.h3, args.reference)):
        parser.error('use an independent output directory')
    args.out.mkdir(parents=True, exist_ok=False)
    t0 = perf_counter()
    torch.set_num_threads(1)
    sources, fit, held = {}, [], []
    for i, pair in enumerate(PAIRS, 1):
        model = snapshot(args.history, f'snapshots/stage_{i}_{pair}.pt', sources)
        for condition in (PAIRS[:1] if i == 1 else PAIRS):
            for seed in SEEDS:
                _, x = episode(model, f'H{i}', condition, seed)
                (fit if seed < 9212 else held).append(x)
        del model
    data = torch.cat(fit + held)
    n_train = sum(map(len, fit))
    panel_hash = hashlib.sha256(data.numpy().tobytes()).hexdigest()
    reference = json.loads((args.reference / 'audit.json').read_text())
    if panel_hash != reference['panel_sha256'] or n_train != reference['fit_rows']:
        raise ValueError('changed probe inputs')
    rows, predictions, choices, scores = [], [], [], []
    for i, branch in [(2, args.h2), (3, args.h3)]:
        parent_path = f'snapshots/stage_{i}_{PAIRS[i-1]}.pt'
        parent = snapshot(args.history, parent_path, sources)
        summary = json.loads((branch / 'summary.json').read_text())
        stage = f'H{i}'
        if (Path(summary['restored_snapshot']).resolve() != (args.history / parent_path).resolve()
                or summary['trained_steps'] != 25000 or parent.encountered != {0, 3, 4}):
            raise ValueError('unexpected parent or budget')
        ratios = []
        for teacher in TEACHERS:
            curve = fit_probe(parent, stage, data, n_train, 'jump', teacher, 1, 'retain', 1.0)
            predictions.extend(curve)
            ratios.append(area([(r['update'], r['held_ratio']) for r in curve]))
        before = grid(parent, stage, False)
        config = parent.config
        del parent
        child = snapshot(branch, 'snapshots/final.pt', sources)
        if (child.config != config or child.visible_objectives != resolve_stage(JUMP)
                or child.encountered != {0, 1, 3, 4} or child.stage_index != i):
            raise ValueError('unexpected branch')
        after = grid(child, stage, True)
        del child
        rows.extend(before + after)
        choices.extend(heldout(before, False) + heldout(after, True))
        u0, u25 = [mean(r['utility'] for r in group if r['pair'] == JUMP) for group in (before, after)]
        # Existing logs only have rolling 5-episode panels. Keep these estimates separate.
        periodic = {}
        with (branch / 'evaluation/scalars.csv').open() as f:
            for r in csv.DictReader(f):
                periodic.setdefault(int(r['stage_step']), {}).setdefault(r['metric'], float(r['value']))
        points = [(t, utility(periodic[t], JUMP, 'return/')) for t in (5000, 10000, 15000, 20000, 25000)]
        scores.append(dict(stage=stage, teacher_areas=ratios, probe=median(ratios), u0=u0, u25=u25,
                           gain=u25-u0, rolling_5k_25k=area(points),
                           mixed_gain_0_5_10_25=area([(0,u0),*points[:2],(25000,u25)])-u0))
    with (args.out / 'grid.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    save_csv(args.out / 'choices.csv', choices)
    save_csv(args.out / 'jump-probe.csv', predictions)
    audit = dict(sources=sources, panel_hash=panel_hash, scores=scores, xml=digest(DEFAULT_MODEL),
                 scripts={p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name('rank_hopper_actions.py'),
                          Path(__file__).with_name('probe_hopper_snapshots.py'))}, seconds=perf_counter()-t0)
    (args.out / 'audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(scores)


if __name__ == '__main__':
    main()
