"""Audit and pair FTN boundary runs and optional checkpoint refits by training seed."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import tomllib

from cmorl.analysis import write_table
from cmorl.tracking import config_digest


def audit(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    config = tomllib.loads((root / 'config.resolved.toml').read_text())
    if manifest['status'] != 'completed' or config_digest(config) != manifest['config_sha256']:
        raise ValueError(f'Incomplete run or configuration mismatch in {root}')
    for item in manifest['artifacts']:
        with (root / item['path']).open('rb') as f:
            digest = sha256()
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != item['sha256']:
            raise ValueError(f"Changed file in {root}: {item['path']}")
    return config


def measure(branch):
    curve = [branch['initial_loss'], *branch['per_update_loss']]
    if (len(curve) != branch['updates'] + 1 or curve[-1] != branch['final_loss']
            or not all(math.isfinite(x) and x >= 0 for x in curve)):
        raise ValueError('Invalid branch curve')
    def mean(values):
        return sum((a + b) / 2 for a, b in zip(values, values[1:])) / (len(values) - 1)
    average = mean(curve)
    if not math.isclose(average, branch['time_average_loss'], rel_tol=1e-12):
        raise ValueError('Integrated loss disagrees with run')
    return dict(initial=curve[0], average=average, second_half=mean(curve[branch['updates']//2:]), final=curve[-1])


def collect(roots):
    rows, pairs, panels, seen = [], [], {}, set()
    signature = None
    for root in roots:
        config = audit(root)
        teacher = config['diagnostics']['seed']
        seed = config['seed']
        settings = {k: v for k, v in config.items() if k not in ('seed', 'recording', 'refit', 'diagnostics')}
        stages = config.get('refit', {}).get('stages', [0, 1, 2, 3, 4, 5])
        if signature is not None and signature != settings:
            raise ValueError('Mixed online settings')
        signature = settings
        if (teacher, seed) in seen:
            raise ValueError('Duplicate teacher and seed')
        seen.add((teacher, seed))
        by_stage = {}
        with (root / 'evaluation/diagnostics.jsonl').open() as handle:
            for line in handle:
                record = json.loads(line)
                if record.get('type') not in ('avalanche_fitting', 'checkpoint_refit'):
                    continue
                stage = record['stage_index'] + 1 if record['environment_step'] else 0
                result = record['result']
                if (stage in by_stage or result['preference_sequence_length'] != 2
                        or result['seed'] != teacher or record['environment_step'] != stage * config['steps_per_stage']):
                    raise ValueError(f'Inconsistent measurement in {root}')
                by_stage[stage] = {}
                for name, branch in result['branches'].items():
                    metrics = measure(branch)
                    by_stage[stage][name] = metrics
                    rows.append(dict(run=root.name, seed=seed, teacher=teacher, stage=stage, branch=name,
                                     updates=branch['updates'], **metrics))
                match = (result['panel']['panel_sha256'], result['panel']['teacher_sha256'],
                         by_stage[stage]['zero_heads_new_adam']['initial'])
                if panels.setdefault(teacher, match) != match:
                    raise ValueError('Panel, teacher or starting error changed')
        if set(by_stage) != set(stages) or not {1, 5} <= set(stages):
            raise ValueError(f'Missing stage or paired endpoint in {root}')
        for name, early in by_stage[1].items():
            late = by_stage[5][name]
            pairs.append(dict(seed=seed, teacher=teacher, branch=name, phase1=early['average'],
                              phase5=late['average'], **{f'delta_{k}': late[k] - early[k] for k in early}))
    if len({row['updates'] for row in rows}) != 1:
        raise ValueError('Mixed fitting budgets')
    return rows, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    rows, pairs = collect(args.runs)
    args.output.mkdir(parents=True, exist_ok=False)
    write_table(args.output / 'boundaries.csv', rows)
    write_table(args.output / 'paired.csv', pairs)
    for row in pairs:
        if row['branch'] == 'zero_heads_new_adam':
            print(row)


if __name__ == '__main__':
    main()
