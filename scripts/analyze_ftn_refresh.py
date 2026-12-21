"""Audit SPEC-018 output and report paired, seed-weighted descriptive results."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from cmorl.analysis import write_table

METRICS = ('heldout_auc', 'final_heldout_mse', 'old_output_mse_final')


def analyze(source, output):
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest['status'] != 'completed' or manifest['environment_interactions'] != 0:
        raise ValueError('Expected a completed bounded probe')
    for name, expected in manifest['artifacts'].items():
        if sha256((source / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Changed result {name}')
    protocol = json.loads((source / 'protocol.json').read_text())
    for case in protocol:
        if sha256(Path(case['checkpoint']).read_bytes()).hexdigest() != case['checkpoint_sha256']:
            raise ValueError('Changed source checkpoint')
        if set(case['train_replay_indices']) & set(case['heldout_replay_indices']):
            raise ValueError('Replay-index leakage')
        for layer, actions in case['actions'].items():
            if Counter(actions['routed'].values()) != Counter(actions['random_routed'].values()):
                raise ValueError('Action dose mismatch')
    with (source / 'summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    cases = defaultdict(dict)
    for row in rows:
        key = tuple(int(row[k]) for k in ('seed', 'stage', 'layer'))
        if row['arm'] in cases[key]:
            raise ValueError('Duplicate arm')
        cases[key][row['arm']] = row
    expected_cases = {(s, p, l) for s in manifest['independent_training_seeds'] for p in manifest['stages'] for l in manifest['layers']}
    if set(cases) != expected_cases:
        raise ValueError('Missing cases')
    paired, seed_rows = [], []
    for key, arms in sorted(cases.items()):
        if set(arms) != {'none', 'parameters_only', 'state_only', 'both', 'routed', 'random_routed'}:
            raise ValueError('Missing arms')
        seed, stage, layer = key
        for a, b in (('routed', 'random_routed'), ('routed', 'none'), ('routed', 'both'),
                     ('routed', 'state_only'), ('state_only', 'both')):
            paired.append(dict(seed=seed, stage=stage, layer=layer, comparison=a+'-'+b,
                               **{k: float(arms[a][k]) - float(arms[b][k]) for k in METRICS}))
        for k in METRICS:
            best = min(('none', 'parameters_only', 'state_only', 'both'), key=lambda a: float(arms[a][k]))
            paired.append(dict(seed=seed, stage=stage, layer=layer, comparison='routed-best_uniform_'+k,
                               **{m: (float(arms['routed'][m]) - float(arms[best][m]) if m == k else '') for m in METRICS}))
        for arm in ('none', 'state_only'):
            if float(arms[arm]['event_max_abs_q_change']) != 0:
                raise ValueError('State-only changed output before fitting')
        if arms['parameters_only']['event_mean_abs_q_change'] != arms['both']['event_mean_abs_q_change']:
            raise ValueError('Parameter proposal mismatch')
    for seed in manifest['independent_training_seeds']:
        for arm in ('none', 'parameters_only', 'state_only', 'both', 'routed', 'random_routed'):
            subset = [r for r in rows if int(r['seed']) == seed and r['arm'] == arm]
            seed_rows.append(dict(seed=seed, arm=arm, cases=len(subset),
                **{k: mean(float(r[k]) for r in subset) for k in METRICS}))
    overall = []
    for arm in ('none', 'parameters_only', 'state_only', 'both', 'routed', 'random_routed'):
        ss = [r for r in seed_rows if r['arm'] == arm]
        overall.append(dict(arm=arm, n_seeds=len(ss), **{k: mean(r[k] for r in ss) for k in METRICS}))
    labels, dose = [], []
    for path in sorted(source.glob('diagnosis-*.csv.gz')):
        with gzip.open(path, 'rt') as f:
            table = list(csv.DictReader(f))
        c = Counter((r['layer'], r['selected'], r['proxy_label'], r['routed_action']) for r in table)
        for (layer, selected, label, action), count in sorted(c.items()):
            labels.append(dict(file=path.name, layer=int(layer), selected=selected,
                               proxy_label=label, action=action, units=count))
    for case in protocol:
        for layer, actions in case['actions'].items():
            same = actions['routed'] == actions['random_routed']
            c = Counter(actions['routed'].values())
            dose.append(dict(seed=case['seed'], stage=case['stage'], layer=int(layer),
                             none=c['none'], state_only=c['state_only'], both=c['both'],
                             identical_random_assignment=same))
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / 'paired.csv', paired)
    write_table(output / 'per-seed.csv', seed_rows)
    write_table(output / 'overall.csv', overall)
    write_table(output / 'label-counts.csv', labels)
    write_table(output / 'routing-dose.csv', dose)
    (output / 'manifest.json').write_text(json.dumps(dict(status='completed',
        source_manifest_sha256=sha256((source/'manifest.json').read_bytes()).hexdigest(),
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        n_independent_seeds=len(manifest['independent_training_seeds']),
        aggregation='equal layers/stages within seed, then equal seeds; no significance claim',
        artifacts={p.name:sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()}), indent=2))
    for row in overall:
        print(row)
    print('Routing totals', {k: sum(r[k] for r in dose) for k in ('none', 'state_only', 'both')})
    print('Identical randomized cases', sum(r['identical_random_assignment'] for r in dose), '/', len(dose))
    return overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.source, args.output)


if __name__ == '__main__':
    main()
