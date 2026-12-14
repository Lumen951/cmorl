"""Verify paired interventions and summarize each training seed before aggregation."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from cmorl.analysis import write_table
from cmorl.ftn_attribution import BRANCHES, RESIDUAL_BRANCHES, measure
from cmorl.ftn_extension import ARMS
from cmorl.tracking import config_digest
from hashlib import sha256
import tomllib


REFERENCES = {'original': 'old_weights_original_adam', 'reset_all_adam': 'old_weights_new_adam',
              'zero_reset_all': 'zero_heads_new_adam'}


def checked(path):
    manifest = json.loads((path / 'manifest.json').read_text())
    config = tomllib.loads((path / 'config.resolved.toml').read_text())
    if manifest['status'] != 'completed' or config_digest(config) != manifest['config_sha256']:
        raise ValueError(f'Invalid run {path}')
    for item in manifest['artifacts']:
        if sha256((path / item['path']).read_bytes()).hexdigest() != item['sha256']:
            raise ValueError(f'Changed artifact {item["path"]}')
    return manifest, config


def diagnostics(path, kind):
    with (path / 'evaluation/diagnostics.jsonl').open() as f:
        for line in f:
            record = json.loads(line)
            if record.get('type') == kind:
                yield record


def paired(early, late):
    result = {}
    for field in ('initial', 'average', 'second_half', 'final'):
        result[f'before_{field}'] = early[field]
        result[f'after_{field}'] = late[field]
        result[f'delta_{field}'] = late[field] - early[field]
    return result


def compare_ablation(base, root, refits):
    source, config = checked(base)
    _, experiment = checked(root)
    seed = config['seed']
    if experiment['attribution']['source_config'] != source['config_sha256']:
        raise ValueError('Ablation source mismatch')
    checkpoints = {item['path']: item['sha256'] for item in source['artifacts']}
    originals = {}
    for path in [base, *refits]:
        if path != base:
            _, previous = checked(path)
            if previous['refit']['source_config_sha256'] != source['config_sha256']:
                raise ValueError('Refit source mismatch')
        for record in diagnostics(path, 'avalanche_fitting' if path == base else 'checkpoint_refit'):
            if record['environment_step']:
                fit = record['result']
                originals[fit['seed'], record['stage_index'] + 1] = fit
    results = {}
    for record in diagnostics(root, 'ablation'):
        stage, teacher = record['stage_index'] + 1, record['teacher']
        key = teacher, stage
        if key in results or record['checkpoint_sha256'] != checkpoints[f'checkpoints/stage-{stage-1:02d}.pt']:
            raise ValueError('Duplicated or mismatched snapshot')
        fit = originals[key]
        if fit['panel'] != record['panel']:
            raise ValueError('Changed fitting panel')
        for new, old in REFERENCES.items():
            if fit['branches'][old]['per_update_loss'] != record['branches'][new]['per_update_loss']:
                raise ValueError(f'Reference did not reproduce: {seed}, {key}, {new}')
        results[key] = {name: measure(branch) for name, branch in record['branches'].items()}
    return [dict(seed=seed, teacher=t, branch=b, **paired(results[t, 1][b], results[t, 5][b]))
            for t in experiment['attribution']['teachers'] for b in BRANCHES]


def compare_residual(original, residual):
    _, config = checked(original)
    _, other = checked(residual)
    if (not other['attribution']['residual'] or config['attribution']['source_config'] != other['attribution']['source_config']):
        raise ValueError('Residual source mismatch')
    def load(path):
        return {(r['teacher'], r['stage_index'] + 1): r for r in diagnostics(path, 'ablation')}
    old, new = load(original), load(residual)
    if set(old) != set(new):
        raise ValueError('Unmatched stages')
    for key, record in new.items():
        if record['panel'] != old[key]['panel'] or record['checkpoint_sha256'] != old[key]['checkpoint_sha256']:
            raise ValueError('Unmatched panel or checkpoint')
        for name in RESIDUAL_BRANCHES:
            branch = record['branches'][name]
            for field in ('initial_weights_sha256', 'initial_optimizer_sha256', 'updates'):
                if branch[field] != old[key]['branches'][name][field]:
                    raise ValueError('Changed initial state')
            if branch['initial_loss'] != old[key]['branches']['zero_reset_all']['initial_loss']:
                raise ValueError('Unmatched initial error')
    return [dict(seed=config['seed'], teacher=t, branch=b,
                 **paired(*(measure(new[t, stage]['branches'][b]) for stage in (1, 5))))
            for t in config['attribution']['teachers'] for b in RESIDUAL_BRANCHES]


def endpoint_refit(path, parent, stage):
    _, config = checked(path)
    if config['refit']['source_manifest_sha256'] != sha256((parent / 'manifest.json').read_bytes()).hexdigest():
        raise ValueError('Different source run for refit')
    record, = [r for r in diagnostics(path, 'checkpoint_refit') if r['stage_index'] + 1 == stage]
    return record['result']


def compare_online(base, roots, *, repeats=False):
    source, config = checked(base)
    initial = list(diagnostics(base, 'avalanche_fitting'))[-1]['result']
    digest = next(item['sha256'] for item in source['artifacts'] if item['path'] == 'checkpoints/stage-04.pt')
    rows = []
    for arm, path in zip(ARMS, roots, strict=True):
        manifest, experiment = checked(path)
        spec = experiment['continuation']
        if (spec['checkpoint_sha256'] != digest or spec['arm'] != arm or experiment['seed'] != config['seed']
                or manifest['additional_steps'] != 21000 or manifest['additional_updates'] != 20622):
            raise ValueError('Mismatched continuation or development budget')
        record, = diagnostics(path, 'extension_fitting')
        endpoint = record['result']
        if (endpoint['panel'] != initial['panel'] or endpoint['updates_per_branch'] != initial['updates_per_branch']
                or endpoint['branches']['zero_heads_new_adam']['initial_loss'] != initial['branches']['zero_heads_new_adam']['initial_loss']):
            raise ValueError('Mismatched probe')
        with (path / 'evaluation/retention.csv').open() as f:
            history = list(csv.DictReader(f))
        if len(history) != 7 or int(history[-1]['known']) != (12 if arm == 'expand' else 6):
            raise ValueError('Unexpected stage or objective count')
        tests = [(initial, endpoint)]
        if repeats:
            for t in (271829, 271830):
                start_path = base.parent / f"ftn7-refit-20261213-s{config['seed']}-t{t}"
                end_path = path.with_name(path.name.replace('extension-', 'extension-refit-') + f'-t{t}')
                tests.append((endpoint_refit(start_path, base, 5), endpoint_refit(end_path, path, 11)))
        for early, late in tests:
            if (early['panel'] != late['panel'] or early['updates_per_branch'] != late['updates_per_branch']
                    or early['branches']['zero_heads_new_adam']['initial_loss'] != late['branches']['zero_heads_new_adam']['initial_loss']):
                raise ValueError('Different continuation test conditions')
            for branch in early['branches']:
                rows.append(dict(seed=config['seed'], arm=arm, branch=branch, teacher=early['seed'],
                                 before_regret=float(history[0]['phase-1/mean_regret']),
                                 after_regret=float(history[-1]['phase-1/mean_regret']),
                                 **paired(measure(early['branches'][branch]), measure(late['branches'][branch]))))
    return rows


def summarize(rows, groups):
    output = []
    for identity in sorted({tuple(row[g] for g in groups) for row in rows}):
        group = [row for row in rows if tuple(row[g] for g in groups) == identity]
        seeds = sorted({r['seed'] for r in group})
        fields = [k for k in group[0] if k.startswith(('before_', 'after_', 'delta_'))]
        avgs = {k: mean(mean(r[k] for r in group if r['seed'] == s) for s in seeds) for k in fields}
        output.append(dict(zip(groups, identity), seeds=len(seeds), pairs=len(group),
                           worse=sum(r['delta_average'] > 0 for r in group),
                           worse_late=sum(r['delta_second_half'] > 0 for r in group),
                           worse_final=sum(r['delta_final'] > 0 for r in group), **avgs))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch', default='20261213')
    parser.add_argument('--repeats', action='store_true', help='Include two additional teachers in extension comparisons')
    parser.add_argument('--mode', choices=('attribution', 'extension', 'residual'), required=True)
    args = parser.parse_args()
    rows = []
    for s in (1, 2, 3):
        base = args.runs / f'ftn7-boundary-20261213-none-s{s}'
        if args.mode == 'attribution':
            root = args.runs / f'ftn7-attribution-{args.batch}-s{s}'
            refits = [args.runs / f'ftn7-refit-20261213-s{s}-t{t}' for t in (271829, 271830)]
            rows.extend(compare_ablation(base, root, refits))
        elif args.mode == 'residual':
            rows.extend(compare_residual(args.runs / f'ftn7-attribution-{args.batch}-s{s}',
                                         args.runs / f'ftn7-residual-{args.batch}-s{s}'))
        else:
            paths = [args.runs / f'ftn7-extension-{args.batch}-{arm}-s{s}' for arm in ARMS]
            rows.extend(compare_online(base, paths, repeats=args.repeats))
    summary = summarize(rows, ['arm', 'branch'] if args.mode == 'extension' else ['branch'])
    args.output.mkdir(parents=True, exist_ok=False)
    write_table(args.output / 'pairs.csv', rows)
    write_table(args.output / 'summary.csv', summary)
    if args.mode == 'extension':
        controls = {(r['seed'], r['teacher'], r['branch']): r for r in rows if r['arm'] == 'fixed'}
        contrasts = []
        for row in rows:
            if row['arm'] == 'fixed':
                continue
            control = controls[row['seed'], row['teacher'], row['branch']]
            if any(control[k] != row[k] for k in row if k.startswith('before_')):
                raise ValueError('Expected a shared starting checkpoint and measurement')
            contrasts.append({**{k: row[k] for k in ('seed', 'teacher', 'arm', 'branch')},
                              **{k.replace('after_', 'delta_'): row[k] - control[k]
                                 for k in row if k.startswith('after_')}})
        write_table(args.output / 'vs-fixed.csv', contrasts)
    for row in summary:
        print(row.get('arm', ''), row['branch'], 'worse (avg,late,final)', row['worse'], row['worse_late'], row['worse_final'],
              *[f"{row['before_'+k]:.7f} -> {row['after_'+k]:.7f}" for k in ('initial','average','second_half','final')])


if __name__ == '__main__':
    main()
