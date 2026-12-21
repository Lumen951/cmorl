"""Audit and summarize SPEC-020 decoupled snapshot diagnostics."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean, median


def read_csv(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def number(value):
    if value is None or value == '':
        return None
    return float(value)


def write_csv(path, rows, fields):
    with path.open('xt', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def audit_and_load(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest.get('status') != 'completed':
        raise ValueError('Run is not completed')
    artifacts = manifest.get('artifacts', {})
    actual = {p.name for p in root.iterdir() if p.is_file() and p.name != 'manifest.json'}
    if set(artifacts) != actual:
        raise ValueError('Artifact listing mismatch')
    for name, digest in artifacts.items():
        if sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Artifact hash mismatch: {name}')
    protocol = json.loads((root / 'protocol.json').read_text())
    summaries = read_csv(root / 'summary.csv')
    panels = read_csv(root / 'panel-audit.csv')
    if not summaries or not protocol:
        raise ValueError('Empty probe outputs')
    if manifest.get('code', {}).get('dirty') is False:
        pass
    if manifest.get('environment_interactions') != 0:
        raise ValueError('Bounded probe must not interact with environment')
    for panel in panels:
        if int(panel['state_action_overlap']) != 0:
            raise ValueError('Panel leaks state-action across fit and heldout')
        if int(panel['fit_rows']) != 256 or int(panel['heldout_rows']) != 256:
            raise ValueError('Unexpected panel size')
    case_panels = {}
    for item in protocol:
        key = (int(item['seed']), int(item['stage']))
        case_panels[key] = item['panel']['panel_sha256']
        if item['panel']['state_action_overlap'] != 0:
            raise ValueError('Protocol panel overlap')
        if item['panel']['preference_seed'] is None:
            raise ValueError('Missing preference seed')
    by_case = defaultdict(dict)
    for item in protocol:
        for phase, layers in item['phases'].items():
            for layer, spec in layers.items():
                by_case[(phase, int(item['seed']), int(item['stage']), int(layer))] = spec
    failures = []
    summary_by_key = {}
    for row in summaries:
        key = (row['phase'], int(row['seed']), int(row['stage']), int(row['layer']), row['arm'])
        summary_by_key[key] = row
        if int(row['planned_count']) != int(row['executed_count']) + int(row['shortfall']):
            failures.append(f'plan accounting mismatch {key}')
        if float(row['avalanche_heldout_mse']) != float(row['final_heldout_mse']):
            if abs(float(row['avalanche_heldout_mse']) - float(row['final_heldout_mse'])) > 1e-7:
                failures.append(f'avalanche/direct MSE mismatch {key}')
    if failures:
        raise ValueError('; '.join(failures[:5]))
    # Selection arms must share executable count, proposal, and pinned panel.
    for (phase, seed, stage, layer), spec in by_case.items():
        if phase == 'selection':
            if int(spec['planned_count']) != int(spec['executed_count']) + int(spec['shortfall']):
                raise ValueError('Selection event accounting mismatch')
            arms = list(spec['selections'])
            if set(arms) != {'utility', 'random_eligible', 'outgoing_gate_utility', 'adam_gate_utility'}:
                raise ValueError('Selection arm set mismatch')
            counts = {len(spec['selections'][arm]['indices']) for arm in arms}
            if counts != {int(spec['common_executable_count'])}:
                raise ValueError('Selection arms do not share executable count')
            if not spec.get('proposal_sha256'):
                raise ValueError('Selection event missing proposal hash')
            for arm in arms:
                record = spec['selections'][arm]
                if arm != 'random_eligible' and record['rng_seed'] is not None:
                    raise ValueError('Utility arm consumed a selection RNG')
                if arm == 'random_eligible' and record['rng_seed'] is None:
                    raise ValueError('Random arm missing RNG seed')
        elif phase == 'operation':
            arms = {k[4] for k in summary_by_key if k[:4] == ('operation', seed, stage, layer)}
            if arms != {'none', 'parameters_only', 'state_only', 'both'}:
                raise ValueError('Operation arm set mismatch')
            if int(spec['planned_count']) != int(spec['executed_count']) + int(spec['shortfall']):
                raise ValueError('Operation event accounting mismatch')
            none_row = summary_by_key[('operation', seed, stage, layer, 'none')]
            state_row = summary_by_key[('operation', seed, stage, layer, 'state_only')]
            param_row = summary_by_key[('operation', seed, stage, layer, 'parameters_only')]
            both_row = summary_by_key[('operation', seed, stage, layer, 'both')]
            if abs(float(none_row['event_mean_abs_q_change']) - float(state_row['event_mean_abs_q_change'])) > 1e-9:
                raise ValueError('none and state_only differ in Q output immediately after operation')
            if abs(float(param_row['event_mean_abs_q_change']) - float(both_row['event_mean_abs_q_change'])) > 1e-9:
                raise ValueError('parameters_only and both differ in Q output immediately after operation')
    if len(case_panels) != len({(int(p['seed']), int(p['stage'])) for p in protocol}):
        raise ValueError('Panel hash mapping incomplete')
    return manifest, protocol, summaries, panels


def build_policy_summary(root, updates):
    out = {}
    for path in sorted(root.glob('policy-*.csv')):
        rows = read_csv(path)
        grouped = defaultdict(list)
        for row in rows:
            key = (row['phase'], int(row['seed']), int(row['stage']), int(row['layer']), row['arm'])
            if int(row['fit_update']) == updates:
                grouped[key].append(row)
        for key, items in grouped.items():
            deltas = [float(x['delta_regret']) for x in items]
            regrets = [float(x['regret']) for x in items]
            out[key] = dict(
                task_count=len(items),
                mean_final_delta_regret=mean(deltas),
                max_final_delta_regret=max(deltas),
                mean_final_regret=mean(regrets),
            )
    return out


def paired_rows(summaries, policy_summary, phase, reference_map):
    rows = []
    index = {(r['phase'], int(r['seed']), int(r['stage']), int(r['layer']), r['arm']): r
             for r in summaries}
    for key, row in sorted(index.items()):
        p, seed, stage, layer, arm = key
        if p != phase:
            continue
        ref_arm = reference_map(arm)
        if arm == ref_arm:
            continue
        ref_key = (p, seed, stage, layer, ref_arm)
        if ref_key not in index:
            continue
        ref = index[ref_key]
        policy = policy_summary.get(key)
        ref_policy = policy_summary.get(ref_key)
        rows.append(dict(
            phase=phase, seed=seed, stage=stage, layer=layer, arm=arm, reference=ref_arm,
            delta_final_heldout_mse=float(row['final_heldout_mse']) - float(ref['final_heldout_mse']),
            delta_heldout_auc=float(row['heldout_auc']) - float(ref['heldout_auc']),
            delta_final_old_output_mse=float(row['old_output_mse_final']) - float(ref['old_output_mse_final']),
            delta_event_mean_abs_q_change=float(row['event_mean_abs_q_change']) - float(ref['event_mean_abs_q_change']),
            delta_mean_final_regret=(policy['mean_final_delta_regret'] - ref_policy['mean_final_delta_regret']
                                     if policy and ref_policy else None),
            delta_max_final_regret=(policy['max_final_delta_regret'] - ref_policy['max_final_delta_regret']
                                    if policy and ref_policy else None),
            selected_count=int(row['selected_count']),
            executed_count=int(row['executed_count']),
            overlap_with_utility=int(row['overlap_with_utility']),
        ))
    return rows


def seed_summary(rows, phase):
    by_seed_arm = defaultdict(list)
    for row in rows:
        by_seed_arm[(int(row['seed']), row['arm'], row['reference'])].append(row)
    out = []
    for (seed, arm, reference), items in sorted(by_seed_arm.items()):
        def avg(field):
            values = [float(x[field]) for x in items if x[field] not in (None, '')]
            return mean(values) if values else None
        out.append(dict(phase=phase, seed=seed, arm=arm, reference=reference,
                        case_count=len(items),
                        mean_delta_final_heldout_mse=avg('delta_final_heldout_mse'),
                        mean_delta_heldout_auc=avg('delta_heldout_auc'),
                        mean_delta_final_old_output_mse=avg('delta_final_old_output_mse'),
                        mean_delta_mean_final_regret=avg('delta_mean_final_regret'),
                        mean_delta_max_final_regret=avg('delta_max_final_regret')))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest, protocol, summaries, panels = audit_and_load(args.run)
    args.output.mkdir(parents=True, exist_ok=False)
    updates = int(manifest['updates_per_arm'])
    policy = build_policy_summary(args.run, updates)
    sel = paired_rows(summaries, policy, 'selection',
                      lambda arm: 'utility' if arm in ('random_eligible', 'outgoing_gate_utility', 'adam_gate_utility') else arm)
    op = paired_rows(summaries, policy, 'operation', lambda arm: 'none')
    sel_seed = seed_summary(sel, 'selection')
    op_seed = seed_summary(op, 'operation')
    for name, rows in (('paired-selection.csv', sel), ('paired-operation.csv', op),
                       ('seed-summary-selection.csv', sel_seed),
                       ('seed-summary-operation.csv', op_seed)):
        if rows:
            fields = list(rows[0])
            write_csv(args.output / name, rows, fields)
    # Compact audit artifact with counts and seed-level sign summaries.
    def sign_counts(rows, field):
        values = [float(r[field]) for r in rows if r[field] not in (None, '')]
        return dict(count=len(values), negative=sum(v < 0 for v in values),
                    positive=sum(v > 0 for v in values), zero=sum(v == 0 for v in values),
                    mean=mean(values) if values else None, median=median(values) if values else None)
    audit = dict(
        status='completed', phases=manifest['phases'], cases=len(protocol),
        summary_rows=len(summaries), panel_rows=len(panels),
        updates=updates,
        selection_arms={arm: sign_counts([r for r in sel if r['arm'] == arm], 'delta_final_heldout_mse')
                        for arm in sorted({r['arm'] for r in sel})},
        operation_arms={arm: sign_counts([r for r in op if r['arm'] == arm], 'delta_final_heldout_mse')
                        for arm in sorted({r['arm'] for r in op})},
        note='Descriptive paired diagnostics only; training seed is the independent repeat.',
    )
    with (args.output / 'analysis.json').open('x', encoding='utf-8') as handle:
        json.dump(audit, handle, indent=2, allow_nan=False)
    print(json.dumps(audit, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
