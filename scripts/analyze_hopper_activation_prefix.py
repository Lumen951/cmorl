"""Offline prefix geometry for the hidden2 selected-unit result.

Reads only the completed stage-1 run, the R1a reference states and the frozen
1M snapshots; no environment, rollout, optimizer or parameter update is made.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from cmorl.hopper_activation_map import (
    RECOVERY_PREFERENCE, decode, precompute, random_permutations,
)
from cmorl.hopper_policy import PreferenceActor

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs' / 'hopper-activation-recovery-20261229'
SOURCE = ROOT / 'runs' / 'hopper-phase2b-shared-s202-20261227'
SNAPSHOT = SOURCE / 'snapshots' / 'step_1000000.pt'
REFERENCE = ROOT / 'runs' / 'hopper-925k-r1a-20261228' / 'reference.npz'
PREFIXES = (0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 96, 128, 256)
PHASES = ((0, 'air'), (1, 'touch'), (2, 'support'))


def file_sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows, fields):
    with open(path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def metric_row(a_new, a_start, target, widths, label):
    delta = (a_new - a_start) / widths
    rms = float(torch.sqrt(torch.mean(delta * delta)))
    target_rms = float(torch.sqrt(torch.mean(target * target)))
    cos = float((delta * target).sum()
                / (torch.linalg.norm(delta) * torch.linalg.norm(target) + 1e-12))
    denom = (target * target).sum(1)
    proj = (delta * target).sum(1) / (denom + 1e-12)
    return dict(
        label=label,
        rms=round(rms, 6),
        target_rms=round(target_rms, 6),
        ratio=round(rms / target_rms, 6) if target_rms else 0.,
        cosine=round(cos, 6),
        projection_mean=round(float(proj.mean()), 6),
        projection_median=round(float(proj.median()), 6),
        overshoot_fraction=round(float((proj > 1).double().mean()), 6),
        nonpositive_fraction=round(float((proj <= 0).double().mean()), 6),
        endpoint_rmse=round(float(torch.sqrt(torch.mean((delta - target) ** 2))), 6),
    )


def raw_metrics(raw_delta, raw_full, label):
    rms = float(torch.sqrt(torch.mean(raw_delta * raw_delta)))
    cos = float((raw_delta * raw_full).sum()
                / (torch.linalg.norm(raw_delta) * torch.linalg.norm(raw_full) + 1e-12))
    denom = (raw_full * raw_full).sum(1)
    proj = (raw_delta * raw_full).sum(1) / (denom + 1e-12)
    return dict(
        raw_label=label,
        raw_rms=round(rms, 6),
        raw_cosine=round(cos, 6),
        raw_projection_mean=round(float(proj.mean()), 6),
        raw_overshoot_fraction=round(float((proj > 1).double().mean()), 6),
    )


def episode_overlap(episodes_path, selected_ids):
    with open(episodes_path) as handle:
        rows = list(csv.DictReader(handle))
    by_combo = {}
    for row in rows:
        by_combo.setdefault(row['combo_id'], {})[int(row['reset_seed'])] = row
    scope = [c for c in [
        'ref_A', 'ref_C', 'ref_R',
        'group_hidden2_8_forward_selected',
        'group_hidden2_32_forward_selected',
        'group_hidden2_64_forward_selected',
        'group_hidden2_8_reverse_selected',
        'group_hidden2_32_reverse_selected',
    ] if c in by_combo]
    summary = {}
    for combo in scope:
        values = list(by_combo[combo].values())
        summary[combo] = dict(
            successes=sum(row['C_base_success'] == 'True' for row in values),
            mean_length=round(float(np.mean([int(row['length']) for row in values])), 3),
            mean_torso_height_m=round(float(np.mean([float(row['mean_torso_height_m']) for row in values])), 4),
            mean_speed_mps=round(float(np.mean([float(row['mean_speed_mps']) for row in values])), 4),
            mean_return_C=round(float(np.mean([float(row['weighted_return_C']) for row in values])), 3),
        )
    def success_set(combo):
        return {seed for seed, row in by_combo[combo].items()
                if row['C_base_success'] == 'True'}
    transitions = {}
    for left, right in [
        ('group_hidden2_8_forward_selected', 'group_hidden2_32_forward_selected'),
        ('group_hidden2_8_forward_selected', 'group_hidden2_64_forward_selected'),
        ('group_hidden2_32_forward_selected', 'group_hidden2_64_forward_selected'),
        ('group_hidden2_8_reverse_selected', 'group_hidden2_32_reverse_selected'),
    ]:
        a, b = success_set(left), success_set(right)
        transitions[f'{left}__to__{right}'] = dict(
            left_and_right=len(a & b),
            lost=len(a - b),
            gained=len(b - a),
            lost_seeds=sorted(a - b),
            gained_seeds=sorted(b - a),
        )
    return dict(combos=summary, transitions=transitions,
                selected_hidden2_units=selected_ids)


def run(output):
    if output.exists():
        raise SystemExit(f'output already exists: {output}')
    audit = json.loads((RUN / 'audit.json').read_text())
    if audit.get('status') != 'completed' or audit.get('training_updates') != 0:
        raise SystemExit('stage-1 audit is not a completed zero-update run')
    expected = audit['outputs']
    for name in ('selection_scores.csv', 'summary.csv', 'episodes.csv', 'lock.json'):
        if file_sha(RUN / name) != expected[name]:
            raise SystemExit(f'hash mismatch: {name}')
    if file_sha(REFERENCE) != audit['reference_sha256']:
        raise SystemExit('reference hash mismatch')
    if file_sha(SNAPSHOT) != audit['hashes']['snapshots/step_1000000.pt']:
        raise SystemExit('snapshot hash mismatch')

    torch.set_num_threads(1)
    with open(RUN / 'selection_scores.csv') as handle:
        scores = [row for row in csv.DictReader(handle) if row['layer'] == 'hidden2']
    scores = sorted(scores, key=lambda row: int(row['rank']))
    ranking = [int(row['unit']) for row in scores]
    actor = PreferenceActor(hidden_dim=256, layers=2)
    payload = torch.load(SNAPSHOT, map_location='cpu', weights_only=False)
    actor.load_state_dict(payload['models']['actor'])
    actor.eval()

    with np.load(REFERENCE) as archive:
        obs_np = archive['obs']
        task_np = archive['task']
        phase_np = archive['phase']
    mask = task_np == 'C'
    obs = torch.as_tensor(obs_np[mask])
    phases = phase_np[mask]
    n = len(obs)
    pref_c = torch.tensor([[0.5, 0.0, 0.0, 0.5, 0.0]], dtype=torch.float32).repeat(n, 1)
    pref_r = torch.tensor([RECOVERY_PREFERENCE], dtype=torch.float32).repeat(n, 1)
    with torch.no_grad():
        base = precompute(actor, obs, pref_c)
        other = precompute(actor, obs, pref_r)
        low = actor.action_low.double()
        high = actor.action_high.double()
        widths = (high - low)
        a_c = decode(actor, base['raw']).double()
        a_r = decode(actor, other['raw']).double()
        d = (a_r - a_c) / widths
        dh = (other['h2'] - base['h2']).double()
        weight = actor.net[4].weight.detach().double()
        raw_c = base['raw'].double()
        raw_r = other['raw'].double()
        raw_full = (dh @ weight.T) / widths

        def act_from_raw(raw):
            return low + (torch.tanh(raw) + 1.0) * 0.5 * (high - low)

        def replaced_forward(units):
            if not units:
                return a_c, raw_c
            raw = raw_c + dh[:, units] @ weight[:, units].T
            return act_from_raw(raw), raw

        def replaced_reverse(units):
            if not units:
                return a_r, raw_r
            raw = raw_r - dh[:, units] @ weight[:, units].T
            return act_from_raw(raw), raw

        geometry = []
        for k in PREFIXES:
            units = ranking[:k]
            a_f, raw_f = replaced_forward(units)
            row = metric_row(a_f, a_c, d, widths, f'forward_k{k}')
            row.update(raw_metrics((raw_f - raw_c) / widths if k else torch.zeros_like(raw_full),
                                   raw_full, f'forward_k{k}'))
            a_b, raw_b = replaced_reverse(units)
            reverse = metric_row(a_b, a_r, -d, widths, f'reverse_k{k}')
            row.update({f'reverse_{key}': value for key, value in reverse.items()
                        if key != 'label'})
            rev_delta = -(dh[:, units] @ weight[:, units].T) / widths if k else torch.zeros_like(raw_full)
            rev_raw = raw_metrics(rev_delta, -raw_full, f'reverse_k{k}')
            row.update({f'reverse_{key}': value for key, value in rev_raw.items()
                        if key != 'raw_label'})
            # Phase geometry for action-space forward result.
            for code, name in PHASES:
                idx = torch.as_tensor(phases == code)
                phase_row = metric_row(a_f[idx], a_c[idx], d[idx], widths, f'k{k}_{name}')
                for key, value in phase_row.items():
                    if key != 'label':
                        row[f'phase_{name}_{key}'] = value
            geometry.append(row)

        raw_blocks = []
        blocks = [('top8', ranking[:8]), ('ranks9_32', ranking[8:32]),
                  ('ranks33_64', ranking[32:64]), ('ranks65_256', ranking[64:])]
        for name, units in blocks:
            delta = (dh[:, units] @ weight[:, units].T) / widths
            row = raw_metrics(delta, raw_full, name)
            row['units'] = len(units)
            raw_blocks.append(row)

        random_rows = []
        perms = random_permutations(['hidden2'], seeds=(11, 22, 33))['hidden2']
        for seed in (11, 22, 33):
            for k in (8, 32, 64):
                units = list(perms[seed][:k])
                a_f, raw_f = replaced_forward(units)
                row = metric_row(a_f, a_c, d, widths, f'random_{seed}_forward_k{k}')
                row['seed'] = seed
                row['size'] = k
                row['direction'] = 'forward'
                row.update(raw_metrics((raw_f - raw_c) / widths, raw_full, row['label']))
                random_rows.append(row)
                a_b, raw_b = replaced_reverse(units)
                row = metric_row(a_b, a_r, -d, widths, f'random_{seed}_reverse_k{k}')
                row['seed'] = seed
                row['size'] = k
                row['direction'] = 'reverse'
                rev_delta = -(dh[:, units] @ weight[:, units].T) / widths
                row.update(raw_metrics(rev_delta, -raw_full, row['label']))
                random_rows.append(row)

    output.mkdir(parents=True)
    geometry_fields = list(geometry[0].keys())
    write_csv(output / 'prefix_geometry.csv', geometry, geometry_fields)
    block_fields = ['raw_label', 'units', 'raw_rms', 'raw_cosine',
                    'raw_projection_mean', 'raw_overshoot_fraction']
    write_csv(output / 'raw_blocks.csv', raw_blocks, block_fields)
    random_fields = ['label', 'direction', 'seed', 'size', 'rms', 'target_rms',
                     'ratio', 'cosine', 'projection_mean', 'projection_median',
                     'overshoot_fraction', 'nonpositive_fraction', 'endpoint_rmse',
                     'raw_label', 'raw_rms', 'raw_cosine', 'raw_projection_mean',
                     'raw_overshoot_fraction']
    random_out = [{key: row.get(key, '') for key in random_fields} for row in random_rows]
    write_csv(output / 'random_geometry.csv', random_out, random_fields)
    overlap = episode_overlap(RUN / 'episodes.csv', ranking[:8])
    (output / 'episode_overlap.json').write_text(json.dumps(overlap, indent=2) + '\n')
    files = ['prefix_geometry.csv', 'raw_blocks.csv', 'random_geometry.csv', 'episode_overlap.json']
    audit_out = dict(
        source_run=str(RUN.relative_to(ROOT)),
        source_audit_sha256=file_sha(RUN / 'audit.json'),
        reference_sha256=file_sha(REFERENCE),
        snapshot_sha256=file_sha(SNAPSHOT),
        environment_steps=0,
        training_updates=0,
        panel='925k development C states (15,822) from reference.npz',
        outputs={name: file_sha(output / name) for name in files},
    )
    (output / 'audit.json').write_text(json.dumps(audit_out, indent=2) + '\n')
    print(f'wrote {len(geometry)} prefix rows, {len(random_out)} random rows to {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.output)
