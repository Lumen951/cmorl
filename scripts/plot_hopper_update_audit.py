"""Plot the completed Hopper 1M update-direction audit from its saved tables.

Reads only the audit run's dev curve, training scalars, candidate summary and
update log after checking their hashes against the run manifest. Writes four
PNGs and compact CSV tables. No policy, environment or trainer is loaded, so
plotting cannot change the audited run. Curves are raw 5k / 25k observations
from one training seed, not confidence bands.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from scripts.plot_hopper_phase2a import THEMES, plt, read_csv, require, sha, style

REQUESTS = ('A', 'B', 'C')
COLORS = {'A': '#257de0', 'B': '#f47230', 'C': '#1f8a70'}
POSITIONS = ('900010', '925010', '950010', '975010')
POSITION_LABELS = ('900k', '925k', '950k', '975k')
CANDIDATES = ('skip', 'original', 'drop_A', 'drop_B', 'drop_C',
              'drop_A_matched', 'drop_B_matched', 'drop_C_matched')
CANDIDATE_LABELS = {'skip': 'skip (no update)', 'original': 'original',
                    'drop_A': 'drop A', 'drop_B': 'drop B', 'drop_C': 'drop C',
                    'drop_A_matched': 'drop A, length matched',
                    'drop_B_matched': 'drop B, length matched',
                    'drop_C_matched': 'drop C, length matched'}
CAUSES = ('time_limit', 'height', 'angle', 'other')
CAUSE_COLORS = {'time_limit': '#8fb8de', 'height': '#1f8a70',
                'angle': '#f47230', 'other': '#9a9a9a'}
CAUSE_LABELS = {'time_limit': 'survived 500 steps', 'height': 'torso height',
                'angle': 'joint angle', 'other': 'other'}
INPUTS = ('evaluation/dev_curve.csv', 'evaluation/candidates_summary.csv',
          'train/audit_updates.csv', 'train/scalars.csv')


def load(source):
    manifest = json.loads((source / 'manifest.json').read_text())
    require(manifest['status'] == 'completed', 'incomplete audit run')
    for name in INPUTS:
        require(sha(source / name) == manifest['artifacts'][name]['sha256'],
                'hash mismatch: ' + name)
    return (manifest, read_csv(source / 'evaluation/dev_curve.csv'),
            read_csv(source / 'evaluation/candidates_summary.csv'),
            read_csv(source / 'train/audit_updates.csv'),
            read_csv(source / 'train/scalars.csv'))


def dev_table(dev):
    steps = sorted({int(row['env_step']) for row in dev})
    table = {(int(row['env_step']), row['request']): row for row in dev}
    require(len(steps) == 40 and len(dev) == 120, 'unexpected dev curve size')
    require(all((step, request) in table for step in steps for request in REQUESTS),
            'incomplete dev curve')
    return steps, table


def header(fig, title, subtitle):
    fig.text(.03, .965, title, fontsize=15, weight='bold')
    fig.text(.03, .928, subtitle, fontsize=9.5, color='#505050')


def audit_band(ax):
    ax.axvspan(900, 1000, color='#000000', alpha=.045, lw=0)


def dev_figure(dev, path):
    steps, table = dev_table(dev)
    x = [step / 1000 for step in steps]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10.6, 7.3), sharex=True)
    fig.subplots_adjust(left=.085, right=.975, top=.865, bottom=.10, hspace=.16)
    for request in REQUESTS:
        success = [int(table[(step, request)]['success_count']) for step in steps]
        error = [float(table[(step, request)]['mean_abs_speed_error_mps']) for step in steps]
        top.plot(x, success, color=COLORS[request], lw=1.7, label=request)
        bottom.plot(x, error, color=COLORS[request], lw=1.7, label=request)
    top.axhline(26, color='#777777', lw=1, ls='--')
    top.annotate('joint gate 26 of 32', (30, 27.1), color='#666666', fontsize=9)
    top.annotate('925k: A 32, B 32, C 31', (30, 11), ha='left', fontsize=9,
                 color='#333333')
    top.set(ylim=(-1.5, 34), yticks=[0, 8, 16, 24, 32],
            ylabel='Successful episodes (of 32)')
    top.set_title('Development successes per request', loc='left', fontsize=11, pad=8)
    top.legend(loc='center left', frameon=False, ncol=3)
    top.grid(axis='y')
    bottom.axhline(.3, color='#777777', lw=1, ls='--')
    bottom.annotate('0.30 m/s ceiling', (30, .315), color='#666666', fontsize=9)
    bottom.set(ylim=(0, 1.35), ylabel='Mean absolute speed error (m/s)',
               xlabel='Environment steps (thousands)', xticks=range(50, 1001, 50))
    bottom.set_title('Speed tracking inside those episodes', loc='left', fontsize=11, pad=8)
    bottom.legend(loc='upper left', frameon=False, ncol=3)
    bottom.grid(axis='y')
    for ax in (top, bottom):
        audit_band(ax)
        ax.set_axisbelow(True)
        ax.set_xlim(0, 1000)
    header(fig, 'Hopper shared TD3  /  one seed, 40 development points',
           'Each point is 32 fixed reset seeds per request. Shaded band is the 10k-update audit window.')
    fig.savefig(path, dpi=145)
    plt.close(fig)


def termination_figure(dev, path):
    steps, table = dev_table(dev)
    fig, axes = plt.subplots(3, 1, figsize=(10.6, 8.4), sharex=True)
    fig.subplots_adjust(left=.085, right=.975, top=.865, bottom=.085, hspace=.14)
    for ax, request in zip(axes, REQUESTS):
        bottom = [0] * len(steps)
        for cause in CAUSES:
            counts = []
            for step in steps:
                raw = json.loads(table[(step, request)]['termination_causes'])
                value = sum(count for name, count in raw.items()
                            if (name if name in CAUSES else 'other') == cause)
                counts.append(value)
            ax.bar(range(len(steps)), counts, bottom=bottom, width=.78,
                   color=CAUSE_COLORS[cause], label=CAUSE_LABELS[cause], lw=0)
            bottom = [a + b for a, b in zip(bottom, counts)]
        ax.set(ylim=(0, 32), yticks=[0, 8, 16, 24, 32],
               ylabel=f'{request}: episodes')
        ax.set_title(f'{request} request  /  why each of 32 episodes ended', loc='left',
                     fontsize=10.5, pad=6)
        ax.grid(axis='y')
        ax.set_axisbelow(True)
        ax.axvline(35.5, color='#444444', lw=1, ls=':')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(.985, .925), ncol=4,
               frameon=False, fontsize=9)
    axes[-1].set_xticks(range(0, 40, 5), [str(int(steps[i] / 1000)) for i in range(0, 40, 5)])
    axes[-1].set_xlabel('Environment steps (thousands)')
    axes[-1].set_xlim(-.7, 39.7)
    fig.text(.03, .012, 'Dotted line marks the start of the audit window at 900k.', fontsize=9)
    header(fig, 'Hopper shared TD3  /  termination causes',
           'A failed point can keep the torso up and still miss the speed or distance gate.')
    fig.savefig(path, dpi=145)
    plt.close(fig)


def series(rows, column):
    xs, ys = [], []
    for row in rows:
        try:
            value = float(row[column])
        except (KeyError, ValueError):
            continue
        if math.isfinite(value):
            xs.append(int(row['env_steps']) / 1000)
            ys.append(value)
    return xs, ys


def training_figure(scalars, path):
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.0))
    fig.subplots_adjust(left=.065, right=.98, top=.845, bottom=.10, wspace=.27, hspace=.38)
    panels = (((0, 0), ('critic_target_abs', 'critic_q_abs'), 'Critic |Q| (weighted target)',
               'Mean |Q|', ('#9a9a9a', '#257de0'), ('target', 'Q1 estimate')),
              ((0, 1), ('critic_loss',), 'Critic loss', 'Huber loss', ('#257de0',), None),
              ((0, 2), ('critic_td_abs',), 'Mean |TD| error', '|TD| error', ('#257de0',), None),
              ((1, 0), ('episode_return',), 'Episode return (preference weighted)',
               'Return', ('#1f8a70',), None),
              ((1, 1), ('episode_length',), 'Episode length', 'Steps', ('#1f8a70',), None),
              ((1, 2), ('behavior_fraction_A', 'behavior_fraction_B', 'behavior_fraction_C'),
               'Behaviour request share of steps', 'Fraction',
               (COLORS['A'], COLORS['B'], COLORS['C']), ('A', 'B', 'C')))
    for (row, col), columns, title, ylabel, colors, labels in panels:
        ax = axes[row, col]
        for column, color, label in zip(columns, colors, labels or (None,)):
            xs, ys = series(scalars, column)
            ax.plot(xs, ys, color=color, lw=1.3, label=label)
        ax.set_title(title, loc='left', fontsize=10, pad=6)
        ax.set_ylabel(ylabel)
        ax.grid(axis='y')
        ax.set_axisbelow(True)
        ax.set_xlim(0, 1000)
        audit_band(ax)
        if labels:
            loc = 'lower right' if title.startswith('Critic |Q|') else 'upper left'
            ax.legend(loc=loc, frameon=False, fontsize=8.5)
    for ax in axes[-1]:
        ax.set_xlabel('Environment steps (thousands)')
    header(fig, 'Hopper shared TD3  /  training diagnostics every 5k steps',
           'Raw values, no smoothing. Values are window means over the last 5k steps.')
    fig.savefig(path, dpi=145)
    plt.close(fig)


def bins(audit):
    require(len(audit) == 10000 and audit[0]['env_step'] == '900010'
            and audit[-1]['env_step'] == '1000000', 'unexpected audit log')
    return [audit[i * 1000:(i + 1) * 1000] for i in range(10)]


def mean(rows, column):
    return sum(float(row[column]) for row in rows) / len(rows)


def audit_figure(candidates, audit, path):
    table = {(row['position_step'], row['candidate'], row['request']): row
             for row in candidates}
    values = [[int(table[(position, candidate, 'C')]['success_count'])
               for position in POSITIONS] for candidate in CANDIDATES]
    fig = plt.figure(figsize=(12.6, 4.9))
    grid = fig.add_gridspec(1, 3, width_ratios=(1.55, 1, 1), wspace=.42)
    fig.subplots_adjust(left=.15, right=.975, top=.80, bottom=.16)
    heat = fig.add_subplot(grid[0, 0])
    image = heat.imshow(values, cmap='Blues', vmin=14, vmax=32, aspect='auto')
    heat.set_xticks(range(len(POSITIONS)), POSITION_LABELS)
    heat.set_yticks(range(len(CANDIDATES)), [CANDIDATE_LABELS[c] for c in CANDIDATES])
    for row, vector in enumerate(values):
        for col, value in enumerate(vector):
            heat.text(col, row, str(value), ha='center', va='center', fontsize=9,
                      color='white' if value > 22 else '#191919')
    heat.set_title('C successes of 32 after one update', loc='left', fontsize=10.5, pad=8)
    heat.tick_params(length=0)
    for spine in heat.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=heat, fraction=.045, pad=.03).ax.tick_params(length=0)

    chunks = bins(audit)
    starts = [900 + 10 * index for index in range(10)]
    left = fig.add_subplot(grid[0, 1])
    for request in REQUESTS:
        left.plot(starts, [1000 * mean(chunk, f'verify_delta_{request}') for chunk in chunks],
                  color=COLORS[request], marker='o', ms=4, lw=1.5, label=request)
    left.axhline(0, color='#777777', lw=1)
    left.set(title='Verify loss change per 1k updates', ylabel='Delta loss x1000',
             xlabel='Audit window start (thousands of steps)')
    left.grid(axis='y')
    left.set_axisbelow(True)
    left.legend(frameon=False, ncol=3, fontsize=8.5, loc='upper left')

    right = fig.add_subplot(grid[0, 2])
    for column, color, dash, label in (('cos_AB', '#6b4c9a', '-', 'A vs B'),
                                       ('cos_AC', '#c05a8a', '--', 'A vs C'),
                                       ('cos_BC', '#4c7a9a', ':', 'B vs C')):
        right.plot(starts, [mean(chunk, column) for chunk in chunks], color=color,
                   ls=dash, marker='o', ms=4, lw=1.5, label=label)
    right.axhline(0, color='#777777', lw=1)
    right.set(title='Cosine between request shares', ylabel='Cosine',
              xlabel='Audit window start (thousands of steps)', ylim=(-.12, .18))
    right.grid(axis='y')
    right.set_axisbelow(True)
    right.legend(frameon=False, ncol=1, fontsize=8.5, loc='upper left')
    header(fig, 'Hopper 1M audit  /  one update from four saved states',
           'Heat: candidates evaluated on the same 32 development starts. Lines: 1,000-update bins of the live audit log.')
    fig.savefig(path, dpi=145)
    plt.close(fig)


def write_csv(path, rows):
    with path.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dev_tables(dev):
    steps, table = dev_table(dev)
    success = [dict(env_step=step,
                    **{request: int(table[(step, request)]['success_count'])
                       for request in REQUESTS},
                    joint_gate=all(int(table[(step, request)]['success_count']) >= 26
                                   for request in REQUESTS))
               for step in steps]
    metrics = [dict(env_step=int(row['env_step']), request=row['request'],
                    success_count=int(row['success_count']),
                    mean_length=round(float(row['mean_length']), 3),
                    mean_speed_mps=round(float(row['mean_speed_mps']), 4),
                    mean_abs_speed_error_mps=round(float(row['mean_abs_speed_error_mps']), 4),
                    mean_distance_m=round(float(row['mean_distance_m']), 4),
                    mean_torso_height_m=round(float(row['mean_torso_height_m']), 4),
                    mean_weighted_return=round(float(row['mean_weighted_return']), 3))
               for row in dev]
    return success, metrics


def audit_tables(candidates, audit):
    success = [dict(position_step=row['position_step'], candidate=row['candidate'],
                    request=row['request'], success_count=int(row['success_count']),
                    mean_length=round(float(row['mean_length']), 3),
                    mean_speed_mps=round(float(row['mean_speed_mps']), 4),
                    mean_abs_speed_error_mps=round(float(row['mean_abs_speed_error_mps']), 4),
                    mean_distance_m=round(float(row['mean_distance_m']), 4))
               for row in candidates]
    rows = []
    for index, chunk in enumerate(bins(audit)):
        rows.append(dict(window_start_step=900000 + 10000 * index,
                         conflict_average_fraction=round(mean(chunk, 'conflict_average'), 4),
                         projection_ratio_mean=round(mean(chunk, 'gradient_projection_ratio_average'), 5),
                         rdotdelta_A=round(mean(chunk, 'rdotdelta_A'), 6),
                         rdotdelta_B=round(mean(chunk, 'rdotdelta_B'), 6),
                         rdotdelta_C=round(mean(chunk, 'rdotdelta_C'), 6),
                         verify_delta_A=round(mean(chunk, 'verify_delta_A'), 6),
                         verify_delta_B=round(mean(chunk, 'verify_delta_B'), 6),
                         verify_delta_C=round(mean(chunk, 'verify_delta_C'), 6),
                         cos_AB=round(mean(chunk, 'cos_AB'), 4),
                         cos_AC=round(mean(chunk, 'cos_AC'), 4),
                         cos_BC=round(mean(chunk, 'cos_BC'), 4)))
    return success, rows


def run(source, output):
    require(not output.exists(), 'output directory already exists')
    manifest, dev, candidates, audit, scalars = load(source)
    success, metrics = dev_tables(dev)
    candidate_rows, audit_rows = audit_tables(candidates, audit)
    output.mkdir(parents=True)
    style(THEMES['light'])
    plt.rcParams['font.size'] = 10
    dev_figure(dev, output / 'dev-success.png')
    termination_figure(dev, output / 'dev-termination.png')
    training_figure(scalars, output / 'training-diagnostics.png')
    audit_figure(candidates, audit, output / 'audit-candidates.png')
    write_csv(output / 'dev_success.csv', success)
    write_csv(output / 'dev_metrics.csv', metrics)
    write_csv(output / 'candidate_success.csv', candidate_rows)
    write_csv(output / 'audit_bins.csv', audit_rows)
    record = dict(source=str(source), source_manifest_sha256=sha(source / 'manifest.json'),
                  inputs={name: sha(source / name) for name in INPUTS},
                  script=sha(Path(__file__)),
                  style_script=sha(Path(__file__).parent / 'plot_hopper_phase2a.py'),
                  training_seed=manifest['seed'],
                  outputs={path.name: sha(path) for path in sorted(output.iterdir())
                           if path.is_file()})
    (output / 'audit.json').write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.source, arguments.output)
