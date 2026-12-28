"""Audit R1a tables and plot paired contrasts without loading a policy or environment."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from scripts.plot_hopper_phase2a import ROOT, THEMES, plt, read_csv, require, sha, style, write_csv

BASE = 'step_925000'
GROUPS = {'late': 'Toward 1M', 'early': 'Toward 750k', 'hidden1': 'Hidden 1',
          'hidden2': 'Hidden 2', 'output': 'Output', 'random_11': 'Random 11',
          'random_22': 'Random 22', 'random_33': 'Random 33'}
OFFSETS = (-5, 0, 5, 20, 50, 100)
SIGNS = ((-1, '#257de0', 'o', 'Negative'), (1, '#d65a1a', 's', 'Positive'))
PHASES = ('air', 'touch', 'support', 'all')


def paired(ref, panel):
    require(panel.keys() == ref.keys(), 'unpaired reset seeds')
    old = {s for s, r in ref.items() if r['base_success'] == 'True'}
    new = {s for s, r in panel.items() if r['base_success'] == 'True'}
    result = dict(retained=len(old & new), lost=len(old - new), gained=len(new - old),
                  failed_both=len(panel) - len(old | new))
    for delta in OFFSETS:
        key = f'angle_rms_{delta:+d}'
        observed = [float(r[key]) for r in panel.values() if r[key] != '']
        result[key + '_n'] = len(observed)
        result[key] = mean(observed) if observed else None
    return result


def load(source):
    audit = json.loads((source / 'audit.json').read_text())
    require(audit['status'] == 'completed' and audit['training_updates'] == 0
            and audit['endpoint_checks'] == 288 and audit['max_error'] <= 1e-6
            and audit['overlap_checks'] == (1056 if 'previous/episodes.csv' in audit['hashes'] else 0),
            'incomplete R1a audit')
    for file in ('episodes.csv', 'directions.csv', 'action_drift.csv', 'reference.npz'):
        require(sha(source / file) == audit['outputs'][file], 'hash mismatch: ' + file)
    summaries = read_csv(source / 'directions.csv')
    names = {BASE, 'step_750000', 'step_1000000'} | {
        f'{g}_{a:+.3f}' for g in GROUPS for a in (-.1, -.025, .025, .1)}
    require(len(summaries) == audit['candidates'] == 35 and {r['candidate'] for r in summaries} == names,
            'wrong candidate list')
    panels = defaultdict(dict)
    steps = 0
    rows = read_csv(source / 'episodes.csv')
    for row in rows:
        panel = panels[row['candidate'], row['task']]
        seed = int(row['reset_seed'])
        require(seed not in panel and 1 <= int(row['length']) <= 500, 'duplicate seed or invalid length')
        panel[seed] = row
        steps += int(row['length'])
    require(steps == audit['control_steps'] <= 1680000 and len(rows) == audit['episodes'] == 3360,
            'wrong evaluation budget')
    drifts = read_csv(source / 'action_drift.csv')
    drift = {(r['candidate'], r['task'], r['phase']): r for r in drifts}
    require(len(drifts) == len(drift) == 420, 'incomplete drift table')
    pairs = {}
    for summary in summaries:
        name = summary['candidate']
        for task in 'ABC':
            panel = panels[name, task]
            require(set(panel) == set(range(10000, 10032)), 'wrong development panel')
            ref = panels[BASE, task]
            stats = paired(ref, panel)
            require(stats['retained'] + stats['gained'] == int(summary[task]), 'success mismatch')
            total = sum(int(r['length']) for r in ref.values())
            counts = [int(drift[name, task, p]['n_steps']) for p in PHASES]
            require(sum(counts[:3]) == counts[3] == total, 'reference count mismatch')
            pairs[name, task] = dict(candidate=name, task=task, **stats)
    require(sum(int(drift[BASE, t, 'all']['n_steps']) for t in 'ABC') == audit['reference_steps'],
            'wrong reference length')
    return {r['candidate']: r for r in summaries}, drift, pairs


def dots(ax, x, y, sign):
    factor, color, marker, label = sign
    return ax.plot(x, [v + factor * .14 for v in y], linestyle='none', marker=marker,
                   color=color, ms=7, mec='white', mew=1, label=label)[0]


def header(fig, title, subtitle, handles):
    fig.text(.035, .94, title, fontsize=16, weight='bold')
    fig.text(.035, .89, subtitle, fontsize=10, color='#505050')
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.985, .985), ncol=2,
               frameon=False, handletextpad=.2, columnspacing=1)


def contrasts(data):
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.6))
    fig.subplots_adjust(left=.155, right=.975, top=.79, bottom=.11, wspace=.16, hspace=.4)
    for row, size in enumerate((.025, .1)):
        for col, (field, label, limit, ticks) in enumerate((
                ('C', 'Successes / 32', (-2, 34), [0, 8, 16, 26, 32]),
                ('C_length', 'Mean length (steps)', (0, 525), [0, 125, 250, 375, 500]),
                ('C_weighted_return', 'Mean weighted return', (0, 475), [0, 100, 200, 300, 400]))):
            ax = axes[row, col]
            ax.set_title((f'|α| = {size:g}    ' if not col else '') + label, loc='left', fontsize=11)
            ax.set_yticks(range(len(GROUPS)), list(GROUPS.values()) if not col else [''] * len(GROUPS))
            ax.set(ylim=(7.6, -.6), xlim=limit, xticks=ticks)
            ax.grid(axis='x')
            ax.set_axisbelow(True)
            if not col:
                ax.axvline(26, color='#777777', lw=1, ls='--')
            handles = []
            for sign in SIGNS:
                values = [float(data[f'{g}_{sign[0]*size:+.3f}'][field]) for g in GROUPS]
                handles.append(dots(ax, values, range(len(GROUPS)), sign))
    header(fig, 'C  /  Low-posture walking near 925k',
           'Each point averages or counts 32 paired starts. Dashed line marks the required 26 successes.', handles)
    fig.text(.035, .028, 'Signs refer to parameter differences. Layer-only changes use different L2 distances.  •  Training seed 202', fontsize=9)
    return fig


def behavior(drift, pairs):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8))
    fig.subplots_adjust(left=.12, right=.94, top=.78, bottom=.15, wspace=.31, hspace=.52)
    for row, group in enumerate(('late', 'hidden1')):
        a, b = axes[row]
        title = 'All layers' if not row else 'Hidden 1 only'
        a.set_title(title + '   /   Action RMS (% of range)', fontsize=11, loc='left')
        b.set_title(title + '   /   Mean angle RMS (rad)', fontsize=11, loc='left')
        a.set_yticks(range(4), ['Air', 'Touch', 'Support', 'All'])
        a.set(ylim=(3.6, -.6), xlim=(0, 8.4), xticks=[0, 2, 4, 6, 8])
        a.grid(axis='x')
        b.set(ylim=(0, .085), yticks=[0, .02, .04, .06, .08], xlim=(-10, 124), xticks=[-5, 5, 20, 50, 100])
        b.axvline(0, color='#888888', lw=.9)
        b.grid(axis='y')
        handles = []
        for sign in SIGNS:
            factor, color, marker, label = sign
            name = f'{group}_{factor*.1:+.3f}'
            x = [100 * float(drift[name, 'C', p]['rms']) if drift[name, 'C', p]['rms'] else None for p in PHASES]
            handles.append(dots(a, x, range(4), sign))
            values = [pairs[name, 'C'][f'angle_rms_{dt:+d}'] for dt in OFFSETS]
            b.plot(OFFSETS, values, color=color, marker=marker, ms=7, mec='white', mew=1,
                   lw=1.6, ls='-' if factor < 0 else '--')
            if values[-1] is not None:
                b.text(104, values[-1], f'{factor*.1:+.2f}', va='center', fontsize=9)
    axes[1, 1].set_xlabel('Steps from first reference touchdown (10 ms per step)')
    header(fig, 'C  /  Fixed inputs and closed-loop motion',
           'Left: identical 925k observations and preferences. Right: paired trajectories at the same time, with separate states.', handles)
    fig.text(.035, .025, 'Late direction, |α| = 0.10. Each angle point averages available pairs. The vertical line marks reference touchdown.', fontsize=9)
    return fig


def run(source, output):
    require(not output.is_symlink() and output.resolve().parent == (ROOT / 'runs').resolve(),
            'output must be a direct child of runs')
    data, drift, pairs = load(source)
    output.mkdir()
    write_csv(output / 'paired.csv', list(pairs.values()))
    style(THEMES['light'])
    for file, fig in [('contrasts.png', contrasts(data)), ('behavior.png', behavior(drift, pairs))]:
        fig.savefig(output / file, dpi=145)
        plt.close(fig)
    manifest = dict(source_audit=sha(source / 'audit.json'), script=sha(Path(__file__)),
                    style_script=sha(ROOT / 'scripts/plot_hopper_phase2a.py'),
                    outputs={p.name: sha(p) for p in output.iterdir()})
    (output / 'audit.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.output)
