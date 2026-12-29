"""Audit R1b holdout tables and plot direct, seen, and extended inputs.

Outputs a paired table and two PNGs. No policy or environment is loaded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.plot_hopper_phase2a import ROOT, THEMES, plt, read_csv, require, sha, style, write_csv

OBJECTS = ('step_925000', 'step_1000000', 'late_+0.100', 'hidden1_+0.100')
LABELS = {'step_925000': '925k', 'step_1000000': '1M (trained)',
          'late_+0.100': 'All layers +0.10', 'hidden1_+0.100': 'Hidden 1 +0.10'}
REQUESTS = ('A', 'B', 'C')
REQUEST_PREFERENCE = {'A': (.5, 0., .5, 0., 0.), 'B': (0., .5, .5, 0., 0.),
                      'C': (.5, 0., 0., .5, 0.)}
SOURCES = (('direct', '#257de0', 'o', -0.22, 'D  direct request'),
           ('seen', '#d65a1a', 's', 0.0, 'S  seen preference'),
           ('extended', '#1f8a70', '^', 0.22, 'E  extended preference'))


def load(source):
    audit = json.loads((source / 'audit.json').read_text())
    require(audit['status'] == 'completed' and audit['training_updates'] == 0
            and audit['inputs']['count'] == 21 and audit['inputs']['jump_weight_zero']
            and audit['calibration_episodes'] == 2688
            and 384 <= audit['holdout_episodes'] <= 768
            and audit['control_steps'] <= 1728000, 'incomplete R1b audit')
    require(sha(source / 'choices.csv') == audit['choices_sha256'], 'choices changed after freeze')
    for name, value in audit['outputs'].items():
        require(sha(source / name) == value, 'hash mismatch: ' + name)
    choices = read_csv(source / 'choices.csv')
    require(len(choices) == 24 and all(row['input'] in audit['inputs']['names'] for row in choices),
            'wrong choice table')
    summary = read_csv(source / 'holdout_summary.csv')
    require(len(summary) == 36, 'wrong holdout summary')
    held = read_csv(source / 'holdout.csv')
    require(len(held) == audit['holdout_episodes']
            and len({(row['object'], row['input'], row['reset_seed']) for row in held}) == len(held),
            'wrong holdout rows')
    for row in held:
        require(1 <= int(row['length']) <= 500, 'invalid episode length')
    return audit, choices, summary, held


def preference(text):
    values = tuple(float(v) for v in text.split(','))
    require(len(values) == 5 and abs(sum(values) - 1) < 1e-9 and values[4] == 0, 'bad preference')
    return values


def view(summary, choices):
    distance = {(row['object'], row['task'], row['source']):
                sum(abs(a - b) for a, b in zip(preference(row['input_preference']),
                                               REQUEST_PREFERENCE[row['task']]))
                for row in choices}
    rows = []
    for row in summary:
        key = row['object'], row['task'], row['source']
        if key not in distance:
            require(row['source'] == 'direct' and row['input'] == row['task'], 'missing choice')
            distance[key] = 0.
        rows.append(dict(object=row['object'], task=row['task'], source=row['source'],
                         input=row['input'], input_distance=distance[key],
                         successes=int(row['successes']), healthy_full=int(row['healthy_full']),
                         angle=int(row['angle']),
                         weighted_return=float(row['weighted_return']),
                         return_delta=float(row['return_delta']),
                         return_ci_low=float(row['return_ci_low']),
                         return_ci_high=float(row['return_ci_high']),
                         successes_delta=int(row['successes_delta']), rescued=int(row['rescued']),
                         lost=int(row['lost']),
                         cross_gap=None if row['cross_gap'] in ('', 'None') else float(row['cross_gap']),
                         cross_ok=None if row['cross_ok'] in ('', 'None') else row['cross_ok'] == 'True',
                         direct_a_gate=row['direct_a_gate'] == 'True'))
    require(len(rows) == 36 and all(0 <= row['successes'] <= 32 for row in rows), 'wrong view rows')
    return rows


def dots(ax, x, y, source):
    _, color, marker, offset, label = source
    return ax.plot(x, [value + offset for value in y], linestyle='none', marker=marker,
                   color=color, ms=7, mec='white', mew=1, label=label)[0]


def rows_for(rows, task, field):
    return [[float(next(r for r in rows if r['object'] == o and r['task'] == task
                        and r['source'] == s[0])[field]) for o in OBJECTS] for s in SOURCES]


def header(fig, title, subtitle, handles):
    fig.text(.035, .955, title, fontsize=16, weight='bold')
    fig.text(.035, .912, subtitle, fontsize=10, color='#505050')
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.03, .888), ncol=3,
               frameon=False, handletextpad=.2, columnspacing=1.2)


def retrieval(rows):
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.9))
    fig.subplots_adjust(left=.155, right=.975, top=.80, bottom=.155, wspace=.16, hspace=.46)
    y = list(range(len(OBJECTS)))
    handles = []
    for col, task in enumerate(REQUESTS):
        for band, (field, title, limit, ticks) in enumerate((
                ('successes', f'{task}  /  holdout successes of 32', (-1.4, 33.4),
                 [0, 8, 16, 26, 32]),
                ('weighted_return', f'{task}  /  mean weighted return', (0, 480),
                 [0, 120, 240, 360, 480]))):
            ax = axes[band, col]
            ax.set_title(title, loc='left', fontsize=10.5)
            ax.set_yticks(y, list(LABELS[o] for o in OBJECTS) if not col else [''] * len(OBJECTS))
            ax.set(ylim=(len(OBJECTS) - .45, -.55), xlim=limit, xticks=ticks)
            ax.grid(axis='x')
            ax.set_axisbelow(True)
            if field == 'successes':
                ax.axvline(26, color='#777777', lw=1, ls='--')
            for source, values in zip(SOURCES, rows_for(rows, task, field)):
                marker = dots(ax, values, y, source)
                if not col and not band:
                    handles.append(marker)
    header(fig, 'Hopper 925k R1b  /  Which input recovers each old request?',
           'Frozen actors, 32 new holdout starts. Dashed line is the shared 26 of 32 threshold.',
           handles)
    fig.text(.035, .028, 'D inputs the request itself. S picks one of the three trained preferences, '
             'E one of 21 including mixes. Choices are fixed on a separate panel.  '
             '•  Seed 202  •  Zero updates', fontsize=9)
    return fig


def cross(rows):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    fig.subplots_adjust(left=.205, right=.975, top=.70, bottom=.20, wspace=.34)
    y = list(range(len(OBJECTS)))
    handles = []
    for ax, (task, title, limit, ticks, threshold) in zip(axes, (
            ('B', 'B  /  mean speed minus direct A (m/s)', (-.02, 1.02),
             [0, .25, .5, .75, 1.], .5),
            ('C', 'C  /  mean height minus direct A (m)', (-.20, .03),
             [-.2, -.15, -.1, -.05, 0], -.1))):
        ax.set_title(title, loc='left', fontsize=10.5)
        ax.set_yticks(y, [LABELS[o] for o in OBJECTS])
        ax.set(ylim=(len(OBJECTS) - .55, -.45), xlim=limit, xticks=ticks)
        ax.grid(axis='x')
        ax.set_axisbelow(True)
        ax.axvline(threshold, color='#777777', lw=1, ls='--')
        for source, values in zip(SOURCES, rows_for(rows, task, 'cross_gap')):
            marker = dots(ax, values, y, source)
            if task == 'B':
                handles.append(marker)
    header(fig, 'Hopper 925k R1b  /  Does the recovered behaviour still separate?',
           'Each value is compared with direct A from the same object on the same holdout starts.',
           handles)
    footnote = ('Dashed line is the shared threshold. Gaps for a request that itself failed come '
                'from short episodes and are descriptive only.')
    if any(not r['direct_a_gate'] for r in rows):
        footnote += '  Direct A missed its gate for the starred object.'
    fig.text(.035, .028, footnote, fontsize=9)
    return fig


def run(source, output):
    require(not output.is_symlink() and output.resolve().parent == (ROOT / 'runs').resolve(),
            'output must be a direct child of runs')
    audit, choices, summary, held = load(source)
    rows = view(summary, choices)
    output.mkdir()
    write_csv(output / 'recovery.csv', rows)
    style(THEMES['light'])
    for name, fig in [('retrieval.png', retrieval(rows)), ('cross-request.png', cross(rows))]:
        fig.savefig(output / name, dpi=145)
        plt.close(fig)
    manifest = dict(source_audit=sha(source / 'audit.json'), script=sha(Path(__file__)),
                    style_script=sha(ROOT / 'scripts/plot_hopper_phase2a.py'),
                    holdout_episodes=audit['holdout_episodes'],
                    outputs={path.name: sha(path) for path in output.iterdir() if path.is_file()})
    (output / 'audit.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.output)
