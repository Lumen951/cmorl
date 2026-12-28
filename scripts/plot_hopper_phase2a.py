"""Plot completed Phase 2A logs without training or changing source runs.

Outputs raw CSV tables, light/dark PNGs, and light SVG/PDF figures. Curves are
unsmoothed checkpoint observations from one training seed, not confidence bands.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
THEMES = {
    'light': dict(surface='#ffffff', text='#191919', muted='#666666', grid='#e7e7e7',
                  spine='#c2c2c2', colors=['#257de0', '#f47230']),
    'dark': dict(surface='#191919', text='#efefef', muted='#9c9c9c', grid='#303030',
                 spine='#474747', colors=['#338ced', '#e76624']),
}
METRICS = [('score', 'Mean episode return', None),
           ('completion_pct', 'Healthy full-length forward episodes (%)', (-3, 108)),
           ('speed_mps', 'Mean of episode speeds (m/s)', None),
           ('distance_m', 'Mean net distance (m)', None)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def load_run(path, algo):
    m = json.loads((path / 'manifest.json').read_text())
    cfg = json.loads((path / 'config.resolved.json').read_text())
    require(m['status'] == 'completed', 'incomplete run')
    require(cfg['algo'] == algo and cfg['kwargs']['seed'] == 201, 'wrong development run')
    for name in ('evaluation/scalars.csv', 'evaluation/episodes.csv', 'config.resolved.json'):
        require(sha(path / name) == m['artifacts'][name], 'input fingerprint mismatch: ' + name)
    raw = read_csv(path / 'evaluation/scalars.csv')
    curve = []
    for row in raw:
        if row['panel'] == 'dev':
            curve.append(dict(algo=algo, step=int(row['step']),
                              **{k: float(row[k]) for k in ('score', 'length', 'speed_mps', 'distance_m')},
                              full_forward=int(row['full_forward']), episodes=int(row['episodes']),
                              completion_pct=100 * int(row['full_forward']) / int(row['episodes'])))
    require([r['step'] for r in curve] == list(range(5000, 1000001, 5000)), 'incomplete curve')
    require(all(r['episodes'] == 50 for r in curve), 'development panel changed')
    endpoints = [dict(algo=algo, **r) for r in raw if r['panel'] in ('best', 'final')]
    require(len(endpoints) == 2 and all(int(r['episodes']) == 32 for r in endpoints), 'missing check panel')
    return curve, endpoints


def style(theme):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'figure.facecolor': theme['surface'], 'axes.facecolor': theme['surface'],
                         'text.color': theme['text'], 'axes.labelcolor': theme['text'],
                         'axes.edgecolor': theme['spine'], 'xtick.color': theme['muted'],
                         'ytick.color': theme['muted'], 'grid.color': theme['grid'],
                         'grid.linewidth': .6, 'axes.spines.top': False, 'axes.spines.right': False,
                         'lines.solid_capstyle': 'round', 'svg.fonttype': 'none',
                         'legend.labelcolor': theme['text'], 'savefig.facecolor': theme['surface']})


def axis(ax, title):
    ax.set_title(title, loc='left', fontsize=11, pad=10)
    ax.grid(axis='y')
    ax.set_axisbelow(True)


def save(fig, out, stem, mode):
    fig.savefig(out / f'{stem}{"-dark" if mode == "dark" else ""}.png', dpi=180)
    if mode == 'light':
        for ext in ('svg', 'pdf'):
            fig.savefig(out / f'{stem}.{ext}')
    plt.close(fig)


def training_figure(curves, theme, late=False):
    panels = METRICS[:2] if late else METRICS
    fig, axes = plt.subplots(2, 1 if late else 2, figsize=(11.5, 7.3), squeeze=False)
    for ax, (key, title, ylim) in zip(axes.flat, panels):
        axis(ax, title)
        for i, algo in enumerate(('sac', 'td3')):
            rows = [r for r in curves[algo] if not late or r['step'] >= 900000]
            x, y = [r['step'] / 1000 for r in rows], [r[key] for r in rows]
            ax.plot(x, y, label=algo.upper(), color=theme['colors'][i], lw=1.5,
                    linestyle='-' if i == 0 else '--', marker=('o' if i == 0 else 's') if late else None,
                    markersize=6, markeredgecolor=theme['surface'], markeredgewidth=1)
            ax.annotate(f'{algo.upper()} {y[-1]:.0f}' if key != 'speed_mps' else f'{algo.upper()} {y[-1]:.2f}',
                        (x[-1], y[-1]), xytext=(8, 0), textcoords='offset points',
                        va='center', fontsize=9, color=theme['text'])
        ax.set_xlim(900 if late else 0, 1013 if late else 1130)
        ax.set_xticks(list(range(900, 1001, 20)) if late else list(range(0, 1001, 200)))
        ax.set_xlabel('Environment steps (thousands)')
        if ylim:
            ax.set_ylim(*ylim)
        else:
            ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
        if key == 'score':
            ax.legend(loc='lower right' if late else 'lower right', frameon=False, ncol=2)
        if late and key == 'score':
            for algo, step, text, xytext in [('td3', 980000, 'TD3: 0/50 at 980k', (941, 550)),
                                              ('sac', 1000000, 'SAC: 11/50 at 1M', (963, 1650))]:
                row = next(r for r in curves[algo] if r['step'] == step)
                ax.annotate(text, (step / 1000, row[key]), xytext=xytext,
                            arrowprops=dict(arrowstyle='-', color=theme['muted'], lw=.8), fontsize=9)
    fig.suptitle('Hopper-v5 | ' + ('Final 100k training steps' if late else 'Complete Phase 2A training history'),
                 x=.075, y=.975, ha='left', fontsize=15, fontweight='bold')
    fig.text(.075, .925, 'Training seed 201 | Same 50 development reset seeds | Deterministic evaluation every 5k steps',
             fontsize=9, color=theme['muted'])
    fig.text(.075, .03, 'Raw checkpoint means; no smoothing or seed uncertainty band. Lines connect observations only.\n'
             'Speed is averaged per episode; early termination can leave speed high while distance falls.',
             fontsize=9, color=theme['muted'])
    fig.subplots_adjust(left=.075, right=.94, top=.86, bottom=.15, hspace=.48, wspace=.25)
    return fig


def trace_figure(trace_rows, summary, theme):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.3), sharex=True)
    for col, case in enumerate(('failed_final', 'successful_final')):
        seed = summary['chosen'][case]
        for row, (key, title, threshold) in enumerate((('height_m', 'Torso height (m)', .7),
                                                       ('angle_rad', 'Torso angle (rad)', .2))):
            ax = axes[row, col]
            axis(ax, title + f' | reset {seed}')
            for i, panel in enumerate(('best', 'final')):
                values = [r for r in trace_rows if r['case'] == case and r['panel'] == panel]
                x, y = [float(r['time_s']) for r in values], [float(r[key]) for r in values]
                label = '970k best' if panel == 'best' else '1M final'
                ax.plot(x, y, color=theme['colors'][i], label=label, lw=1.5,
                        linestyle='-' if i == 0 else '--')
                if row == 0 and not (case == 'failed_final' and panel == 'final'):
                    ax.annotate(label, (x[-1], y[-1]), xytext=(5, 0), textcoords='offset points',
                                fontsize=9, va='center', color=theme['text'])
            for bound in ([threshold] if row == 0 else [-threshold, threshold]):
                ax.axhline(bound, color=theme['muted'], ls='--', lw=1)
            ax.text(.02, .03 if row == 0 else .965,
                    'Health limit: > 0.70 m' if row == 0 else 'Health range: -0.20 < angle < 0.20',
                    transform=ax.transAxes, fontsize=8, color=theme['muted'])
            ax.set_xlim(0, 9.05)
            ax.set_xticks([0, 2, 4, 6, 8])
            ax.set_ylim((.6, 1.9) if row == 0 else (-.24, .24))
            if row == 1:
                ax.set_xlabel('Episode time (seconds)')
        axes[0, col].legend(loc='upper center', frameon=False, fontsize=8)
    p = next(r for r in summary['panels'] if r['case'] == 'failed_final' and r['panel'] == 'final')
    axes[0, 0].annotate(f"1M final stops at {p['length'] * .008:.3f} s\nheight {p['final_height_m']:.3f} m",
                        (p['length'] * .008, p['final_height_m']), xytext=(3.2, .89),
                        arrowprops=dict(arrowstyle='-', color=theme['muted'], lw=.8), fontsize=9)
    fig.suptitle('SAC | Best and final policies from identical initial states',
                 x=.075, y=.975, ha='left', fontsize=15, fontweight='bold')
    fig.text(.075, .925, 'Left: smallest failed final check seed | Right: smallest successful final check seed',
             fontsize=9, color=theme['muted'])
    fig.text(.075, .03, 'Four descriptive replays; no training. Later visited states can differ. Each trace stops at termination.\n'
             'Cases were selected by reset-seed order after observing outcomes; these are not population estimates.',
             fontsize=9, color=theme['muted'])
    fig.subplots_adjust(left=.075, right=.94, top=.86, bottom=.15, hspace=.4, wspace=.25)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sac', type=Path, required=True)
    p.add_argument('--td3', type=Path, required=True)
    p.add_argument('--traces', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    require(args.out.resolve().parent == (ROOT / 'runs').resolve(), 'use a new directory under runs/')
    require(not args.out.exists(), 'destination exists')
    curves, endpoints, inputs = {}, [], {}
    for algo in ('sac', 'td3'):
        path = getattr(args, algo)
        curves[algo], end = load_run(path, algo)
        endpoints.extend(end)
        for name in ('manifest.json', 'config.resolved.json', 'evaluation/scalars.csv', 'evaluation/episodes.csv'):
            inputs[str(path / name)] = sha(path / name)
    summary = json.loads((args.traces / 'summary.json').read_text())
    for path, expected in summary['inputs'].items():
        require(sha(Path(path)) == expected, 'trace source changed')
    require(Path(summary['source']).resolve() == args.sac.resolve(), 'trace from another run')
    traces = read_csv(args.traces / 'trajectories.csv')
    for item in summary['panels']:
        group = [r for r in traces if r['case'] == item['case'] and r['panel'] == item['panel']]
        require([int(r['episode_step']) for r in group] == list(range(item['length'] + 1)), 'missing trace step')
        require(abs(float(group[-1]['cumulative_score']) - item['score']) < 1e-6, 'trace score mismatch')
    for name in ('summary.json', 'trajectories.csv'):
        inputs[str(args.traces / name)] = sha(args.traces / name)
    args.out.mkdir(exist_ok=False)
    write_csv(args.out / 'training-curves.csv', curves['sac'] + curves['td3'])
    write_csv(args.out / 'check-endpoints.csv', endpoints)
    write_csv(args.out / 'sac-trajectories.csv', traces)
    for mode, theme in THEMES.items():
        style(theme)
        save(training_figure(curves, theme), args.out, 'training-curves', mode)
        save(training_figure(curves, theme, late=True), args.out, 'late-training', mode)
        save(trace_figure(traces, summary, theme), args.out, 'sac-height-traces', mode)
    provenance = dict(inputs=inputs, script_sha256=sha(Path(__file__)),
                      training_seed=201, matplotlib_version=matplotlib.__version__,
                      training_steps_added=0, evaluation_episodes_added=0,
                      note='Trace replays were generated separately; no training in either step.')
    with (args.out / 'provenance.json').open('x') as f:
        json.dump(provenance, f, indent=2, allow_nan=False)
    print(json.dumps(dict(output=str(args.out), figures=3, development_checkpoints=200,
                          trace_episodes=summary['episodes'], training_steps_added=0)))


if __name__ == '__main__':
    main()
