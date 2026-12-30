"""Static comparison of pre-tanh and bounded preference differences at fixed states."""
import argparse
import json
from pathlib import Path

from scripts.plot_hopper_phase2a import THEMES, plt, read_csv, require, sha, style
from scripts.plot_hopper_update_audit import header

ORDER = ('AA', 'AB', 'Direct', 'AGN')
COLORS = ('#257de0', '#f47230', '#00846e', '#9747bc')


def run(source, output):
    require(not output.exists(), 'use a new output directory')
    m = json.loads((source/'audit.json').read_text())
    for name, h in m['outputs'].items():
        require(sha(source/name) == h, name)
    rows = read_csv(source/'early.csv')
    require(len(rows) == 55 and m['env_steps'] == m['updates'] == 0, 'unexpected input')
    style(THEMES['light'])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.subplots_adjust(left=.07, right=.97, bottom=.24, top=.76, wspace=.22)
    header(fig, 'Before and after the action bound / first ten actor updates',
           'Same 256 fixed A training states. Pre-bound gap is normalized by half the joint range; action gap by full range. No interpolation.')
    for i, name in enumerate(ORDER):
        part = sorted((r for r in rows if r['branch'] == name), key=lambda r: int(r['update']))
        x = [int(r['update']) for r in part]
        require(x == list(range(11)), 'incomplete updates')
        for ax, key, title in zip(axes, ('raw_gap', 'both_gap'),
                                  ('A/B difference before the output tanh', 'A/B difference after the action bound')):
            y = [float(r[key]) for r in part]
            ax.plot(x, y, color=COLORS[i], lw=1.85, ls=['-', '--', '-.', ':'][i], marker='soDX'[i],
                    markersize=[7, 5, 6, 5][i], label=f'{name}   {y[-1]:.3f}')
            ax.set_title(title, loc='left', fontsize=11)
            ax.set_xticks(list(range(11)))
            ax.set_xlim(-.4, 10.4)
            ax.grid(axis='y')
            ax.set_axisbelow(True)
            ax.set_xlabel('Actor update')
            ax.legend(loc='upper left', bbox_to_anchor=(0, -.17), ncol=4 if ax is axes[0] else 2,
                      frameon=False, fontsize=9, columnspacing=1.35, handlelength=1.85)
    output.mkdir(parents=True)
    fig.savefig(output/'preference.png', dpi=125)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    run(a.source, a.output)
