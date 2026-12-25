"""SPEC-026. Does Q order preferences the same way as realized returns? Read-only."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean

from cmorl.hopper_trainer import resolve_stage
from cmorl.mo_hopper import OBJECTIVES
from scripts.probe_hopper_snapshots import save_csv

PAIRS = ('forward_energy', 'energy_low', 'low_forward')
ALIVE = 100.0


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        share = (i + j) / 2
        for k in range(i, j + 1):
            result[order[k]] = share
        i = j + 1
    return result


def spearman(a, b):
    if len(set(a)) == 1 or len(set(b)) == 1:
        return None
    ra, rb = ranks(a), ranks(b)
    ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid', type=Path, required=True, help='grid.csv from check_hopper_reuse')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = list(csv.DictReader(args.grid.open()))
    report, table = [], []
    for stage in sorted({r['stage'] for r in rows}):
        for steps in sorted({r['steps'] for r in rows}, key=int):
            for pair in PAIRS:
                first, second = (OBJECTIVES[i] for i in resolve_stage(pair))
                subset = [r for r in rows if (r['stage'], r['steps'], r['pair']) == (stage, steps, pair)]
                if not subset:
                    continue
                points = []
                for weight in range(11):
                    cells = [r for r in subset if float(r['weight']) == weight / 10]
                    w = weight / 10
                    q1 = mean(w * float(r['q1_' + first]) + (1 - w) * float(r['q1_' + second]) for r in cells)
                    q2 = mean(w * float(r['q2_' + first]) + (1 - w) * float(r['q2_' + second]) for r in cells)
                    realized = mean(w * float(r['g_' + first]) + (1 - w) * float(r['g_' + second]) for r in cells)
                    length = mean(float(r['length']) for r in cells)
                    points.append(dict(stage=stage, steps=int(steps), pair=pair, weight=w,
                                       q1=q1, q2=q2, realized=realized, length=length,
                                       alive=int(length >= ALIVE)))
                    table.append(points[-1])
                report.append(dict(stage=stage, steps=int(steps), pair=pair,
                                   rho_q1=spearman([p['q1'] for p in points], [p['realized'] for p in points]),
                                   rho_q2=spearman([p['q2'] for p in points], [p['realized'] for p in points]),
                                   alive=sum(p['alive'] for p in points),
                                   best_weight=max(points, key=lambda p: p['realized'])['weight'],
                                   best_q1_weight=max(points, key=lambda p: p['q1'])['weight']))
    save_csv(args.out / 'preference-reward.csv', table)
    save_csv(args.out / 'preference-rank.csv', report)
    print(report)


if __name__ == '__main__':
    main()
