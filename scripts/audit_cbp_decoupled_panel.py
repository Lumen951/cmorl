"""Audit SPEC-020 fixed panels, gate candidate counts, and event plans before running."""
import argparse
import json
from pathlib import Path

import torch

from cmorl.decoupled_probe import _plan_snapshot, split_state_action_panel
from cmorl.refresh_probe import load_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for seed in (1, 2, 3):
        for stage in (4, 5):
            agent, checkpoint_hash, manifest = load_source(
                Path(f'runs/ftn7-wide-recycling-20261215-cbp-s{seed}'), stage)
            panel, meta, row_info = split_state_action_panel(agent, 916003 + seed + stage * 100)
            if meta['state_action_overlap'] != 0:
                raise ValueError('State-action overlap after split')
            base = _plan_snapshot(agent, panel)
            outgoing = _plan_snapshot(agent, panel, outgoing=True)
            adam = _plan_snapshot(agent, panel, adam=True)
            for layer, plan in enumerate(base):
                out, ada = outgoing[layer], adam[layer]
                common = min(plan['planned_count'], plan['candidate_count'],
                             out['candidate_count'], ada['candidate_count'])
                operation_count = min(plan['planned_count'], plan['candidate_count'])
                rows.append(dict(
                    seed=seed, stage=stage, layer=layer,
                    checkpoint_sha256=checkpoint_hash,
                    panel_sha256=meta['panel_sha256'],
                    unique_state_actions_total=meta['unique_state_actions_total'],
                    unique_state_actions_fit=meta['unique_state_actions_fit'],
                    unique_state_actions_heldout=meta['unique_state_actions_heldout'],
                    state_action_overlap=meta['state_action_overlap'],
                    fit_terminal_rows=meta['fit_terminal_rows'],
                    heldout_terminal_rows=meta['heldout_terminal_rows'],
                    pool_count=plan['pool_count'],
                    candidate_base=plan['candidate_count'],
                    candidate_outgoing=out['candidate_count'],
                    candidate_adam=ada['candidate_count'],
                    gate_excluded_outgoing=out['gate_excluded_count'],
                    gate_excluded_adam=ada['gate_excluded_count'],
                    planned_count=plan['planned_count'],
                    budget_before=plan['budget_before'],
                    budget_after=plan['budget_after'],
                    common_executable_count=common,
                    abandoned_planned=plan['planned_count'] - common,
                    operation_shortfall=plan['planned_count'] - operation_count,
                ))
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(rows, handle, indent=2, allow_nan=False)
    for row in rows:
        print(f"s{row['seed']} p{row['stage']} l{row['layer']}: pool={row['pool_count']} "
              f"cand base/out/adam={row['candidate_base']}/{row['candidate_outgoing']}/{row['candidate_adam']} "
              f"planned={row['planned_count']} common={row['common_executable_count']} "
              f"shortfall={row['abandoned_planned']} op_shortfall={row['operation_shortfall']}")
    if any(row['common_executable_count'] <= 0 for row in rows):
        raise ValueError('At least one planned selection event has no common executable candidates')


if __name__ == '__main__':
    main()
