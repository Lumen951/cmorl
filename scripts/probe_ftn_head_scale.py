"""Sweep paired readout scales on two FTN snapshots without online training."""

import argparse
from pathlib import Path

import torch

from cmorl.analysis import write_table
from cmorl.avalanche_diagnostics import _dataset, _diagnostic_rng, _fit_branch, _fitting_panel
from cmorl.boundary_checkpoint import load_stage, read_source
from cmorl.devices import isolated_rng
from cmorl.ftn_attribution import measure, prepare_branch
from cmorl.tracking import RunTracker


SCALES = (0.0, 0.1, 0.3, 1.0)
STAGES = (1, 5)


def run(root, output):
    from avalanche.benchmarks.scenarios.dataset_scenario import benchmark_from_datasets

    source, config = read_source(root)
    if len(config['schedule']) != 5 or config['recycling']['method'] != 'none':
        raise ValueError('Expected a five-stage FTN baseline')
    options = config['diagnostics']
    teacher = options['seed']
    samples = options['fitting_samples']
    updates = options['fitting_updates']
    config['recording'].update(checkpoints=False, tensorboard=False)
    config['head_scale_probe'] = dict(source=source['run_id'], source_config=source['config_sha256'],
                                     scales=list(SCALES), stages=list(STAGES), teacher=teacher,
                                     samples=samples, updates=updates)
    rows = []
    with RunTracker(output, config, tensorboard=False) as tracker:
        tracker.manifest['purpose'] = 'checkpoint_head_scale_probe_no_online_steps'
        for stage in STAGES:
            with isolated_rng('cpu', config['seed']):
                agent, digest = load_stage(root, stage - 1, source, config)
            with _diagnostic_rng(teacher):
                inputs, targets, panel = _fitting_panel(teacher, samples, 2, next(agent.q.parameters()).dtype)
                dataset = _dataset(inputs, targets)
                benchmark = benchmark_from_datasets(train=[dataset], test=[dataset])
                tracker.set_context(stage_index=stage - 1, stage=agent.stage.name, update=agent.update_count,
                                    stage_step=config['steps_per_stage'], environment_step=stage * config['steps_per_stage'])
                zero_loss = None
                for scale in SCALES:
                    for residual in ((False, True) if scale else (False,)):
                        q, opt = prepare_branch(agent, 'random_full' if scale else 'zero_reset_all')
                        with torch.no_grad():
                            for parameter in q.heads.parameters():
                                parameter.mul_(scale)
                        result = _fit_branch(q, opt, benchmark, inputs, targets, updates, residual=residual)
                        if scale == 0:
                            zero_loss = result['initial_loss']
                        if residual and result['initial_loss'] != zero_loss:
                            raise RuntimeError('Prediction increments must match the zero-head starting loss')
                        row = dict(seed=config['seed'], teacher=teacher, stage=stage, scale=scale,
                                   residual=residual, **measure(result))
                        rows.append(row)
                        tracker.diagnostic(dict(type='head_scale_fit', **row, panel=panel,
                                                checkpoint_sha256=digest, result=result))
        write_table(output / 'evaluation' / 'head_scale.csv', rows)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(args.output, len(run(args.run, args.output)), 'measurements')
