"""Re-test trusted local FTN stage checkpoints on a new teacher without online training."""

import argparse
from hashlib import sha256
from pathlib import Path
import time

import torch

from cmorl.analysis import write_table
from cmorl.avalanche_diagnostics import run_fitting_probe
from cmorl.boundary_checkpoint import load_stage, read_source
from cmorl.diagnostics import MAX_FITTING_UPDATES
from cmorl.devices import isolated_rng
from cmorl.tracking import RunTracker


def refit(root, output, teacher_seed, stages, updates=None):
    source, config = read_source(root)
    origin = config.get('continuation', {})
    offset = origin.get('source_stage_count', 5 if origin else 0)
    if not stages or len(set(stages)) != len(stages) or any(not 1 <= s - offset <= len(config['schedule']) for s in stages):
        raise ValueError('Use distinct one-based stage numbers in the original schedule')
    options = config['diagnostics']
    if updates is None:
        updates = options['fitting_updates']
    if not (0 < updates <= MAX_FITTING_UPDATES and 0 <= teacher_seed < 2 ** 63):
        raise ValueError('Invalid fitting budget or teacher seed')
    # Keep source and refit metadata separate. These records contain zero online steps.
    config['refit'] = dict(source_run=source['run_id'], source_config_sha256=source['config_sha256'],
                           source_manifest_sha256=sha256((root / 'manifest.json').read_bytes()).hexdigest(),
                           stages=stages, teacher_seed=teacher_seed, updates=updates)
    config['recording'].update(checkpoints=False, tensorboard=False)
    config['device'] = 'cpu'
    options.update(seed=teacher_seed, fitting_updates=updates)
    rows, cache = [], {}
    with RunTracker(output, config, tensorboard=False) as tracker:
        tracker.manifest['purpose'] = 'checkpoint_refit_no_online_steps'
        for stage in stages:
            with isolated_rng('cpu', config['seed']):
                agent, digest = load_stage(root, stage - 1, source, config)
                started = time.monotonic()
                result = run_fitting_probe(agent, seed=teacher_seed, samples=options['fitting_samples'],
                                           updates=updates, boundary_plasticity=True, fresh_cache=cache)
                elapsed = time.monotonic() - started
            tracker.set_context(stage=agent.stage.name, stage_index=stage - 1, update=agent.update_count,
                                stage_step=config['steps_per_stage'],
                                environment_step=origin.get('initial_steps', 0) + (stage - offset) * config['steps_per_stage'])
            tracker.diagnostic(dict(type='checkpoint_refit', checkpoint_sha256=digest,
                                    seconds=elapsed, result=result))
            for name, branch in result['branches'].items():
                rows.append(dict(seed=config['seed'], teacher_seed=teacher_seed, stage=stage, branch=name,
                                 panel=result['panel']['panel_sha256'], updates=updates,
                                 reused=name in result['reused_branches'], initial=branch['initial_loss'],
                                 average=branch['time_average_loss'], final=branch['final_loss']))
        write_table(output / 'evaluation' / 'refit.csv', rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--teacher-seed', type=int, required=True)
    parser.add_argument('--stages', nargs='+', type=int, default=[1, 5])
    parser.add_argument('--updates', type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = refit(args.run, args.output, args.teacher_seed, args.stages, args.updates)
    print(args.output, [row['average'] for row in rows if row['branch'] == 'zero_heads_new_adam'])


if __name__ == '__main__':
    main()
