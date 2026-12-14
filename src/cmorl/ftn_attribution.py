"""Paired interventions on snapshots only. No FTN labels enter teacher fitting."""

import argparse
from pathlib import Path

import torch

from .analysis import write_table
from .avalanche_diagnostics import (_cpu_pair, _dataset, _diagnostic_rng, _digest,
                                    _fit_branch, _fitting_panel, _keep_first_pair)
from .boundary_checkpoint import load_stage, read_source
from .devices import isolated_rng
from .tracking import RunTracker


# (readout initialization, retain backbone Adam, retain readout Adam, freeze backbone)
BRANCHES = {
    'original': ('old', True, True, False),
    'reset_head_adam': ('old', True, False, False),
    'reset_backbone_adam': ('old', False, True, False),
    'reset_all_adam': ('old', False, False, False),
    'zero_keep_backbone_adam': ('zero', True, False, False),
    'zero_reset_all': ('zero', False, False, False),
    'random_full': ('random', False, False, False),
    'random_frozen': ('random', False, False, True),
}


def _backbone_digest(q):
    return _digest((q.shared.state_dict(), q.preference_encoder.state_dict()))


def prepare_branch(agent, name):
    readout, keep_backbone, keep_head, frozen = BRANCHES[name]
    q, opt = _cpu_pair(agent.q, agent.q_optimizer)
    _keep_first_pair(q, opt)
    with isolated_rng('cpu', agent.config.seed + 17301), torch.no_grad():
        for head in q.heads:
            if readout == 'zero':
                head.weight.zero_()
                head.bias.zero_()
            elif readout == 'random':
                head.reset_parameters()
    for key, parameter in q.named_parameters():
        is_head = key.startswith('heads.')
        if not (keep_head if is_head else keep_backbone):
            opt.state.pop(parameter, None)
        if frozen and not is_head:
            parameter.requires_grad_(False)
    return q, opt


def measure(branch):
    curve = [branch['initial_loss'], *branch['per_update_loss']]
    tail = curve[branch['updates'] // 2:]
    return dict(initial=curve[0], average=branch['time_average_loss'], final=curve[-1],
                second_half=sum((a + b) / 2 for a, b in zip(tail, tail[1:])) / (len(tail) - 1))


RESIDUAL_BRANCHES = ('original', 'reset_all_adam', 'random_full')


def fit_ablation(agent, teacher, samples, updates, *, residual=False):
    with _diagnostic_rng(teacher):
        from avalanche.benchmarks.scenarios.dataset_scenario import benchmark_from_datasets
        x, y, panel = _fitting_panel(teacher, samples, 2, next(agent.q.parameters()).dtype)
        dataset = _dataset(x, y)
        benchmark = benchmark_from_datasets(train=[dataset], test=[dataset])
        results, starts = {}, {}
        for name in (RESIDUAL_BRANCHES if residual else BRANCHES):
            head, _, _, frozen = BRANCHES[name]
            q, opt = prepare_branch(agent, name)
            initial = _backbone_digest(q)
            readout = _digest(q.heads.state_dict())
            branch = _fit_branch(q, opt, benchmark, x, y, updates, residual=residual)
            start = (branch['initial_weights_sha256'], branch['initial_loss'])
            if starts.setdefault(head, start) != start:
                raise RuntimeError('Mismatched initial predictions')
            if frozen and initial != _backbone_digest(q):
                raise RuntimeError('Frozen features changed')
            branch.update(head_sha256=readout, backbone_sha256=initial)
            results[name] = branch
        return panel, results


def run(root, output, *, residual=False):
    source, config = read_source(root)
    options = config['diagnostics']
    if config['recycling']['method'] != 'none' or len(config['schedule']) != 5:
        raise ValueError('Expected a five-stage FTN baseline')
    config['recording'].update(checkpoints=False, tensorboard=False)
    teachers = list(range(options['seed'], options['seed'] + 3))
    config['attribution'] = dict(source=source['run_id'], source_config=source['config_sha256'],
                                 teachers=teachers, branches=list(RESIDUAL_BRANCHES if residual else BRANCHES),
                                 residual=residual, stages=[1, 5])
    rows, matches = [], {}
    with RunTracker(output, config, tensorboard=False) as tracker:
        tracker.manifest['purpose'] = 'checkpoint_ablation_no_online_steps'
        for stage in (1, 5):
            with isolated_rng('cpu', config['seed']):
                agent, digest = load_stage(root, stage - 1, source, config)
                tracker.set_context(stage_index=stage - 1, stage=agent.stage.name, update=agent.update_count,
                                    stage_step=config['steps_per_stage'], environment_step=stage * config['steps_per_stage'])
                for teacher in teachers:
                    panel, branches = fit_ablation(agent, teacher, options['fitting_samples'],
                                                   options['fitting_updates'], residual=residual)
                    if residual and len({b['initial_loss'] for b in branches.values()}) != 1:
                        raise RuntimeError('Unequal residual starts')
                    control = 'original' if residual else 'zero_reset_all'
                    match = (panel, branches['random_full']['head_sha256'], branches[control]['initial_loss'])
                    if matches.setdefault(teacher, match) != match:
                        raise RuntimeError('Unpaired teacher, zero start or random head')
                    tracker.diagnostic(dict(type='ablation', teacher=teacher, panel=panel,
                                            checkpoint_sha256=digest, branches=branches))
                    for name, branch in branches.items():
                        rows.append(dict(seed=config['seed'], teacher=teacher, stage=stage, branch=name,
                                         **measure(branch)))
        write_table(output / 'evaluation' / 'ablation.csv', rows)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--residual', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(args.output, len(run(args.run, args.output, residual=args.residual)), 'measurements')
