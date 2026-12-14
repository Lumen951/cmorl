"""Match shared-layer Adam displacement norms on isolated FTN checkpoints."""
from hashlib import sha256
import argparse
import json
import math
from pathlib import Path

import torch

from cmorl.analysis import write_table
from cmorl.avalanche_diagnostics import (_dataset, _diagnostic_rng, _digest,
                                        _fit_branch, _fitting_panel)
from cmorl.boundary_checkpoint import load_stage, read_source
from cmorl.devices import isolated_rng
from cmorl.ftn_attribution import measure
from cmorl.tracking import RunTracker
from cmorl.adam_controls import PERMUTATIONS, intervention


CONDITIONS = ('v_step', *PERMUTATIONS, 'matched_1', 'matched_2')
SPLIT_CONDITIONS = ('v_step', 'matched_1', 'matched_2', 'split_1', 'split_2')
ATOL, RTOL = 2e-6, .005


def shared_groups(q, *, split_bias=False):
    """Keep GRU input/recurrent tensors together within each parameter kind."""
    modules = {'preference_encoder': q.preference_encoder}
    modules.update({f'shared.layers.{i}': layer for i, layer in enumerate(q.shared.layers)})
    groups = {}
    for name, module in modules.items():
        if not split_bias:
            groups[name] = list(module.parameters())
            continue
        for kind in ('weight', 'bias'):
            params = [p for key, p in module.named_parameters() if key.split('_')[0] == kind]
            if not params:
                raise ValueError(f'Missing {kind} in {name}')
            groups[f'{name}.{kind}'] = params
    expected = {id(p) for name, p in q.named_parameters() if not name.startswith('heads.')}
    actual = [id(p) for group in groups.values() for p in group]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError('Every shared parameter must belong to exactly one group')
    return groups


def norm(values):
    return sum(float(v.double().square().sum()) for v in values) ** .5


class MatchLayerNorm:
    """Native-v shadow state follows candidate gradients, not an independent fit.

    Both optimizers propose a step from the candidate's current parameters. Only
    the shuffled candidate proposal is applied, rescaled once per shared group.
    The output heads and both optimizers' moment recurrences remain untouched.
    Install only after making isolated q/Adam copies; no closures or serialization.
    """
    def __init__(self, q, optimizer, native_q, native_optimizer, *, split_bias=False):
        self.optimizer = optimizer
        self.native_optimizer = native_optimizer
        self.parameters = dict(q.named_parameters())
        self.native_parameters = dict(native_q.named_parameters())
        if self.parameters.keys() != self.native_parameters.keys():
            raise ValueError('Mismatched shadow parameter names')
        if any(p is self.native_parameters[name] for name, p in self.parameters.items()):
            raise ValueError('Shadow parameters must be isolated')
        if _digest(q.state_dict()) != _digest(native_q.state_dict()):
            raise ValueError('Shadow must start at the same parameters')
        self.groups = shared_groups(q, split_bias=split_bias)
        self.names = {id(p): name for name, p in self.parameters.items()}
        self.original_step = optimizer.step
        self.rows = []
        self.updates = 0
        optimizer.step = self.step

    def step(self, closure=None):
        if closure is not None:
            raise ValueError('Norm matching requires externally computed full-batch gradients')
        with torch.no_grad():
            old = {name: p.detach().clone() for name, p in self.parameters.items()}
            for name, p in self.parameters.items():
                shadow = self.native_parameters[name]
                shadow.copy_(p)
                shadow.grad = None if p.grad is None else p.grad.detach().clone()
        self.native_optimizer.step()
        result = self.original_step()
        with torch.no_grad():
            for group, params in self.groups.items():
                keys = [self.names[id(p)] for p in params]
                target = [self.native_parameters[k] - old[k] for k in keys]
                proposed = [self.parameters[k] - old[k] for k in keys]
                native_norm, proposed_norm = norm(target), norm(proposed)
                if not all(map(math.isfinite, (native_norm, proposed_norm))):
                    raise ValueError('Nonfinite optimizer proposal')
                if proposed_norm == 0 and native_norm != 0:
                    raise RuntimeError('Cannot give a zero proposal a nonzero direction')
                scale = native_norm / proposed_norm if proposed_norm else 1.
                if scale != 1.:
                    for key, delta in zip(keys, proposed):
                        self.parameters[key].copy_(old[key] + scale * delta)
                actual_norm = norm([self.parameters[k] - old[k] for k in keys])
                error = abs(actual_norm - native_norm)
                if error > ATOL + RTOL * native_norm:
                    raise RuntimeError('Realized displacement exceeds norm-matching tolerance')
                dot = sum(float((a.double() * b.double()).sum()) for a, b in zip(target, proposed))
                cosine = dot / (native_norm * proposed_norm) if native_norm * proposed_norm else None
                self.rows.append(dict(update=self.updates + 1, group=group,
                                      native_l2=native_norm, proposed_l2=proposed_norm,
                                      actual_l2=actual_norm, absolute_error=error, scale=scale,
                                      proposal_cosine=cosine))
        self.updates += 1
        return result


def verified_references(root, seed, mode):
    directory = root.parent / f'ftn7-wide-{mode}-20261214-s{seed}'
    manifest = json.loads((directory / 'manifest.json').read_text())
    path = directory / 'evaluation' / 'diagnostics.jsonl'
    hashes = {a['path']: a['sha256'] for a in manifest['artifacts']}
    if manifest['status'] != 'completed' or sha256(path.read_bytes()).hexdigest() != hashes['evaluation/diagnostics.jsonl']:
        raise ValueError(f'Unverified {mode} reference')
    records = {(r['stage_index'] + 1, r['teacher']): r
               for r in map(json.loads, path.read_text().splitlines())}
    return records, hashes['evaluation/diagnostics.jsonl']


def run(root, output, *, split_bias=False):
    from avalanche.benchmarks.scenarios.dataset_scenario import benchmark_from_datasets
    source, config = read_source(root)
    d = config['diagnostics']
    if (config['width'], config['steps_per_stage'], d['fitting_samples'], d['fitting_updates']) != (512, 100002, 256, 1000):
        raise ValueError('This experiment requires the fixed wide baseline budget')
    if len(config['schedule']) != 5 or config['recycling']['method'] != 'none' or config['weight_decay']:
        raise ValueError('Expected five-stage baseline without replacement or weight decay')
    teachers = list(range(271828, 271831))
    conditions = SPLIT_CONDITIONS if split_bias else CONDITIONS
    references, ref_digest = verified_references(root, config['seed'], 'norm' if split_bias else 'alignment')
    config['norm_probe'] = dict(source=source['run_id'], source_config=source['config_sha256'],
                               source_manifest=sha256((root / 'manifest.json').read_bytes()).hexdigest(),
                               stages=[1, 5], teachers=teachers, conditions=list(conditions),
                               permutations=PERMUTATIONS, native_reference='same_candidate_parameters_and_gradients',
                               grouping='GRU_and_each_shared_Linear_including_biases', atol=ATOL, rtol=RTOL)
    if split_bias:
        config['norm_probe'].update(split_grouping='weight_and_bias_separately_per_GRU_and_Linear',
                                    reference_diagnostics_sha256=ref_digest)
    config['recording'].update(checkpoints=False, tensorboard=False)
    rows, movement_rows = [], []
    with RunTracker(output, config, tensorboard=False) as tracker:
        tracker.manifest['purpose'] = 'per_layer_step_norm_control_no_environment_interaction'
        for stage in (1, 5):
            with isolated_rng('cpu', config['seed']):
                agent, digest = load_stage(root, stage - 1, source, config)
            source_before = _digest((agent.q.state_dict(), agent.q_optimizer.state_dict()))
            tracker.set_context(stage_index=stage - 1, stage=agent.stage.name, update=agent.update_count,
                                stage_step=config['steps_per_stage'], environment_step=stage * config['steps_per_stage'])
            for teacher in teachers:
                with _diagnostic_rng(teacher):
                    x, y, panel = _fitting_panel(teacher, 256, 2, next(agent.q.parameters()).dtype)
                    data = _dataset(x, y)
                    benchmark = benchmark_from_datasets(train=[data], test=[data])
                    branches, starts = {}, set()
                    reference = references[stage, teacher]
                    if reference['checkpoint_sha256'] != digest or reference['panel'] != panel:
                        raise ValueError('Reference checkpoint or teacher mismatch')
                    for name in conditions:
                        separate = name.startswith('split_')
                        base_name = name.replace('matched_', 'shuffle_').replace('split_', 'shuffle_')
                        q, opt = intervention(agent, agent, base_name)
                        match = None
                        if separate or name.startswith('matched_'):
                            native_q, native_opt = intervention(agent, agent, 'v_step')
                            match = MatchLayerNorm(q, opt, native_q, native_opt, split_bias=separate)
                        result = _fit_branch(q, opt, benchmark, x, y, 1000)
                        starts.add((result['initial_weights_sha256'], result['initial_loss']))
                        if match:
                            if match.updates != 1000 or len(match.rows) != (10000 if separate else 5000):
                                raise RuntimeError('Wrong matching update/group budget')
                            movement_rows.extend(dict(seed=config['seed'], teacher=teacher, stage=stage,
                                                      branch=name, **r) for r in match.rows)
                        if separate:
                            paired = branches[name.replace('split_', 'matched_')]
                            if (paired['initial_optimizer_sha256'] != result['initial_optimizer_sha256'] or
                                    paired['per_update_loss'][0] != result['per_update_loss'][0]):
                                raise ValueError('Split and joint controls must share Adam start and first loss')
                        elif split_bias or not match:
                            old = reference['branches'][name]
                            for key in ('initial_weights_sha256', 'initial_optimizer_sha256',
                                        'initial_loss', 'per_update_loss'):
                                if result[key] != old[key]:
                                    raise ValueError(f'Original reference did not reproduce: {name}/{key}')
                        branches[name] = result
                        rows.append(dict(seed=config['seed'], teacher=teacher, stage=stage,
                                         branch=name, **measure(result)))
                    if len(starts) != 1:
                        raise RuntimeError('Unequal starting weights or predictions')
                    tracker.diagnostic(dict(type='norm_probe', teacher=teacher, panel=panel,
                                            checkpoint_sha256=digest, branches=branches))
                    print(f'seed={config["seed"]} stage={stage} teacher={teacher}: five fits verified', flush=True)
            if source_before != _digest((agent.q.state_dict(), agent.q_optimizer.state_dict())):
                raise RuntimeError('Source checkpoint changed')
        write_table(output / 'evaluation' / 'norm.csv', rows)
        write_table(output / 'evaluation' / 'movements.csv', movement_rows)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--split-bias', action='store_true',
                        help='Compare joint and separate weight/bias norms against the verified norm run')
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(args.output, len(run(args.run, args.output, split_bias=args.split_bias)), 'fits', flush=True)
