"""Zero-readout interventions on trusted FTN snapshots, with no online updates."""
import argparse
from hashlib import sha256
from pathlib import Path

import torch

from cmorl.analysis import write_table
from cmorl.avalanche_diagnostics import (_dataset, _diagnostic_rng, _digest, _fit_branch,
                                        _fitting_panel, _FittingQ)
from cmorl.boundary_checkpoint import load_stage, read_source
from cmorl.devices import isolated_rng
from cmorl.ftn_attribution import measure, prepare_branch
from cmorl.tracking import RunTracker


# The old timestep alone is a bias-correction control, not a recommended optimizer.
CONTROLS = ('keep', 'fresh', 'v_step', 'step_only', 'other_v_step', 'frozen')


# Preserve each tensor's entire empirical distribution, including zeros.
# Use the same permutation for both checkpoints and all teachers.
PERMUTATIONS = {'shuffle_1': 72401, 'shuffle_2': 72402}


def permute_second_moment(q, opt, seed):
    import random
    rng = random.Random(seed)
    for key, p in q.named_parameters():
        if key.startswith('heads.'):
            continue
        v = opt.state[p]['exp_avg_sq']
        indices = list(range(v.numel()))
        rng.shuffle(indices)
        v.copy_(v.reshape(-1)[indices].reshape(v.shape))


def intervention(agent, other, name):
    if name in PERMUTATIONS:
        q, opt = intervention(agent, other, 'v_step')
        permute_second_moment(q, opt, PERMUTATIONS[name])
        return q, opt
    if name not in CONTROLS:
        raise ValueError(name)
    q, opt = prepare_branch(agent, 'zero_reset_all' if name in ('fresh', 'frozen')
                           else 'zero_keep_backbone_adam')
    donor = dict(other.q.named_parameters())
    for key, p in q.named_parameters():
        if key.startswith('heads.'):
            if p in opt.state or torch.count_nonzero(p):
                raise ValueError('Expected freshly zeroed heads')
            continue
        if name == 'frozen':
            p.requires_grad_(False)
        if name in ('v_step', 'step_only', 'other_v_step'):
            s = opt.state[p]
            if set(s) != {'step', 'exp_avg', 'exp_avg_sq'}:
                raise ValueError('Expected standard Adam state')
            s['exp_avg'].zero_()
            if name == 'step_only':
                s['exp_avg_sq'].zero_()
            if name == 'other_v_step':
                v = other.q_optimizer.state[donor[key]]['exp_avg_sq']
                if v.shape != p.shape:
                    raise ValueError('Mismatched donor parameter')
                s['exp_avg_sq'].copy_(v)
    return q, opt


def first_step(agent, other, name, x, y):
    q, opt = intervention(agent, other, name)
    body = [p for key, p in q.named_parameters() if not key.startswith('heads.')]
    old = [p.detach().clone() for p in body]
    model = _FittingQ(q)
    loss = torch.nn.MSELoss()(model(x), y)
    loss.backward()
    if any(p.grad is not None and torch.count_nonzero(p.grad) for p in body):
        raise RuntimeError('Zero readout passed a nonzero first gradient')
    opt.step()
    movement = sum(float((p.detach() - a).square().sum()) for p, a in zip(body, old)) ** 0.5
    if name != 'keep' and movement:
        raise RuntimeError('Unexpected backbone drift')
    return movement, _digest(q.heads.state_dict())


def second_step(agent, other, name, x, y):
    """Measure the first nonzero backbone gradient after clearing momentum."""
    if name not in ('v_step', 'step_only', 'other_v_step', 'fresh', *PERMUTATIONS):
        raise ValueError(name)
    q, opt = intervention(agent, other, name)
    model = _FittingQ(q)
    criterion = torch.nn.MSELoss()
    criterion(model(x), y).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    loss = criterion(model(x), y)
    loss.backward()
    body = [p for k, p in q.named_parameters() if not k.startswith('heads.')]
    start = _digest((q.state_dict(), [p.grad for p in body]))
    old = [p.detach().clone() for p in body]
    opt.step()
    diff = [a - p.detach() for a, p in zip(old, body)]
    descent = sum(float((p.grad * d).sum()) for p, d in zip(body, diff))
    movement = sum(float(d.square().sum()) for d in diff) ** .5
    return dict(start=start, first=float(loss.detach()), second=float(criterion(model(x), y).detach()),
                movement=movement, linear_decrease=descent)


def trace_second_step(root, output):
    import json
    source, config = read_source(root)
    seed = config['seed']
    stages = {s: load_stage(root, s-1, source, config) for s in (1, 5)}
    rows = []
    for mode, names in [('adam', ('fresh', 'step_only', 'other_v_step', 'v_step')),
                        ('alignment', tuple(PERMUTATIONS))]:
        directory = root.parent/f'ftn7-wide-{mode}-20261214-s{seed}'
        data = directory/'evaluation'/'diagnostics.jsonl'
        manifest = json.loads((directory/'manifest.json').read_text())
        hashes = {item['path']:item['sha256'] for item in manifest['artifacts']}
        if manifest['status'] != 'completed' or hashes['evaluation/diagnostics.jsonl'] != sha256(data.read_bytes()).hexdigest():
            raise ValueError('Unverified replay')
        for rec in map(json.loads, data.read_text().splitlines()):
            stage, teacher = rec['stage_index']+1, rec['teacher']
            agent, digest = stages[stage]
            x, y, panel = _fitting_panel(teacher, 256, 2, next(agent.q.parameters()).dtype)
            if digest != rec['checkpoint_sha256'] or panel != rec['panel']:
                raise ValueError('Wrong checkpoint or panel')
            for name in names:
                entry = second_step(agent, stages[6-stage][0], name, x, y)
                if [entry['first'], entry['second']] != rec['branches'][name]['per_update_loss'][:2]:
                    raise ValueError('Second update mismatch')
                rows.append(dict(seed=seed, stage=stage, teacher=teacher, branch=name, checkpoint=digest, **entry))
    for stage in (1, 5):
        for teacher in range(271828, 271831):
            group = [r for r in rows if r['stage'] == stage and r['teacher'] == teacher]
            if len({r['start'] for r in group}) != 1 or len({r['branch'] for r in group}) != 6:
                raise ValueError('Second update requires identical initial parameters and gradients')
    write_table(output, rows)


def run(root, output, *, alignment=False):
    from avalanche.benchmarks.scenarios.dataset_scenario import benchmark_from_datasets
    source, config = read_source(root)
    if len(config['schedule']) != 5 or config['recycling']['method'] != 'none' or config['weight_decay']:
        raise ValueError('Expected FTN baseline with no weight decay')
    d = config['diagnostics']
    teachers = list(range(d['seed'], d['seed'] + 3))
    config['adam_probe'] = dict(source=source['run_id'], source_config=source['config_sha256'],
                                source_manifest=sha256((root/'manifest.json').read_bytes()).hexdigest(),
                                teachers=teachers, conditions=list(CONTROLS), stages=[1, 5])
    if alignment:
        config['adam_probe'].update(conditions=['v_step', *PERMUTATIONS], permutations=PERMUTATIONS)
    config['recording'].update(checkpoints=False, tensorboard=False)
    rows = []
    with RunTracker(output, config, tensorboard=False) as tracker:
        tracker.manifest['purpose'] = 'isolated_zero_head_adam_state_interventions'
        with isolated_rng('cpu', config['seed']):
            stages = {s: load_stage(root, s-1, source, config) for s in (1, 5)}
        for stage, (agent, digest) in stages.items():
            other, donor_digest = stages[6-stage]
            tracker.set_context(stage_index=stage-1, stage=agent.stage.name, update=agent.update_count,
                                stage_step=config['steps_per_stage'], environment_step=stage*config['steps_per_stage'])
            for teacher in teachers:
                with _diagnostic_rng(teacher):
                    x, y, panel = _fitting_panel(teacher, d['fitting_samples'], 2, next(agent.q.parameters()).dtype)
                    data = _dataset(x, y)
                    benchmark = benchmark_from_datasets(train=[data], test=[data])
                    branches, starts, heads = {}, set(), set()
                    for name in config['adam_probe']['conditions']:
                        movement, head = first_step(agent, other, name, x, y)
                        heads.add(head)
                        q, opt = intervention(agent, other, name)
                        weights = _digest([p for k, p in q.named_parameters() if not k.startswith('heads.')])
                        result = _fit_branch(q, opt, benchmark, x, y, d['fitting_updates'])
                        if name == 'frozen' and weights != _digest([p for k, p in q.named_parameters() if not k.startswith('heads.')]):
                            raise RuntimeError('Frozen backbone changed')
                        starts.add((result['initial_weights_sha256'], result['initial_loss']))
                        result['first_backbone_change_l2'] = movement
                        branches[name] = result
                        rows.append(dict(seed=config['seed'], teacher=teacher, stage=stage, branch=name,
                                         first_backbone_change_l2=movement, **measure(result)))
                    if len(starts) != 1 or len(heads) != 1:
                        raise RuntimeError('Mismatched initialization or head update')
                    tracker.diagnostic(dict(type='adam_probe', panel=panel, teacher=teacher, branches=branches,
                                            betas=list(opt.param_groups[0]['betas']), checkpoint_sha256=digest,
                                            other_checkpoint_sha256=donor_digest))
        write_table(output/'evaluation'/'adam.csv', rows)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--alignment', action='store_true', help='Compare native v to two within-tensor permutations')
    mode.add_argument('--second-step', action='store_true', help='Trace the first shared gradient against existing runs into CSV')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.second_step:
        trace_second_step(args.run, args.output)
    else:
        print(args.output, len(run(args.run, args.output, alignment=args.alignment)), 'fits')
