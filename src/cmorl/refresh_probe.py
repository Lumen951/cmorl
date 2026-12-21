"""Bounded, per-layer cause-conditioned refresh hypothesis test (SPEC-018).

Diagnostic labels are proxies, never established causes. Frozen TD fitting uses
only visible replay labels/completion. Privileged policy evaluation is separate.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
import random
import subprocess
import sys
import tomllib

import torch
from torch import nn
from torch.nn import functional as F

from .avalanche_diagnostics import _dataset, _diagnostic_rng, _digest
from .core3_probe import evaluate_agent, prepare_environment, restore_agent
from .plasticity import _clear_moments, recycle_units
from .recycling_probe import fixed_panel, tensor_hash
from .tracking import config_digest

ARMS = ('none', 'parameters_only', 'state_only', 'both', 'routed', 'random_routed')
THRESHOLDS = {'activation': .025, 'incoming_gradient': .025, 'suppression': .5}


def _finite(x):
    value = float(x)
    if not isfinite(value):
        raise ArithmeticError('Nonfinite diagnostic value')
    return value


def classify(activity, gradient, suppression, *, gradient_available):
    """Predeclared proxy rule; no heldout losses or policy scores enter it."""
    if gradient_available and activity <= THRESHOLDS['activation'] and gradient <= THRESHOLDS['incoming_gradient']:
        return 'low_signal', 'both'
    if activity > THRESHOLDS['activation'] and suppression is not None and suppression <= THRESHOLDS['suppression']:
        return 'active_suppressed', 'state_only'
    return 'ambiguous', 'none'


def diagnose(agent, panel):
    """Incoming-row gradients and Adam-v preconditioning, training half only."""
    agent.q_optimizer.zero_grad(set_to_none=True)
    F.mse_loss(agent.q(*[x[:256] for x in panel[:3]]), panel[3][:256]).backward()
    result = []
    groups = {id(p): group for group in agent.q_optimizer.param_groups for p in group['params']}
    for layer_index, (layer, activation) in enumerate(zip(agent.q.shared.layers, agent.q.shared.activations)):
        activity = activation.abs().mean(0)
        score = activity / activity.mean().clamp_min(1e-12)
        g = torch.cat((layer.weight.grad, layer.bias.grad[:, None]), 1)
        norms = g.norm(dim=1)
        mean_grad = float(norms.mean())
        grad_score = norms / norms.mean().clamp_min(1e-12)
        moments, epsilons = [], []
        for p in (layer.weight, layer.bias):
            state = agent.q_optimizer.state.get(p, {})
            beta2 = groups[id(p)]['betas'][1]
            step = float(state.get('step', 0))
            v = state.get('exp_avg_sq', torch.zeros_like(p))
            corrected = v / (1 - beta2 ** step) if step > 0 else torch.zeros_like(p)
            moments.append(corrected if p.ndim == 2 else corrected[:, None])
            epsilons.append(float(groups[id(p)]['eps']))
        if epsilons[0] != epsilons[1]:
            raise ValueError('Incoming weight and bias must use the same Adam epsilon')
        vhat = torch.cat(moments, 1)
        mean_v = float(vhat.mean())
        denominator = vhat.sqrt() + epsilons[0]
        uniform_denom = mean_v ** .5 + epsilons[0]
        old_step_norm = (g / denominator).norm(dim=1)
        uniform_step_norm = norms / uniform_denom
        for i in range(layer.out_features):
            ratio = (float(old_step_norm[i] / uniform_step_norm[i])
                     if float(norms[i]) > 0 and mean_v > 0 else None)
            label, action = classify(float(score[i]), float(grad_score[i]), ratio,
                                     gradient_available=mean_grad > 0)
            result.append(dict(layer=layer_index, index=i,
                normalized_activity=_finite(score[i]), incoming_gradient_l2=_finite(norms[i]),
                normalized_incoming_gradient=_finite(grad_score[i]),
                layer_mean_activity=_finite(activity.mean()), layer_mean_gradient=mean_grad,
                layer_mean_vhat=mean_v, gradient_available=mean_grad > 0,
                preconditioning_ratio_valid=ratio is not None,
                preconditioning_ratio=None if ratio is None else _finite(ratio),
                proxy_label=label, routed_action=action))
    agent.q_optimizer.zero_grad(set_to_none=True)
    return result


def select(agent, panel):
    """One native pre-optimizer CBP counterfactual on fitting first32 only."""
    chooser = deepcopy(agent)
    with torch.no_grad():
        chooser.q(*[x[:32] for x in panel[:3]])
    event = chooser.recycler.step(chooser.q, chooser.target, chooser.q_optimizer, chooser.update_count + 1)
    if event is None:
        raise ValueError('Native CBP selected no units; no fabricated selections')
    return {int(layer): list(indices) for layer, indices in event['layers'].items()}


@torch.no_grad()
def apply_actions(branch, layer, actions, proposals):
    """Apply one layer only: shared parameter proposals, union of moment slices."""
    incoming = branch.q.shared.layers[layer]
    new_incoming = proposals.shared.layers[layer]
    reset = torch.tensor([i for i, a in actions.items() if a in ('both', 'parameters_only')], dtype=torch.long)
    clear = torch.tensor([i for i, a in actions.items() if a in ('both', 'state_only')], dtype=torch.long)
    if len(reset):
        incoming.weight[reset] = new_incoming.weight[reset]
        incoming.bias[reset] = new_incoming.bias[reset]
        for consumer in branch.q.consumers(layer):
            consumer.weight.index_fill_(1, reset, 0)
    if len(clear):
        _clear_moments(branch.q_optimizer, incoming.weight, clear, 0)
        _clear_moments(branch.q_optimizer, incoming.bias, clear, 0)
        for consumer in branch.q.consumers(layer):
            _clear_moments(branch.q_optimizer, consumer.weight, clear, 1)


def branches_for_layer(agent, layer, indices, diagnosis, route_seed):
    """Random routing preserves exactly each layer's action counts."""
    if not indices or len(indices) != len(set(indices)):
        raise ValueError('Expected nonempty unique native indices')
    source = deepcopy(agent)
    generator = torch.Generator(device='cpu')
    generator.set_state(agent.recycler.generator.get_state().clone())
    recycle_units(source.q, source.target, source.q_optimizer,
                  {layer: torch.tensor(indices)}, generator)
    native = {row['index']: row['routed_action'] for row in diagnosis if row['layer'] == layer}
    routed = {i: native[i] for i in indices}
    shuffled = list(routed.values())
    random.Random(route_seed).shuffle(shuffled)
    randomized = dict(zip(indices, shuffled))
    assert Counter(routed.values()) == Counter(randomized.values())
    branches, actions = {}, {}
    for arm in ARMS:
        mapping = routed if arm == 'routed' else randomized if arm == 'random_routed' else {i: arm for i in indices}
        branch = deepcopy(agent)
        apply_actions(branch, layer, mapping, source.q)
        branches[arm], actions[arm] = branch, mapping
    return branches, actions


class _PanelQ(nn.Module):
    def __init__(self, q):
        super().__init__()
        self.q = q

    def forward(self, inputs):
        return self.q(inputs[:, :2], inputs[:, 2:4], inputs[:, 4:])


def fit_branch(branch, panel, updates, drift_panel):
    """Reuse the repository's exact Avalanche full-batch adaptation protocol."""
    from avalanche.benchmarks.scenarios.dataset_scenario import benchmark_from_datasets
    from avalanche.evaluation.metrics import loss_metrics
    from avalanche.training.plugins import EvaluationPlugin, SupervisedPlugin
    from avalanche.training.supervised import Naive

    inputs = torch.cat(panel[:3], dim=1)
    benchmark = benchmark_from_datasets(train=[_dataset(inputs[:256], panel[3][:256])],
                                        test=[_dataset(inputs[256:], panel[3][256:])])
    model = _PanelQ(branch.q)
    original_state = _digest(branch.q_optimizer.state_dict())
    trace = []

    @torch.no_grad()
    def measure(step):
        pred = model(inputs)
        drift_inputs, drift_reference = drift_panel
        drift = model(drift_inputs) - drift_reference
        trace.append(dict(fit_update=step,
            train_mse=_finite(F.mse_loss(pred[:256], panel[3][:256])),
            heldout_mse=_finite(F.mse_loss(pred[256:], panel[3][256:])),
            old_preference_output_mse=_finite(drift.square().mean()),
            old_preference_max_abs_shift=_finite(drift.abs().max())))

    class Trace(SupervisedPlugin):
        def before_training_exp(self, strategy, **kwargs):
            if _digest(strategy.optimizer.state_dict()) != original_state:
                raise RuntimeError('Avalanche adaptation changed copied Adam state')

        def after_training_iteration(self, strategy, **kwargs):
            if len(strategy.mb_y) != 256 or torch.count_nonzero(strategy.mb_task_id):
                raise RuntimeError('Expected one fixed full batch with task label zero')
            measure(len(trace))

    measure(0)
    evaluator = EvaluationPlugin(loss_metrics(experience=True), loggers=[], collect_all=False)
    strategy = Naive(model=model, optimizer=branch.q_optimizer, criterion=nn.MSELoss(),
                     train_mb_size=256, train_epochs=updates, eval_mb_size=256,
                     plugins=[Trace()], evaluator=evaluator, device='cpu', eval_every=-1)
    strategy.optimized_param_id = dict(model.named_parameters())
    strategy.train(benchmark.train_stream[0], eval_streams=[], num_workers=0,
                   shuffle=False, drop_last=False, pin_memory=False)
    metrics = strategy.eval(benchmark.test_stream, num_workers=0, shuffle=False, pin_memory=False)
    loss = [float(v) for k, v in metrics.items() if k.startswith('Loss_Exp/') and k.endswith('/Exp000')]
    if len(loss) != 1 or abs(loss[0] - trace[-1]['heldout_mse']) > 1e-7 + 1e-6 * abs(loss[0]):
        raise RuntimeError('Native Avalanche heldout evaluation disagrees with direct MSE')
    if strategy.clock.train_iterations != updates or len(trace) != updates + 1:
        raise RuntimeError('Avalanche update count mismatch')
    return trace, {k: _finite(v) for k, v in metrics.items()}


@torch.no_grad()
def old_preference_panel(agent, panel, stage):
    # Same current-stage replay inputs, only old preference pairs varied. This is
    # output preservation, not historical-state coverage or old reward accuracy.
    pairs = (('protein', 'carbs'), ('carbs', 'fats'), ('fats', 'vitamins'), ('vitamins', 'minerals'))
    known = list(agent.stage.known_ids)
    states, actions, weights = [], [], []
    for pair in pairs[:stage - 1]:
        p = torch.zeros(64, len(known))
        p[:, known.index(pair[0])] = .5
        p[:, known.index(pair[1])] = .5
        states.append(panel[0][:64]); actions.append(panel[1][:64]); weights.append(p)
    inputs = torch.cat((torch.cat(states), torch.cat(actions), torch.cat(weights)), 1)
    return inputs, _PanelQ(agent.q)(inputs).clone()


def load_source(run, stage):
    m = json.loads((run / 'manifest.json').read_text())
    cfg = tomllib.loads((run / 'config.resolved.toml').read_text())
    if m['status'] != 'completed' or cfg['recycling']['method'] != 'cbp' or config_digest(cfg) != m['config_sha256']:
        raise ValueError(f'Invalid source run {run}')
    path = run / f'checkpoints/stage-{stage - 1:02d}.pt'
    expected = next(a['sha256'] for a in m['artifacts'] if a['path'] == str(path.relative_to(run)))
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Checkpoint hash mismatch {path}')
    with _diagnostic_rng(0):
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['stage_count'] != stage or state['config']['seed'] != cfg['seed']:
            raise ValueError('Checkpoint identity mismatch')
        agent = restore_agent(state, device='cpu')
    if agent.q.shared.layers[0].out_features != 512:
        raise ValueError('Protocol expects width 512')
    return agent, expected, m


def _write_csv(path, rows):
    if not rows:
        return
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'xt', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=100)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--stages', type=int, nargs='+', default=[4, 5])
    parser.add_argument('--layers', type=int, nargs='+', default=[0, 1, 2, 3])
    args = parser.parse_args()
    if not 1 <= args.updates <= 100 or any(s not in (1, 2, 3) for s in args.seeds) or any(s not in (4, 5) for s in args.stages) or any(l not in range(4) for l in args.layers):
        raise ValueError('Bounded protocol: 1–100 updates, seeds1/2/3, stages4/5, layers0..3')
    if any(len(x) != len(set(x)) for x in (args.seeds, args.stages, args.layers)):
        raise ValueError('Duplicate cases are not independent repeats')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    source_paths = sorted(p for root in ('src', 'scripts', 'tests', 'configs')
                          for p in Path(root).rglob('*') if p.is_file() and p.suffix in ('.py', '.toml'))
    source_paths += [Path(p) for p in ('uv.lock', 'pyproject.toml', '.python-version',
                                     'docs/specs/018-cause-conditioned-refresh.md')]
    sources = {str(p): sha256(p.read_bytes()).hexdigest() for p in source_paths}
    source_digest = sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    manifest = dict(status='running', purpose='single_event_per_layer_frozen_td_refresh_proxy',
        argv=sys.argv, independent_training_seeds=args.seeds, stages=args.stages, layers=args.layers,
        updates_per_arm=args.updates, training_engine='avalanche.Naive',
        versions={p: version(p) for p in ('avalanche-lib', 'torch', 'numpy')},
        code={'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip())},
        environment_interactions=0, thresholds=THRESHOLDS, source_files=sources,
        source_sha256=source_digest, numerical_policy={'dtype': 'float32', 'normalization_floor': 1e-12,
            'preconditioning_epsilon': 'original_adam_group_eps', 'ratio_division': 'exact_if_nonzero'},
        optimizer_step_policy='retain_tensor_step_zero_selected_moments',
        initialization_policy='per_layer_reuse_snapshot_recycler_rng_same_proposals_for_all_arms',
        limitations=['diagnostic_proxies_not_verified_causes', 'one_layer_one_event_low_dose',
                     'old_output_on_current_replay_not_old_state_coverage',
                     'no_unseen_reward_or_online_policy_learning', 'slice_moment_reset_retains_tensor_step'])
    mp = args.output / 'manifest.json'
    mp.write_text(json.dumps(manifest, indent=2, allow_nan=False))
    summaries, protocols = [], []
    try:
        for seed in args.seeds:
            for stage in args.stages:
                run = Path(f'runs/ftn7-wide-recycling-20261215-cbp-s{seed}')
                agent, checkpoint_hash, original_manifest = load_source(run, stage)
                panel, indices = fixed_panel(agent, 916003 + seed + stage * 100)
                selected = select(agent, panel)
                diagnosis = diagnose(agent, panel)
                drift_panel = old_preference_panel(agent, panel, stage)
                definition, schedule, _ = prepare_environment(agent.config, Path('runs/assets/core3-ftn-17473bc2-20261203/fruit_data.py'))
                initial_policy = evaluate_agent(agent, definition, schedule[:stage])
                protocol = dict(seed=seed, stage=stage, checkpoint=str(run / f'checkpoints/stage-{stage-1:02d}.pt'),
                    checkpoint_sha256=checkpoint_hash, source_code=original_manifest['code'],
                    panel_sha256=tensor_hash(panel), train_replay_indices=indices[:256], heldout_replay_indices=indices[256:],
                    selection=selected, target_policy='original_target_frozen_into_labels_no_sync',
                    selection_policy='native_pre_optimizer_first32_train_inputs',
                    diagnosis_policy='first256_fit_rows_only', actions={},
                    random_routing_seeds={layer: 870011 + seed * 100 + stage * 10 + layer for layer in args.layers},
                    reference_policy=initial_policy)
                for row in diagnosis:
                    row['selected'] = row['index'] in selected.get(row['layer'], [])
                _write_csv(args.output / f'diagnosis-s{seed}-p{stage}.csv.gz', diagnosis)
                for layer in args.layers:
                    if layer not in selected:
                        raise ValueError('Expected native selection in every requested layer')
                    branches, actions = branches_for_layer(agent, layer, selected[layer], diagnosis, 870011 + seed * 100 + stage * 10 + layer)
                    protocol['actions'][layer] = actions
                    rows, policies = [], []
                    for arm, branch in branches.items():
                        with torch.no_grad():
                            immediate = (branch.q(*panel[:3]) - agent.q(*panel[:3])).abs()
                        event_mean, event_max = _finite(immediate.mean()), _finite(immediate.max())
                        event_policy = evaluate_agent(branch, definition, schedule[:stage])
                        with _diagnostic_rng(990031 + seed * 100 + stage * 10 + layer):
                            trace, metrics = fit_branch(branch, panel, args.updates, drift_panel)
                        final_policy = evaluate_agent(branch, definition, schedule[:stage])
                        identity = dict(seed=seed, stage=stage, layer=layer, arm=arm)
                        with torch.no_grad():
                            original_prediction = agent.q(*panel[:3])
                            pre = dict(fit_update=-1,
                                train_mse=_finite(F.mse_loss(original_prediction[:256], panel[3][:256])),
                                heldout_mse=_finite(F.mse_loss(original_prediction[256:], panel[3][256:])),
                                old_preference_output_mse=0., old_preference_max_abs_shift=0.)
                        rows.append({**identity, **pre})
                        rows.extend({**identity, **row} for row in trace)
                        for task in range(1, stage + 1):
                            before = initial_policy[f'phase-{task}']['mean_regret']
                            after = final_policy[f'phase-{task}']['mean_regret']
                            for step, evaluation in ((0, event_policy), (args.updates, final_policy)):
                                after = evaluation[f'phase-{task}']['mean_regret']
                                policies.append({**identity, 'task': task, 'fit_update': step,
                                                 'source_regret': before, 'regret': after, 'delta_regret': after - before})
                        values = [r['heldout_mse'] for r in trace]
                        auc = sum((a+b)/2 for a, b in zip(values, values[1:])) / args.updates
                        counts = Counter(actions[arm].values())
                        summaries.append({**identity, 'selected_units': len(selected[layer]),
                            'parameter_reset_units': counts['parameters_only'] + counts['both'],
                            'state_reset_units': counts['state_only'] + counts['both'],
                            'skipped_units': counts['none'], 'event_mean_abs_q_change': event_mean,
                            'event_max_abs_q_change': event_max, 'initial_heldout_mse': values[0],
                            'final_heldout_mse': values[-1], 'heldout_auc': auc,
                            'old_output_mse_final': trace[-1]['old_preference_output_mse'],
                            'avalanche_heldout_mse': next(v for k, v in metrics.items() if k.startswith('Loss_Exp/'))})
                    _write_csv(args.output / f'curves-s{seed}-p{stage}-l{layer}.csv.gz', rows)
                    _write_csv(args.output / f'policy-s{seed}-p{stage}-l{layer}.csv', policies)
                    print(f'Completed seed={seed} stage={stage} layer={layer}', flush=True)
                protocols.append(protocol)
        _write_csv(args.output / 'summary.csv', summaries)
        (args.output / 'protocol.json').write_text(json.dumps(protocols, indent=2, allow_nan=False))
        if manifest['source_files'] != {p: sha256(Path(p).read_bytes()).hexdigest() for p in sources}:
            raise RuntimeError('Source changed while the bounded probe was running')
        manifest['status'] = 'completed'
        manifest['artifacts'] = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(args.output.iterdir()) if p.is_file() and p.name != 'manifest.json'}
    except BaseException as exc:
        manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        mp.write_text(json.dumps(manifest, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
