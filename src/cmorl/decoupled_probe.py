"""Bounded snapshot diagnostics for SPEC-020 decoupled refresh decisions.

Budget, eligibility, selection and operation are separated. Every branch starts
from the same trusted CBP checkpoint and fixed fitting panel; privileged policy
evaluation is separate from fitting labels and selection.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite, sqrt
from pathlib import Path
import random
import subprocess
import sys

import torch
from torch import nn
from torch.nn import functional as F

from .avalanche_diagnostics import _dataset, _diagnostic_rng, _digest
from .core3_probe import evaluate_agent, prepare_environment, sample_preferences
from .networks import bellman_target, completed_reward
from .plasticity import _clear_moments, select_from_plan
from .recycling_probe import tensor_hash
from .refresh_probe import _PanelQ, _finite, _write_csv, load_source, old_preference_panel

FTN_DATA = Path('runs/assets/core3-ftn-17473bc2-20261203/fruit_data.py')
SELECTION_ARMS = ('utility', 'random_eligible', 'outgoing_gate_utility', 'adam_gate_utility')
OPERATION_ARMS = ('none', 'parameters_only', 'state_only', 'both')
PHASES = ('selection', 'operation')
GATE_FRACTIONS = {'outgoing_fraction': .25, 'adam_fraction': .1}


def split_state_action_panel(agent, seed, fit_rows=256, heldout_rows=256):
    """Build a fixed panel with disjoint (state, action) groups across fit/heldout."""
    rng = random.Random(seed)
    items = list(agent.replay._items)
    groups = defaultdict(list)
    for index, item in enumerate(items):
        groups[(int(item.state), int(item.action))].append(index)
    keys = sorted(groups, key=lambda key: sha256(f'{key[0]}:{key[1]}'.encode()).hexdigest())
    rng.shuffle(keys)
    fit_pool, held_pool, fit_keys, held_keys = [], [], [], []
    for key in keys:
        if len(fit_pool) <= len(held_pool):
            fit_pool.extend(groups[key]); fit_keys.append(key)
        else:
            held_pool.extend(groups[key]); held_keys.append(key)
    if len(fit_pool) < fit_rows or len(held_pool) < heldout_rows:
        raise ValueError('Not enough transitions after state-action group split')
    fit_indices = rng.sample(sorted(fit_pool), fit_rows)
    held_indices = rng.sample(sorted(held_pool), heldout_rows)
    indices = fit_indices + held_indices
    transitions = [items[index] for index in indices]
    states = agent.states([item.state for item in transitions])
    actions = agent.actions([item.action for item in transitions])
    next_states = agent.states([item.next_state for item in transitions])
    dimension = len(agent.stage.known_ids)
    values = torch.tensor([[value if value is not None else 0.0
                            for value in item.reward.values[:dimension]]
                           for item in transitions], dtype=torch.float32)
    mask = torch.tensor([item.reward.observed_mask[:dimension]
                         for item in transitions], dtype=torch.bool)
    terminated = torch.tensor([item.terminated for item in transitions], dtype=torch.bool)
    preference_seed = seed + 500009
    preferences = sample_preferences(len(indices), dimension, random.Random(preference_seed))
    with torch.no_grad():
        prediction = agent.reward_table.predict(transitions, agent.stage.known_ids, device='cpu')
        rewards = completed_reward(prediction, values, mask)
        candidates = agent.action_values(agent.target, next_states, preferences)
        best = (candidates * preferences.unsqueeze(1)).sum(-1).argmax(-1)
        next_q = candidates[torch.arange(len(indices)), best]
        targets = bellman_target(rewards, next_q, terminated, agent.config.gamma)
    panel = (states, actions, preferences, targets)
    fit_sa = {(items[index].state, items[index].action) for index in fit_indices}
    held_sa = {(items[index].state, items[index].action) for index in held_indices}
    meta = dict(
        panel_sha256=tensor_hash(panel),
        train_replay_indices=fit_indices,
        heldout_replay_indices=held_indices,
        fit_rows=fit_rows,
        heldout_rows=heldout_rows,
        split_policy='state_action_sha256_shuffled_greedy_transition_balance',
        unique_state_actions_total=len(groups),
        unique_state_actions_fit=len(fit_sa),
        unique_state_actions_heldout=len(held_sa),
        state_action_overlap=len(fit_sa & held_sa),
        fit_pool_transitions=len(fit_pool),
        heldout_pool_transitions=len(held_pool),
        fit_pool_state_actions=len(fit_keys),
        heldout_pool_state_actions=len(held_keys),
        fit_terminal_rows=int(terminated[:fit_rows].sum()),
        heldout_terminal_rows=int(terminated[fit_rows:].sum()),
        fit_observed_label_entries=int(mask[:fit_rows].sum()),
        heldout_observed_label_entries=int(mask[fit_rows:].sum()),
        total_label_entries=int(mask.numel()),
        label_policy='visible_replay_labels_plus_original_reward_table_and_frozen_target',
        preference_seed=preference_seed,
    )
    return panel, meta, {'terminated': terminated, 'reward_mask': mask}


def _mean_or_none(values, mask):
    return _finite(values[mask].mean()) if bool(mask.any()) else None


def fit_branch_detailed(branch, panel, row_info, updates, drift_panel):
    """Avalanche full-batch adaptation with stratified heldout measurements."""
    from avalanche.benchmarks.scenarios.dataset_scenario import benchmark_from_datasets
    from avalanche.evaluation.metrics import loss_metrics
    from avalanche.training.plugins import EvaluationPlugin, SupervisedPlugin
    from avalanche.training.supervised import Naive

    inputs = torch.cat(panel[:3], dim=1)
    benchmark = benchmark_from_datasets(train=[_dataset(inputs[:256], panel[3][:256])],
                                        test=[_dataset(inputs[256:], panel[3][256:])])
    model = _PanelQ(branch.q)
    original_state = _digest(branch.q_optimizer.state_dict())
    terminated = row_info['terminated'].bool().cpu()
    reward_mask = row_info['reward_mask'].bool().cpu()
    trace = []

    @torch.no_grad()
    def measure(step):
        pred = model(inputs)
        error = (pred - panel[3]).square()
        train_err, held_err = error[:256], error[256:]
        train_term, held_term = terminated[:256], terminated[256:]
        train_mask, held_mask = reward_mask[:256], reward_mask[256:]
        drift_inputs, drift_reference = drift_panel
        drift = model(drift_inputs) - drift_reference
        trace.append(dict(
            fit_update=step,
            train_mse=_finite(train_err.mean()),
            heldout_mse=_finite(held_err.mean()),
            train_terminal_mse=_mean_or_none(train_err, train_term),
            train_nonterminal_mse=_mean_or_none(train_err, ~train_term),
            heldout_terminal_mse=_mean_or_none(held_err, held_term),
            heldout_nonterminal_mse=_mean_or_none(held_err, ~held_term),
            train_observed_label_mse=_mean_or_none(train_err, train_mask),
            train_completed_label_mse=_mean_or_none(train_err, ~train_mask),
            heldout_observed_label_mse=_mean_or_none(held_err, held_mask),
            heldout_completed_label_mse=_mean_or_none(held_err, ~held_mask),
            old_preference_output_mse=_finite(drift.square().mean()),
            old_preference_max_abs_shift=_finite(drift.abs().max()),
        ))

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
    loss = [float(v) for k, v in metrics.items()
            if k.startswith('Loss_Exp/') and k.endswith('/Exp000')]
    if len(loss) != 1 or abs(loss[0] - trace[-1]['heldout_mse']) > 1e-7 + 1e-6 * abs(loss[0]):
        raise RuntimeError('Native Avalanche heldout evaluation disagrees with direct MSE')
    if strategy.clock.train_iterations != updates or len(trace) != updates + 1:
        raise RuntimeError('Avalanche update count mismatch')
    return trace, {k: _finite(v) for k, v in metrics.items()}


def _plan_snapshot(agent, panel, *, outgoing=False, adam=False):
    chooser = deepcopy(agent)
    chooser.recycler.config = replace(
        chooser.recycler.config, decoupled=True, selection_policy='utility',
        refresh_operation='both', outgoing_maturity=outgoing,
        outgoing_fraction=GATE_FRACTIONS['outgoing_fraction'],
        adam_maturity=adam, adam_fraction=GATE_FRACTIONS['adam_fraction'],
    )
    with torch.no_grad():
        chooser.q(*[x[:32] for x in panel[:3]])
    return chooser.recycler.plan_step(chooser.q, chooser.q_optimizer)


def sample_full_layer_proposal(agent, layer):
    """Draw full-layer reset values once from the snapshot recycler RNG state."""
    generator = torch.Generator(device='cpu')
    generator.set_state(agent.recycler.generator.get_state().clone())
    incoming = agent.q.shared.layers[layer]
    bound = 1 / sqrt(incoming.in_features)
    weight = torch.empty(incoming.out_features, incoming.in_features,
                         device='cpu').uniform_(-bound, bound, generator=generator)
    bias = torch.empty(incoming.out_features, device='cpu').uniform_(-bound, bound,
                                                                     generator=generator)
    return weight, bias


def _indices_digest(values):
    return sha256(json.dumps([int(v) for v in values], separators=(',', ':')).encode()).hexdigest()


def _selection_record(plan, count, policy, indices):
    rule = 'stable_index_ascending' if policy == 'utility' else 'uniform_without_replacement_independent_rng'
    tie_count = None
    if policy == 'utility' and count > 0 and len(indices) > 0:
        scores = plan['candidate_scores']
        order = torch.argsort(scores, stable=True)
        boundary_score = scores[order[count - 1]].item()
        tie_count = int((scores == boundary_score).sum().item())
    return dict(selection_rule=rule, boundary_score_tie_count=tie_count)


@torch.no_grad()
def apply_operation(branch, layer, indices, operation, proposal):
    """Apply one declared operation to one layer only; target stays unchanged."""
    indices = torch.as_tensor(indices, dtype=torch.long, device='cpu')
    if operation == 'none' or len(indices) == 0:
        return
    incoming = branch.q.shared.layers[layer]
    if operation in ('both', 'parameters_only'):
        weight, bias = proposal
        incoming.weight[indices] = weight[indices].to(incoming.weight.device)
        incoming.bias[indices] = bias[indices].to(incoming.bias.device)
        for consumer in branch.q.consumers(layer):
            consumer.weight.index_fill_(1, indices.to(consumer.weight.device), 0)
    if operation in ('both', 'state_only'):
        _clear_moments(branch.q_optimizer, incoming.weight, indices, 0)
        _clear_moments(branch.q_optimizer, incoming.bias, indices, 0)
        for consumer in branch.q.consumers(layer):
            _clear_moments(branch.q_optimizer, consumer.weight, indices, 1)


def _selection_generator(seed, stage, layer):
    value = 870011 + int(seed) * 1000003 + int(stage) * 10007 + int(layer) * 101 + 5
    return value, torch.Generator(device='cpu').manual_seed(value)


def _evaluate_case(agent, branch, panel, row_info, definition, schedule, stage,
                   initial_policy, drift_panel, updates, identity, protocol_row):
    with torch.no_grad():
        original_prediction = agent.q(*panel[:3])
        prediction = branch.q(*panel[:3])
        immediate = (prediction - original_prediction).abs()
    event_mean, event_max = _finite(immediate.mean()), _finite(immediate.max())
    event_policy = evaluate_agent(branch, definition, schedule[:stage])
    with _diagnostic_rng(990031 + int(identity['seed']) * 100 + int(identity['stage']) * 10 + int(identity['layer'])):
        trace, metrics = fit_branch_detailed(branch, panel, row_info, updates, drift_panel)
    final_policy = evaluate_agent(branch, definition, schedule[:stage])
    with torch.no_grad():
        pre = dict(fit_update=-1,
                   train_mse=_finite(F.mse_loss(original_prediction[:256], panel[3][:256])),
                   heldout_mse=_finite(F.mse_loss(original_prediction[256:], panel[3][256:])),
                   train_terminal_mse=None, train_nonterminal_mse=None,
                   heldout_terminal_mse=None, heldout_nonterminal_mse=None,
                   train_observed_label_mse=None, train_completed_label_mse=None,
                   heldout_observed_label_mse=None, heldout_completed_label_mse=None,
                   old_preference_output_mse=0., old_preference_max_abs_shift=0.)
    rows = [{**identity, **pre}] + [{**identity, **row} for row in trace]
    policies = []
    for task in range(1, stage + 1):
        before = initial_policy[f'phase-{task}']['mean_regret']
        for step, evaluation in ((0, event_policy), (updates, final_policy)):
            after = evaluation[f'phase-{task}']['mean_regret']
            policies.append({**identity, 'task': task, 'fit_update': step,
                             'source_regret': before, 'regret': after,
                             'delta_regret': after - before})
    values = [row['heldout_mse'] for row in trace]
    auc = sum((a + b) / 2 for a, b in zip(values, values[1:])) / updates
    last = trace[-1]
    summary = {
        **identity,
        **protocol_row,
        'event_mean_abs_q_change': event_mean,
        'event_max_abs_q_change': event_max,
        'initial_heldout_mse': values[0],
        'final_heldout_mse': values[-1],
        'heldout_auc': auc,
        'old_output_mse_final': last['old_preference_output_mse'],
        'final_heldout_terminal_mse': last['heldout_terminal_mse'],
        'final_heldout_nonterminal_mse': last['heldout_nonterminal_mse'],
        'final_heldout_observed_label_mse': last['heldout_observed_label_mse'],
        'final_heldout_completed_label_mse': last['heldout_completed_label_mse'],
        'avalanche_heldout_mse': next(v for k, v in metrics.items() if k.startswith('Loss_Exp/')),
    }
    return summary, rows, policies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=100)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--stages', type=int, nargs='+', default=[4, 5])
    parser.add_argument('--layers', type=int, nargs='+', default=[0, 1, 2, 3])
    parser.add_argument('--phase', choices=('selection', 'operation', 'both'), default='both')
    args = parser.parse_args()
    if not 1 <= args.updates <= 100:
        raise ValueError('Bounded probe permits 1-100 updates')
    if any(s not in (1, 2, 3) for s in args.seeds) or any(s not in (4, 5) for s in args.stages) or any(l not in range(4) for l in args.layers):
        raise ValueError('Bounded protocol: seeds 1-3, stages 4-5, layers 0-3')
    if any(len(x) != len(set(x)) for x in (args.seeds, args.stages, args.layers)):
        raise ValueError('Duplicate cases are not independent repeats')
    phases = PHASES if args.phase == 'both' else (args.phase,)
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    source_paths = sorted(p for root in ('src', 'scripts', 'tests', 'configs')
                          for p in Path(root).rglob('*') if p.is_file() and p.suffix in ('.py', '.toml'))
    source_paths += [Path(p) for p in ('uv.lock', 'pyproject.toml', '.python-version',
                                       'docs/specs/020-cbp-decoupled-refresh.md')]
    sources = {str(p): sha256(p.read_bytes()).hexdigest() for p in source_paths}
    source_digest = sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    manifest = dict(status='running', purpose='SPEC020_decoupled_snapshot_diagnostics',
        argv=sys.argv, phases=list(phases), independent_training_seeds=args.seeds,
        stages=args.stages, layers=args.layers, updates_per_arm=args.updates,
        training_engine='avalanche.Naive',
        versions={p: version(p) for p in ('avalanche-lib', 'torch', 'numpy')},
        code={'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip())},
        environment_interactions=0, source_files=sources, source_sha256=source_digest,
        gate_fractions=GATE_FRACTIONS,
        numerical_policy={'dtype': 'float32', 'normalization_floor': 1e-12},
        initialization_policy='full_layer_proposals_from_snapshot_recycler_rng_index_order',
        selection_policy='per_arm_separate_rng_for_random; stable_index_tie_for_utility',
        random_seed_formula='870011 + seed*1000003 + stage*10007 + layer*101 + 5',
        event_index=0,
        shortfall_policy='planned_subtracted_from_budget_shortfall_discarded',
        target_policy='snapshot_target_unchanged_no_sync_in_local_probe',
        limitations=['single_event_per_layer_from_snapshot', 'no_unseen_reward_or_online_policy_learning',
                     'old_output_on_current_replay_not_old_state_coverage',
                     'three_training_seeds_exploratory'])
    mp = args.output / 'manifest.json'
    mp.write_text(json.dumps(manifest, indent=2, allow_nan=False))
    summaries, protocols, panel_rows = [], [], []
    try:
        for seed in args.seeds:
            for stage in args.stages:
                run = Path(f'runs/ftn7-wide-recycling-20261215-cbp-s{seed}')
                agent, checkpoint_hash, original_manifest = load_source(run, stage)
                panel, panel_meta, row_info = split_state_action_panel(
                    agent, 916003 + seed + stage * 100)
                definition, schedule, _ = prepare_environment(agent.config, FTN_DATA)
                initial_policy = evaluate_agent(agent, definition, schedule[:stage])
                drift_panel = old_preference_panel(agent, panel, stage)
                base_plans = _plan_snapshot(agent, panel)
                outgoing_plans = _plan_snapshot(agent, panel, outgoing=True)
                adam_plans = _plan_snapshot(agent, panel, adam=True)
                protocol = dict(seed=seed, stage=stage,
                    checkpoint=str(run / f'checkpoints/stage-{stage - 1:02d}.pt'),
                    checkpoint_sha256=checkpoint_hash, source_code=original_manifest['code'],
                    panel=panel_meta, old_preference_panel_sha256=tensor_hash(drift_panel),
                    phases={}, reference_policy=initial_policy,
                    row_info_breakdown={
                        'fit_terminal_rows': int(row_info['terminated'][:256].sum()),
                        'heldout_terminal_rows': int(row_info['terminated'][256:].sum()),
                    })
                panel_rows.append(dict(seed=seed, stage=stage,
                    panel_sha256=panel_meta['panel_sha256'],
                    fit_rows=panel_meta['fit_rows'], heldout_rows=panel_meta['heldout_rows'],
                    unique_state_actions_total=panel_meta['unique_state_actions_total'],
                    unique_state_actions_fit=panel_meta['unique_state_actions_fit'],
                    unique_state_actions_heldout=panel_meta['unique_state_actions_heldout'],
                    state_action_overlap=panel_meta['state_action_overlap'],
                    fit_terminal_rows=panel_meta['fit_terminal_rows'],
                    heldout_terminal_rows=panel_meta['heldout_terminal_rows'],
                    fit_observed_label_entries=panel_meta['fit_observed_label_entries'],
                    heldout_observed_label_entries=panel_meta['heldout_observed_label_entries']))
                for layer in args.layers:
                    proposal = sample_full_layer_proposal(agent, layer)
                    proposal_hash = sha256(proposal[0].numpy().tobytes() + proposal[1].numpy().tobytes()).hexdigest()
                    base = base_plans[layer]
                    outgoing = outgoing_plans[layer]
                    adam = adam_plans[layer]
                    if args.phase in ('selection', 'both'):
                        planned = base['planned_count']
                        common = min(planned, base['candidate_count'],
                                     outgoing['candidate_count'], adam['candidate_count'])
                        if common <= 0:
                            raise ValueError(f'No common executable selection for seed={seed} stage={stage} layer={layer}')
                        random_seed, random_generator = _selection_generator(seed, stage, layer)
                        arm_indices = {
                            'utility': select_from_plan(base, common, 'utility'),
                            'random_eligible': select_from_plan(base, common, 'random', random_generator),
                            'outgoing_gate_utility': select_from_plan(outgoing, common, 'utility'),
                            'adam_gate_utility': select_from_plan(adam, common, 'utility'),
                        }
                        arm_plans = {
                            'utility': base, 'random_eligible': base,
                            'outgoing_gate_utility': outgoing, 'adam_gate_utility': adam,
                        }
                        selection_protocol = dict(
                            event_index=0,
                            pool_count=base['pool_count'],
                            planned_count=planned, executed_count=common,
                            shortfall=planned - common,
                            common_executable_count=common,
                            abandoned_planned=planned - common,
                            budget_before=base['budget_before'],
                            budget_after=base['budget_after'],
                            candidate_counts={arm: arm_plans[arm]['candidate_count'] for arm in SELECTION_ARMS},
                            gate_excluded_counts={arm: arm_plans[arm]['gate_excluded_count'] for arm in SELECTION_ARMS},
                            candidate_indices={
                                'base': [int(i) for i in base['candidate_indices']],
                                'outgoing': [int(i) for i in outgoing['candidate_indices']],
                                'adam': [int(i) for i in adam['candidate_indices']],
                            },
                            candidate_indices_sha256={
                                name: _indices_digest(indices) for name, indices in (
                                    ('base', base['candidate_indices']),
                                    ('outgoing', outgoing['candidate_indices']),
                                    ('adam', adam['candidate_indices']))},
                            selections={}, proposal_sha256=proposal_hash,
                        )
                        protocol['phases'].setdefault('selection', {})[str(layer)] = selection_protocol
                    if args.phase in ('operation', 'both'):
                        planned = base['planned_count']
                        count = min(planned, base['candidate_count'])
                        if count <= 0:
                            raise ValueError(f'No executable operation selection for seed={seed} stage={stage} layer={layer}')
                        operation_indices = select_from_plan(base, count, 'utility')
                        operation_record = _selection_record(base, count, 'utility', operation_indices)
                        protocol['phases'].setdefault('operation', {})[str(layer)] = dict(
                            event_index=0,
                            pool_count=base['pool_count'],
                            planned_count=planned, executed_count=count,
                            shortfall=planned - count, candidate_count=base['candidate_count'],
                            gate_excluded_count=base['gate_excluded_count'],
                            budget_before=base['budget_before'],
                            budget_after=base['budget_after'],
                            selected_indices=[int(i) for i in operation_indices],
                            selected_sha256=_indices_digest(operation_indices),
                            proposal_sha256=proposal_hash, **operation_record)
                    for phase in phases:
                        arms = SELECTION_ARMS if phase == 'selection' else OPERATION_ARMS
                        curves_for_case, policies_for_case = [], []
                        if phase == 'selection':
                            reference_indices = [int(i) for i in arm_indices['utility']]
                        else:
                            reference_indices = [int(i) for i in operation_indices]
                        reference_set = set(reference_indices)
                        for arm in arms:
                            if phase == 'selection':
                                indices = arm_indices[arm]
                                plan = arm_plans[arm]
                                record = _selection_record(
                                    plan, selection_protocol['common_executable_count'],
                                    'random' if arm == 'random_eligible' else 'utility', indices)
                                protocol_row = dict(
                                    planned_count=selection_protocol['planned_count'],
                                    executed_count=len(indices),
                                    common_executable_count=selection_protocol['common_executable_count'],
                                    shortfall=selection_protocol['planned_count'] - len(indices),
                                    native_shortfall=plan['shortfall'],
                                    abandoned_planned=selection_protocol['abandoned_planned'],
                                    budget_before=plan['budget_before'],
                                    budget_after=plan['budget_after'],
                                    candidate_count=plan['candidate_count'],
                                    gate_excluded_count=plan['gate_excluded_count'],
                                    selected_count=len(indices),
                                    selection_rng_seed=(random_seed if arm == 'random_eligible' else None),
                                    proposal_sha256=proposal_hash,
                                    **record,
                                )
                                selection_protocol['selections'][arm] = {
                                    'indices': [int(i) for i in indices],
                                    'rng_seed': (random_seed if arm == 'random_eligible' else None),
                                    **record}
                                operation = 'both'
                            else:
                                indices = operation_indices
                                operation_spec = protocol['phases']['operation'][str(layer)]
                                protocol_row = dict(
                                    planned_count=operation_spec['planned_count'],
                                    executed_count=operation_spec['executed_count'],
                                    common_executable_count=operation_spec['executed_count'],
                                    shortfall=operation_spec['shortfall'],
                                    native_shortfall=0,
                                    abandoned_planned=0,
                                    budget_before=operation_spec['budget_before'],
                                    budget_after=operation_spec['budget_after'],
                                    candidate_count=operation_spec['candidate_count'],
                                    gate_excluded_count=operation_spec['gate_excluded_count'],
                                    selected_count=len(indices),
                                    selection_rng_seed=None,
                                    proposal_sha256=proposal_hash,
                                    selection_rule=operation_spec['selection_rule'],
                                    boundary_score_tie_count=operation_spec['boundary_score_tie_count'],
                                )
                                operation = arm
                            protocol_row['overlap_with_utility'] = sum(
                                int(i) in reference_set for i in indices)
                            identity = dict(phase=phase, seed=seed, stage=stage,
                                            layer=layer, arm=arm)
                            branch = deepcopy(agent)
                            apply_operation(branch, layer, indices, operation, proposal)
                            summary, rows, policies = _evaluate_case(
                                agent, branch, panel, row_info, definition, schedule,
                                stage, initial_policy, drift_panel, args.updates,
                                identity, protocol_row)
                            summaries.append(summary)
                            curves_for_case.extend(rows)
                            policies_for_case.extend(policies)
                        _write_csv(args.output / f'curves-{phase}-s{seed}-p{stage}-l{layer}.csv.gz',
                                   curves_for_case)
                        _write_csv(args.output / f'policy-{phase}-s{seed}-p{stage}-l{layer}.csv',
                                   policies_for_case)
                    print(f'Completed seed={seed} stage={stage} layer={layer}', flush=True)
                protocols.append(protocol)
        _write_csv(args.output / 'summary.csv', summaries)
        _write_csv(args.output / 'panel-audit.csv', panel_rows)
        (args.output / 'protocol.json').write_text(json.dumps(protocols, indent=2, allow_nan=False))
        if manifest['source_files'] != {p: sha256(Path(p).read_bytes()).hexdigest() for p in sources}:
            raise RuntimeError('Source changed while the bounded probe was running')
        manifest['status'] = 'completed'
        manifest['artifacts'] = {p.name: sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(args.output.iterdir())
                                 if p.is_file() and p.name != 'manifest.json'}
    except BaseException as exc:
        manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        mp.write_text(json.dumps(manifest, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
