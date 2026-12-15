import unittest

import torch

from cmorl.adam_controls import intervention
from cmorl.avalanche_diagnostics import _dataset, _diagnostic_rng, _digest, _fit_branch, _fitting_panel, _FittingQ
from scripts.probe_ftn_norm import ATOL, RTOL, MatchLayerNorm, norm, shared_groups
from test_avalanche_diagnostics import DiagnosticAssertions, snapshot
from test_ftn_wide import standard_agent


class SplitSummary(unittest.TestCase):
    def test_prefix_uses_full_area_and_counts_boundary_once(self):
        from scripts.analyze_ftn_norm import cumulative_gain
        self.assertEqual(cumulative_gain([2,2,2], [2,3,0]), [0.,-12.5,0.])
        self.assertEqual(cumulative_gain([2,2,2], [2,1,0]), [0.,12.5,50.])
        with self.assertRaises(ValueError):
            cumulative_gain([1,2], [1])

    def test_gain_is_ratio_of_means_and_uses_all_seeds(self):
        from scripts.analyze_ftn_norm import split_summary
        pairs = [dict(stage=stage, seed=seed, native=seed, joint=seed, split=1,
                      delta_average=1-seed, delta_area_0_100=0, delta_late=0, delta_final=0)
                 for stage in (1,5) for seed in (1,2,3) for _ in range(6)]
        rows = split_summary(pairs)
        self.assertEqual([v['split_gain_pct'] for v in rows if v['seed']=='all'], [50.,50.])
        with self.assertRaises(ValueError):
            split_summary(pairs[:-1])

    def test_second_step_compares_the_same_proposal_before_scaling(self):
        from scripts.analyze_ftn_norm import second_step_allocation
        grouped = {}
        for perm in (1, 2):
            for branch, group, n, p in [(f'matched_{perm}', 'layer', 5, 10),
                                        (f'split_{perm}', 'layer.weight', 3, 8),
                                        (f'split_{perm}', 'layer.bias', 4, 6)]:
                grouped[5, 41, branch, group] = [None, dict(native_l2=n, proposed_l2=p,
                                                           scale=n/p, actual_l2=n)]
        result = second_step_allocation(grouped, 1, ['layer'], [(5, 41)])
        self.assertEqual(result[0]['joint_bias_before_rounding'], 3)
        self.assertEqual(result[0]['split_bias'], 4)
        grouped[5, 41, 'split_2', 'layer.weight'][1]['proposed_l2'] = 7
        with self.assertRaisesRegex(ValueError, 'Different second-step'):
            second_step_allocation(grouped, 1, ['layer'], [(5, 41)])

    def test_pairing_is_independent_of_input_order_and_keeps_delta_sign(self):
        from scripts.analyze_ftn_norm import split_comparisons
        rows = [dict(seed=1, stage=5, teacher=t, branch=b, average=t+v, area_0_100=v/2, late=v, final=v)
                for t in (7, 3) for b, v in [('matched_2', 8), ('split_1', 3), ('v_step', 9),
                                             ('matched_1', 2), ('split_2', 4)]]
        pairs = split_comparisons(rows)
        self.assertEqual([(r['teacher'], r['permutation'], r['delta_average']) for r in pairs],
                         [(3, 1, 1), (3, 2, -4), (7, 1, 1), (7, 2, -4)])
        self.assertEqual(pairs[1]['delta_area_0_100'], -2)
        with self.assertRaises(ValueError):
            split_comparisons([*rows, rows[0]])


class NormControls(DiagnosticAssertions):
    def test_split_groups_separate_biases_without_splitting_gru_paths(self):
        q = standard_agent(2).q
        groups = shared_groups(q, split_bias=True)
        self.assertEqual(len(groups), 10)
        for kind in ('weight', 'bias'):
            self.assertEqual([id(p) for p in groups['preference_encoder.' + kind]],
                             [id(getattr(q.preference_encoder, f'{kind}_{path}_l0')) for path in ('ih', 'hh')])
            for i, layer in enumerate(q.shared.layers):
                self.assertEqual([id(p) for p in groups[f'shared.layers.{i}.{kind}']],
                                 [id(getattr(layer, kind))])

    def test_split_realized_steps_match_independent_weight_and_bias_targets(self):
        agent = standard_agent(3)
        q, opt = intervention(agent, agent, 'shuffle_2')
        ref, ref_opt = intervention(agent, agent, 'v_step')
        joint, joint_opt = intervention(agent, agent, 'shuffle_2')
        match = MatchLayerNorm(q, opt, *intervention(agent, agent, 'v_step'), split_bias=True)
        MatchLayerNorm(joint, joint_opt, *intervention(agent, agent, 'v_step'))
        x, y, _ = _fitting_panel(41, 16, 2, torch.float32)
        for _ in range(2):
            before = {k:p.detach().clone() for k,p in q.named_parameters()}
            for model, optimizer in ((q, opt), (ref, ref_opt), (joint, joint_opt)):
                optimizer.zero_grad(set_to_none=True)
                torch.nn.MSELoss()(_FittingQ(model)(x), y).backward()
                optimizer.step()
            self.assertEqual(_digest(q.heads.state_dict()), _digest(joint.heads.state_dict()))
            for layer in ['preference_encoder', *(f'shared.layers.{i}' for i in range(4))]:
                for kind in ('weight', 'bias'):
                    def displacement(model):
                        return norm([p.detach() - before[k] for k,p in model.named_parameters()
                                     if k.startswith(f'{layer}.{kind}')])
                    target = displacement(ref)
                    self.assertAlmostEqual(displacement(q), target, delta=ATOL + RTOL * target)
        self.assertEqual(len(match.rows), 20)
        self.assertNotEqual(_digest(q.state_dict()), _digest(joint.state_dict()))
        self.assertEqual(_digest(opt.state_dict()), _digest(joint_opt.state_dict()))

    def test_native_identity_through_real_avalanche_and_source_isolation(self):
        from avalanche.benchmarks.scenarios.dataset_scenario import benchmark_from_datasets
        agent = standard_agent(3)
        x, y, _ = _fitting_panel(41, 16, 2, torch.float32)
        before = snapshot(agent)
        q, opt = intervention(agent, agent, 'v_step')
        native_q, native_opt = intervention(agent, agent, 'v_step')
        match = MatchLayerNorm(q, opt, native_q, native_opt)
        with _diagnostic_rng(41):
            data = _dataset(x, y)
            benchmark = benchmark_from_datasets(train=[data], test=[data])
            matched = _fit_branch(q, opt, benchmark, x, y, 5)
            control_q, control_opt = intervention(agent, agent, 'v_step')
            control = _fit_branch(control_q, control_opt, benchmark, x, y, 5)
        self.assertEqual(matched, control)
        self.assertEqual(_digest(opt.state_dict()), _digest(control_opt.state_dict()))
        self.assertEqual(match.updates, 5)
        self.assertEqual(len(match.rows), 25)
        self.assertTrue(all(r['scale'] == 1 for r in match.rows))
        self.assertNestedEqual(before, snapshot(agent))

    def test_realized_norms_and_heads_with_equal_first_nonzero_gradient(self):
        agent = standard_agent(3)
        x, y, _ = _fitting_panel(41, 16, 2, torch.float32)
        q, opt = intervention(agent, agent, 'shuffle_1')
        native_q, native_opt = intervention(agent, agent, 'v_step')
        raw_q, raw_opt = intervention(agent, agent, 'shuffle_1')
        match = MatchLayerNorm(q, opt, native_q, native_opt)
        criterion = torch.nn.MSELoss()
        for update in range(2):
            for model, optimizer in ((q, opt), (raw_q, raw_opt)):
                optimizer.zero_grad(set_to_none=True)
                criterion(_FittingQ(model)(x), y).backward()
            self.assertEqual(_digest((q.state_dict(), [p.grad for p in q.parameters()])),
                             _digest((raw_q.state_dict(), [p.grad for p in raw_q.parameters()])))
            opt.step()
            raw_opt.step()
            self.assertEqual(_digest(q.heads.state_dict()), _digest(raw_q.heads.state_dict()))
            for r in match.rows[update * 5:]:
                self.assertLessEqual(r['absolute_error'], ATOL + RTOL * r['native_l2'])
                if update == 0:
                    self.assertEqual(r['actual_l2'], 0)
        self.assertTrue(any(abs(r['scale'] - 1) > .01 for r in match.rows[5:]))
        self.assertTrue(any(r['proposal_cosine'] < .999 for r in match.rows[5:] if r['proposal_cosine'] is not None))
        # Follow the candidate's NEW gradients after trajectories diverge.
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            criterion(_FittingQ(q)(x), y).backward()
            opt.step()
        self.assertEqual(match.updates, 5)
        self.assertEqual({r['group'] for r in match.rows}, set(shared_groups(q)))

    def test_shadow_moments_follow_candidate_gradients_after_divergence(self):
        agent = standard_agent(3)
        x, y, _ = _fitting_panel(41, 16, 2, torch.float32)
        q, opt = intervention(agent, agent, 'shuffle_1')
        native_q, native_opt = intervention(agent, agent, 'v_step')
        shadow = dict(native_q.named_parameters())
        match = MatchLayerNorm(q, opt, native_q, native_opt)
        betas = {id(p): group['betas'] for group in native_opt.param_groups for p in group['params']}
        diverged = False
        for _ in range(6):
            opt.zero_grad(set_to_none=True)
            torch.nn.MSELoss()(_FittingQ(q)(x), y).backward()
            expected = {}
            for name, p in q.named_parameters():
                state = native_opt.state.get(shadow[name], {})
                beta1, beta2 = betas[id(shadow[name])]
                m = state.get('exp_avg', torch.zeros_like(p))
                v = state.get('exp_avg_sq', torch.zeros_like(p))
                expected[name] = (beta1 * m + (1-beta1) * p.grad,
                                  beta2 * v + (1-beta2) * p.grad.square(),
                                  int(state.get('step', 0)) + 1)
            opt.step()
            for name, (m, v, step) in expected.items():
                state = native_opt.state[shadow[name]]
                torch.testing.assert_close(state['exp_avg'], m, rtol=1e-5, atol=1e-12)
                torch.testing.assert_close(state['exp_avg_sq'], v, rtol=1e-5, atol=1e-12)
                self.assertEqual(int(state['step']), step)
            diverged |= _digest(q.state_dict()) != _digest(native_q.state_dict())
        self.assertTrue(diverged)
        self.assertEqual(match.updates, 6)

    def test_zero_target_restores_backbone_without_changing_head_step(self):
        agent = standard_agent(3)
        q, opt = intervention(agent, agent, 'shuffle_1')
        native_q, native_opt = intervention(agent, agent, 'v_step')
        for group in native_opt.param_groups:
            group['lr'] = 0.
        before = {name: p.detach().clone() for name, p in q.named_parameters()}
        match = MatchLayerNorm(q, opt, native_q, native_opt)
        sum(p.square().sum() + p.sum() for p in q.parameters()).backward()
        opt.step()
        for name, p in q.named_parameters():
            if not name.startswith('heads.'):
                self.assertTrue(torch.equal(before[name], p))
        self.assertTrue(any(r['proposed_l2'] > 0 for r in match.rows))
        self.assertTrue(all(r['native_l2'] == r['actual_l2'] == 0 for r in match.rows))
        self.assertGreater(norm([p for p in q.heads.parameters()]), 0)

    def test_nonzero_reference_rejects_zero_proposal(self):
        agent = standard_agent(3)
        q, opt = intervention(agent, agent, 'shuffle_1')
        native_q, native_opt = intervention(agent, agent, 'v_step')
        for group in opt.param_groups:
            group['lr'] = 0.
        MatchLayerNorm(q, opt, native_q, native_opt)
        sum(p.square().sum() + p.sum() for p in q.parameters()).backward()
        with self.assertRaisesRegex(RuntimeError, 'zero proposal'):
            opt.step()

    def test_closures_and_shared_parameters_are_rejected(self):
        agent = standard_agent(3)
        q, opt = intervention(agent, agent, 'v_step')
        with self.assertRaisesRegex(ValueError, 'isolated'):
            MatchLayerNorm(q, opt, q, opt)
        native_q, native_opt = intervention(agent, agent, 'v_step')
        MatchLayerNorm(q, opt, native_q, native_opt)
        with self.assertRaisesRegex(ValueError, 'externally computed'):
            opt.step(lambda: None)


if __name__ == '__main__':
    unittest.main()
