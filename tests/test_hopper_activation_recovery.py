import unittest

from statistics import mean

import numpy as np
import torch

from cmorl.hopper_activation_map import (
    BUDGET, build_combos, check_budget, decode, gate_a, gate_c, layers,
    make_groups, masked_action, masked_raw, matched_alpha, precompute,
    random_permutations, rank_units, reference_gates, replaced_action,
    replaced_raw, unit_selection_scores,
)
from cmorl.hopper_policy import PreferenceActor
from scripts import probe_hopper_activation_recovery as recovery


class FakeData:
    def __init__(self):
        self.qpos = np.zeros(6, dtype=np.float64)
        self.qvel = np.zeros(6, dtype=np.float64)


class FakeEnv:
    max_episode_steps = 5
    dt = .01

    def __init__(self):
        self.data = FakeData()
        self.steps = 0

    def reset(self, seed):
        self.data = FakeData()
        self.steps = 0
        return np.zeros(11, dtype=np.float32)

    def step(self, action):
        self.steps += 1
        self.data.qpos[0] += .01
        rewards = np.zeros(5, dtype=np.float32)
        rewards[:4] = 1.
        return (np.zeros(11, dtype=np.float32), rewards, False,
                self.steps >= self.max_episode_steps,
                dict(speed=1., height=1., action_sq=float(np.square(action).sum())))


class InterventionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.actor = PreferenceActor(hidden_dim=8, layers=2).eval()
        self.obs = torch.randn(9, 11)
        self.base = torch.rand(9, 5)
        self.other = torch.rand(9, 5)
        self.widths = self.actor.action_high - self.actor.action_low

    def test_full_replacement_equals_direct_action(self):
        with torch.no_grad():
            base = self.actor(self.obs, self.base)
            other = self.actor(self.obs, self.other)
            for layer in ('hidden1', 'hidden2'):
                torch.testing.assert_close(
                    replaced_action(self.actor, self.obs, self.base, self.base, layer),
                    base, atol=1e-6, rtol=0)
                torch.testing.assert_close(
                    replaced_action(self.actor, self.obs, self.base, self.other, layer),
                    other, atol=1e-6, rtol=0)
            units = [1, 3, 6]
            h1b, h2b, _ = layers(self.actor, self.obs, self.base)
            h1o, h2o, _ = layers(self.actor, self.obs, self.other)
            h1 = h1b.clone()
            h1[:, units] = h1o[:, units]
            raw1 = self.actor.net[4](torch.relu(self.actor.net[2](h1)))
            h2 = h2b.clone()
            h2[:, units] = h2o[:, units]
            raw2 = self.actor.net[4](h2)
            torch.testing.assert_close(
                replaced_action(self.actor, self.obs, self.base, self.other, 'hidden1', units),
                decode(self.actor, raw1), atol=1e-6, rtol=0)
            torch.testing.assert_close(
                replaced_action(self.actor, self.obs, self.base, self.other, 'hidden2', units),
                decode(self.actor, raw2), atol=1e-6, rtol=0)

    def test_masking_matches_explicit_zero_unit_and_contribution_identity(self):
        with torch.no_grad():
            pre = precompute(self.actor, self.obs, self.base)
            for layer in ('hidden1', 'hidden2'):
                for unit in (0, 4, 7):
                    h1, h2, raw = layers(self.actor, self.obs, self.base)
                    if layer == 'hidden1':
                        h1[:, unit] = 0.
                        expected = self.actor.net[4](torch.relu(self.actor.net[2](h1)))
                    else:
                        h2_full = h2
                        h2 = h2.clone()
                        h2[:, unit] = 0.
                        expected = self.actor.net[4](h2)
                    got = masked_raw(self.actor, pre, layer, unit)
                    torch.testing.assert_close(got, expected, atol=1e-6, rtol=0)
                    torch.testing.assert_close(
                        masked_action(self.actor, pre, layer, unit),
                        decode(self.actor, expected), atol=1e-6, rtol=0)
                    normalized = .5 * (torch.tanh(raw) - torch.tanh(got))
                    expected_norm = (decode(self.actor, raw) - decode(self.actor, expected)) / self.widths
                    torch.testing.assert_close(normalized, expected_norm, atol=1e-6, rtol=0)
                    if layer == 'hidden2':
                        signed = h2_full[:, unit:unit + 1] * self.actor.net[4].weight[:, unit].unsqueeze(0)
                        torch.testing.assert_close(raw - got, signed, atol=1e-5, rtol=0)

    def test_unit_replacement_matches_explicit_slice(self):
        with torch.no_grad():
            base = precompute(self.actor, self.obs, self.base)
            other = precompute(self.actor, self.obs, self.other)
            for layer in ('hidden1', 'hidden2'):
                for unit in (0, 3, 7):
                    fast = replaced_raw(self.actor, base, other, layer, unit)
                    explicit = replaced_action(self.actor, self.obs, self.base, self.other,
                                               layer, [unit])
                    torch.testing.assert_close(decode(self.actor, fast), explicit, atol=1e-6, rtol=0)

    def test_selection_scores_match_explicit_episode_means(self):
        with torch.no_grad():
            groups = np.array([0, 0, 1, 1, 1, 2, 2, 2, 2])
            got = unit_selection_scores(self.actor, self.obs, self.base, self.other,
                                        'hidden2', groups, 3)
            h1b, h2b, rawb = layers(self.actor, self.obs, self.base)
            h1o, h2o, rawo = layers(self.actor, self.obs, self.other)
            a_base, a_other = decode(self.actor, rawb), decode(self.actor, rawo)
            d = (a_other - a_base) / self.widths
            expected = []
            for unit in range(8):
                h2 = h2b.clone()
                h2[:, unit] = h2o[:, unit]
                a_unit = decode(self.actor, self.actor.net[4](h2))
                dot = ((a_unit - a_base) / self.widths * d).sum(dim=1)
                expected.append(torch.stack([dot[groups == g].mean() for g in range(3)]).mean())
            torch.testing.assert_close(got, torch.stack(expected).double(), atol=1e-6, rtol=0)


class SelectionTests(unittest.TestCase):
    def test_rank_ties_and_permutation_groups(self):
        self.assertEqual(rank_units([.1, .5, .5, -.2]), (1, 2, 0, 3))
        perms = random_permutations(width=64)
        self.assertEqual(set(perms), {'hidden1', 'hidden2'})
        for layer in perms:
            self.assertEqual(list(perms[layer]), [11, 22, 33])
            for values in perms[layer].values():
                self.assertEqual(sorted(values), list(range(64)))
            self.assertEqual(perms[layer][11], random_permutations(width=64)[layer][11])
        rankings = {layer: tuple(range(63, -1, -1)) for layer in ('hidden1', 'hidden2')}
        groups = make_groups(rankings, perms, sizes=(8, 32, 64))
        self.assertEqual(groups['hidden1'][('selected', 8)], tuple(range(63, 55, -1)))
        self.assertEqual(groups['hidden1'][('selected', 32)], tuple(range(63, 31, -1)))
        for layer in groups:
            for key, values in groups[layer].items():
                self.assertEqual(len(values), key[1])
                self.assertEqual(len(set(values)), key[1])
            first = groups[layer][('random_11', 8)]
            second = groups[layer][('random_11', 32)]
            self.assertEqual(second[:8], first)

    def test_matched_alpha_and_gates(self):
        self.assertAlmostEqual(matched_alpha(.2, .5), .4)
        self.assertEqual(matched_alpha(.6, .5), None)
        self.assertEqual(matched_alpha(0., 0.), None)
        self.assertEqual(matched_alpha(float('nan'), .5), None)
        self.assertTrue(gate_a(26) and not gate_a(25))
        self.assertTrue(gate_c(26, -.10) and not gate_c(26, -.099))
        self.assertTrue(gate_c(32, -.2))
        gates = reference_gates(32, 0, 32, -.3, -.12)
        self.assertTrue(gates['references_ok'])
        self.assertFalse(reference_gates(32, 32, 32, -.12, -.12)['references_ok'])
        self.assertFalse(reference_gates(32, 0, 32, -.12, -.05)['references_ok'])
        self.assertFalse(reference_gates(25, 0, 32, -.12, -.12)['references_ok'])

    def test_combos_count_kinds_and_budget(self):
        perms = random_permutations()
        rankings = {layer: tuple(range(256)) for layer in ('hidden1', 'hidden2')}
        groups = make_groups(rankings, perms)
        combos = build_combos(groups, {'forward': .25, 'reverse': .5})
        self.assertEqual(len(combos), 59)
        kinds = {}
        for combo in combos:
            kinds[combo['kind']] = kinds.get(combo['kind'], 0) + 1
        self.assertEqual(kinds, {'reference': 3, 'whole_layer': 4, 'self_replace': 2,
                                 'group': 48, 'equal_action': 2})
        self.assertEqual(len({c['combo_id'] for c in combos}), 59)
        main = [c for c in combos if c['kind'] == 'group' and c['layer'] == 'hidden2'
                and c['size'] == 32 and c['group'] == 'selected']
        self.assertEqual(len(main), 2)
        self.assertEqual([c['direction'] for c in main], ['forward', 'reverse'])
        self.assertEqual(len(build_combos(groups, {'forward': .25, 'reverse': None})), 58)
        check_budget(combos, 59 * 32, 59 * 32 * 500)
        with self.assertRaises(ValueError):
            check_budget(combos, BUDGET['episodes'] + 1, 0)
        with self.assertRaises(ValueError):
            check_budget(combos, 0, BUDGET['control_steps'] + 1)


class RecoveryBookkeepingTests(unittest.TestCase):
    def test_reference_and_replacement_episode_rows(self):
        torch.manual_seed(3)
        actor = PreferenceActor(hidden_dim=8, layers=2).eval()
        env = FakeEnv()
        reference = dict(combo_id='ref_C', kind='reference', scoring='C', layer='',
                         direction='none', group='', size='', base_input='C',
                         other_input='', input='C')
        row = recovery.evaluate_episode(env, actor, reference, 33000)
        self.assertEqual(row['length'], 5)
        self.assertTrue(row['healthy_full'])
        self.assertEqual(row['termination_cause'], 'time_limit')
        self.assertAlmostEqual(row['action_change_rms'], 0.)
        self.assertAlmostEqual(row['C_base_success'], True)
        group = dict(combo_id='g', kind='group', scoring='C', layer='hidden2',
                     direction='forward', group='selected', size=2, base_input='C',
                     other_input='R', units=[0, 1])
        second = recovery.evaluate_episode(env, actor, group, 33000)
        self.assertGreaterEqual(second['action_change_rms'], 0.)
        self.assertEqual(second['reset_seed'], 33000)
        self.assertEqual(second['failure_step'], '')
        self.assertIn('rescued_vs_C', recovery.add_pairing(
            dict(second), {33000: row}, {33000: row}))
        self.assertEqual(recovery.consistency_check('same', [row], [dict(row)])['passed'], True)
        changed = dict(row, length=4, termination_cause='angle')
        check = recovery.consistency_check('different', [row], [changed])
        self.assertFalse(check['passed'])
        self.assertEqual(check['length_mismatches'], 1)
        self.assertEqual(check['cause_mismatches'], 1)

    def test_summary_gate_and_pairing(self):
        def episode(seed, success, height, cause='time_limit', terminated=False):
            return dict(combo_id='x', kind='reference', scoring='C', layer='', direction='none',
                        group='', size='', base_input='C', other_input='', reset_seed=seed,
                        length=500 if success else 100, healthy_full=success, terminated=terminated,
                        truncated=not terminated, termination_cause=cause,
                        failure_step=100 if terminated else '', distance_m=4. if success else 1.,
                        mean_speed_mps=1., mean_abs_speed_error_mps_C=.2 if success else .5,
                        C_base_success=success, A_base_success=success,
                        weighted_return_C=400. if success else 100., weighted_return_A=380.,
                        mean_torso_height_m=height, min_torso_height_m=height,
                        max_abs_joint_angle_rad=.2, effort_sum=50.,
                        effort_per_step=.1, cost_per_forward_metre=12.5, action_change_rms=0.)
        direct_a = {seed: episode(seed, True, 1.1) for seed in (0, 1)}
        direct_c = {seed: episode(seed, False, 1.0, 'angle', True) for seed in (0, 1)}
        direct_r = {seed: episode(seed, True, .95) for seed in (0, 1)}
        rows = [episode(0, True, .95), episode(1, False, .98, 'angle', True)]
        for row in rows:
            recovery.add_pairing(row, direct_c, direct_r)
        combo = dict(combo_id='x', kind='group', scoring='C', layer='hidden2',
                     direction='forward', group='selected', size=32, base_input='C',
                     other_input='R', reference_input='C')
        summary = recovery.summarize(combo, rows, list(direct_a.values()), direct_c, direct_r)
        self.assertEqual(summary['C_successes'], 1)
        self.assertEqual(summary['rescued_vs_C'], 1)
        self.assertEqual(summary['lost_vs_C'], 0)
        self.assertEqual(summary['gained_vs_R'], 0)
        self.assertEqual(summary['lost_vs_R'], 1)
        self.assertAlmostEqual(summary['height_gap_vs_A'], mean([.95, .98]) - 1.1)
        self.assertFalse(summary['C_gate_pass'])
        self.assertEqual(summary['angle_terminations'], 1)
        self.assertEqual(summary['failure_step_mean'], 100)


if __name__ == '__main__':
    unittest.main()
