import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from cmorl.hopper_policy import PreferenceActor
from scripts import probe_hopper_925k as probe


class DirectionTests(unittest.TestCase):
    def setUp(self):
        self.actors = {k: PreferenceActor(hidden_dim=8, layers=2) for k in probe.FILES}
        self.base = self.actors[925000]
        self.origin = {k: v.clone() for k, v in probe.parameters(self.base).items()}
        self.late = probe.diff(self.actors[1000000], self.origin)

    def test_zero_and_layer_isolation(self):
        self.assertEqual(probe.norm(probe.diff(probe.perturb(self.base, self.late, 0), self.origin)), 0)
        for _, group, _, actor, _ in probe.candidates(self.actors):
            if group in probe.LAYERS:
                for n, change in probe.diff(actor, self.origin).items():
                    self.assertEqual(bool(change.any()), n.startswith(probe.LAYERS[group]))
            self.assertTrue(torch.equal(actor.action_high, self.base.action_high))
        self.assertEqual(probe.norm(probe.diff(self.base, self.origin)), 0)

    def test_paired_norms_random_tensor_matching_and_budget(self):
        variants = list(probe.candidates(self.actors))
        self.assertEqual(len({v[0] for v in variants}), 35)
        changes = {(g, a): probe.diff(actor, self.origin) for _, g, a, actor, step in variants if not step}
        for (g, a), delta in changes.items():
            for n, d in delta.items():
                torch.testing.assert_close(d, -changes[g, -a][n], atol=1e-7, rtol=1e-5)
                if g.startswith('random'):
                    self.assertAlmostEqual(float(d.norm()), abs(a) * float(self.late[n].norm()), places=6)
            if g not in probe.LAYERS:
                self.assertAlmostEqual(probe.norm(delta), abs(a) * probe.norm(self.late), places=6)
        with self.assertRaisesRegex(ValueError, 'unnormalizable'):
            probe.match({'w': torch.zeros(2)}, 1.)


class PanelTests(unittest.TestCase):
    def test_endpoint_comparison_and_tolerance(self):
        row = dict(candidate='ref', task='B', reset_seed=10000, length=500, healthy_full=True,
                   termination_cause='time_limit', base_success=True, distance_m=8.,
                   weighted_return=420., mean_abs_speed_error_mps=.2)
        ref = {k: str(v) for k, v in row.items()}
        self.assertEqual(probe.check_episode(row, ref), 0.)
        probe.check_episode(row, dict(ref, weighted_return='420.0000009'))
        for k, v in [('length', 499), ('base_success', False), ('termination_cause', 'angle'),
                     ('weighted_return', 420.000002), ('distance_m', float('nan'))]:
            with self.assertRaises(ValueError):
                probe.check_episode(row, {**ref, k: v})

    def test_thresholds_and_early_termination(self):
        self.assertTrue(probe.score(True, .3, 7.5, 10.))
        self.assertFalse(probe.score(False, .01, 8., 10.))
        self.assertFalse(probe.score(True, .30001, 8., 10.))
        self.assertFalse(probe.score(True, .3, 3.74, 5.))
        self.assertTrue(probe.gates([26]*3, .5, -.1))
        self.assertFalse(probe.gates([26, 25, 32], .5, -.1))
        self.assertFalse(probe.gates([32]*3, .499, -.1))
        self.assertFalse(probe.gates([32]*3, .5, -.099))

    def test_phase_boundaries_missing_and_truncated_windows(self):
        phase = probe.phases(np.array([False, True, True, False, True]))
        self.assertEqual(phase.tolist(), [0, 1, 2, 0, 1])
        ref = {'obs': np.zeros((5, 11)), 'phase': phase}
        d = probe.paired_posture(ref, {'obs': np.ones((2, 11))})
        self.assertEqual(d['angle_rms_+0'], 1.)
        self.assertIsNone(d['angle_rms_+5'])
        self.assertIsNone(probe.drift_metrics(np.empty((0, 3)))['p95'])
        self.assertEqual(probe.drift_metrics(np.zeros((2, 3)))['rms'], 0.)

    def test_fixed_inputs_use_full_range_and_distinct_phases(self):
        actor = PreferenceActor(hidden_dim=8, layers=2)
        reference = dict(obs=np.zeros((3, 11), dtype=np.float32),
                         preference=np.zeros((3, 5), dtype=np.float32),
                         task=np.array(['A'] * 3), reset_seed=np.array([10000] * 3),
                         phase=np.arange(3))
        with torch.no_grad():
            actions = actor(torch.as_tensor(reference['obs']),
                            torch.as_tensor(reference['preference'])).numpy().astype(float)
            actions[1] -= [1., 1., 2.]
            rows = [dict(task='A', reset_seed=10000)]
            values = probe.drift('test', actor, reference, actions, rows)
        lookup = {(r['task'], r['phase']): r for r in values}
        self.assertEqual(lookup['A', 'air']['maximum'], 0.)
        self.assertEqual(lookup['A', 'touch']['rms'], .25)
        self.assertEqual(lookup['A', 'all']['p95'], .25)
        self.assertAlmostEqual(rows[0]['fixed_action_rms'], .25 / 3**.5)
        self.assertIsNone(lookup['B', 'all']['rms'])

    def test_pair_by_seed_and_ignore_missing_angles(self):
        from scripts.plot_hopper_925k import paired, OFFSETS
        blank = {f'angle_rms_{dt:+d}': '' for dt in OFFSETS}
        yes = dict(blank, base_success='True')
        no = dict(blank, base_success='False')
        ref = {1: yes, 2: no, 3: yes, 4: no}
        stats = paired(ref, {4: yes, 3: no, 2: no, 1: {**yes, 'angle_rms_+5': '0.2'}})
        for key in ('retained', 'lost', 'gained', 'failed_both'):
            self.assertEqual(stats[key], 1)
        self.assertEqual(stats['angle_rms_+5_n'], 1)
        self.assertEqual(stats['angle_rms_+5'], .2)
        self.assertIsNone(stats['angle_rms_+100'])
        with self.assertRaisesRegex(ValueError, 'unpaired'):
            paired(ref, {1: yes})

    def test_reject_wrong_hash_existing_directory_and_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'fake.pt'
            p.write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                probe.verify(p, '0' * 64)
            with self.assertRaises(ValueError):
                probe.check_output(Path(tmp) / 'new')
            from unittest.mock import patch
            with patch.object(probe, 'RUNS', Path(tmp)), self.assertRaises(FileExistsError):
                probe.check_output(p)
