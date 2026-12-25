"""Protocol checks for the read-only Hopper diagnostics."""
import unittest

import numpy as np
import torch

from cmorl.hopper_trainer import HopperTrainer, HopperTrainerConfig
from cmorl.mo_hopper import preference_vector
from scripts.check_hopper_reuse import area, select
from scripts.rank_hopper_actions import compare, rank_summary, rollout, run_group


class RankingTests(unittest.TestCase):
    def test_ties_and_timeouts(self):
        a = dict(candidate='a', state_hash='x', realized_w=2., q1_w=1., q2_w=1., truncated=False)
        b = dict(a, candidate='b', realized_w=1., q1_w=2., q2_w=1.0000001, truncated=True)
        row = compare(a, b)
        self.assertEqual(row['horizon'], 'timeout')
        self.assertEqual(row['q1_correct'], 0)
        self.assertIsNone(row['q2_correct'])
        self.assertIsNone(rank_summary([row], 'q1', 'terminal')['agreement'])
        with self.assertRaises(ValueError):
            compare(a, dict(b, state_hash='y'))

    def test_equal_weight_per_initial_state(self):
        rows = [dict(horizon='terminal', reset_seed=s, q1_correct=c)
                for s, c in [(1, 1), (1, 1), (2, 0), (2, None), (3, None)]]
        result = rank_summary(rows, 'q1', 'terminal')
        self.assertEqual((result['agreement'], result['seeds'], result['ties']), (.5, 2, 2))

    def test_selection_uses_only_calibration_and_requested_objectives(self):
        rows = [dict(reset_seed=s, policy=p, low=low, energy=e, forward=-100*low)
                for s, p, low, e in [(9300, 'a', 4, 2), (9300, 'b', 1, 3),
                                      (9308, 'b', 100, 100)]]
        self.assertEqual(select(rows, 'energy_low'), 'a')
        self.assertEqual(select(rows, 'forward_energy'), 'b')

    def test_time_weighting(self):
        self.assertAlmostEqual(area([(0, 1), (1, 1), (10, 0)]), .55)
        with self.assertRaises(ValueError):
            area([(0, 1), (0, 3)])

    def test_one_step_equals_prefix_and_full_policy_is_rescored(self):
        trainer = HopperTrainer(HopperTrainerConfig(hidden_dim=16, replay_capacity=512))
        w, z = preference_vector((3, 4)), preference_vector((0, 3))
        state = {k: v.clone() for k, v in trainer.actor.state_dict().items()}
        a, p, policies, local = run_group(trainer, 'test', 'energy_low', [9200])
        self.assertEqual((len(a), len(p), len(policies), len(local)), (3, 3, 5, 1))
        first = rollout(trainer, 9200, w, old=z, prefix=1)[0]
        full = rollout(trainer, 9200, z)[0]
        for key in ('state_hash', 'length', 'energy', 'low'):
            self.assertEqual(first[key], a[1][key])
            self.assertEqual(full[key], policies[-1][key])
        self.assertAlmostEqual(policies[-1]['utility'], (full['energy'] + full['low'])/2)
        self.assertTrue(all(torch.equal(v, state[k]) for k, v in trainer.actor.state_dict().items()))
        self.assertEqual(len(trainer.replay), 0)
        self.assertTrue(np.isfinite([row['realized_w'] for row in a]).all())
