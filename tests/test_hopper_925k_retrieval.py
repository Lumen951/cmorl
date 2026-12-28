import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from cmorl.mo_hopper_v2 import task_preference
from scripts import probe_hopper_925k_retrieval as retrieval


def panel(values):
    return [dict(reset_seed=seed,
                 **{task + '_base_success': ok for task in retrieval.TASKS},
                 **{task + '_weighted_return': value for task in retrieval.TASKS})
            for seed, (ok, value) in zip(retrieval.CAL, values)]


class GridTests(unittest.TestCase):
    def test_grid_is_deduplicated_and_keeps_jump_zero(self):
        grid = retrieval.preferences()
        self.assertEqual(len(grid), 21)
        self.assertEqual([item['input'] for item in grid[:3]], list(retrieval.TASKS))
        vectors = [item['preference'] for item in grid]
        self.assertEqual(len(set(vectors)), 21)
        for item in grid:
            self.assertAlmostEqual(sum(item['preference']), 1.)
            self.assertEqual(item['preference'][4], 0)
        self.assertEqual(grid[0]['preference'], (.5, 0., .5, 0., 0.))
        self.assertEqual(grid[-1]['input'], 'C>B@0.30')
        self.assertEqual(grid[-1]['preference'], (.35, .15, .15, .35, 0.))
        with self.assertRaisesRegex(ValueError, 'preference grid'):
            retrieval.require(False, 'preference grid')

    def test_holdout_inputs_are_unique_and_bounded(self):
        picks = {'seen': {t: {'input': t} for t in retrieval.TASKS},
                 'extended': {t: {'input': t} for t in retrieval.TASKS}}
        self.assertEqual(retrieval.holdout_inputs(picks), list(retrieval.TASKS))
        picks['extended'] = {'A': {'input': 'A>C@0.05'}, 'B': {'input': 'B>A@0.15'},
                             'C': {'input': 'C>B@0.30'}}
        names = retrieval.holdout_inputs(picks)
        self.assertEqual(names, ['A', 'B', 'C', 'A>C@0.05', 'B>A@0.15', 'C>B@0.30'])
        self.assertEqual(len(set(names)), 6)
        picks['seen']['A'] = {'input': 'A>C@0.05'}
        with self.assertRaisesRegex(ValueError, 'seen choice'):
            retrieval.holdout_inputs(picks)


class ScoringTests(unittest.TestCase):
    def test_same_trajectory_is_scored_by_each_request(self):
        returns = np.array([1., 2., 3., 4., 0.])
        data = retrieval.trajectory('obj', 'A', 32000, returns, [1.] * 500, [1.2] * 500,
                                    4.5, 500, 500, .01, False, True, 'time_limit')
        for task in retrieval.TASKS:
            self.assertAlmostEqual(data[task + '_weighted_return'], float(returns @ task_preference(task)))
        self.assertAlmostEqual(data['A_weighted_return'], 2.)
        self.assertAlmostEqual(data['B_weighted_return'], 2.5)
        self.assertAlmostEqual(data['C_weighted_return'], 2.5)
        self.assertTrue(data['A_base_success'])
        self.assertFalse(data['B_base_success'])
        self.assertTrue(data['C_base_success'])
        self.assertTrue(data['healthy_full'])

    def test_short_episode_is_never_a_success(self):
        data = retrieval.trajectory('obj', 'C', 32000, np.zeros(5), [1.] * 120, [1.] * 120,
                                    1., 120, 500, .01, False, False, 'time_limit')
        self.assertFalse(data['healthy_full'])
        self.assertFalse(data['C_base_success'])
        self.assertAlmostEqual(data['C_mean_abs_speed_error_mps'], 0.)
        self.assertLess(data['C_distance_margin'], 0.)

    def test_selection_prefers_gate_then_return_and_registered_tie(self):
        passing = [(True, 400.)] * 32
        better = [(True, 410.)] * 32
        panel_rows = {'A': panel(passing), 'C': panel(better)}
        vectors = {'A': (.5, 0., .5, 0., 0.), 'C': (.5, 0., 0., .5, 0.)}
        picks = retrieval.selection(panel_rows, 'obj', 'B', 'seen', ['A', 'C'], vectors,
                                   {'A': 0, 'C': 1})
        self.assertEqual(picks['input'], 'C')
        self.assertEqual(picks['successes'], 32)
        self.assertTrue(picks['qualified'])
        equal = {'A': panel(passing), 'C': panel(passing)}
        tie = retrieval.selection(equal, 'obj', 'C', 'seen', ['A', 'C'], vectors, {'A': 0, 'C': 1})
        self.assertEqual(tie['input'], 'C')
        near = retrieval.selection(equal, 'obj', 'B', 'seen', ['A', 'C'], vectors, {'A': 0, 'C': 1})
        self.assertEqual(near['input'], 'A')
        weak = {'A': panel([(False, 100.)] * 32), 'C': panel([(False, 200.)] * 32)}
        fallback = retrieval.selection(weak, 'obj', 'B', 'seen', ['A', 'C'], vectors, {'A': 0, 'C': 1})
        self.assertEqual(fallback['input'], 'C')
        self.assertFalse(fallback['qualified'])
        self.assertEqual(fallback['candidates'], 2)

    def test_selection_requires_the_calibration_panel(self):
        short = {'A': panel([(True, 1.)] * 31)}
        with self.assertRaisesRegex(ValueError, 'unpaired'):
            retrieval.selection(short, 'obj', 'A', 'seen', ['A'], {'A': (.5, 0., .5, 0., 0.)}, {'A': 0})

    def test_cross_request_requires_direct_a(self):
        lookup = {('obj', task, 'seen'): dict(input=task, successes=32, cross_gap=1., direct_a_gate=True)
                  for task in retrieval.TASKS}
        lookup['obj', 'C', 'seen'] = dict(input='C', successes=32, cross_gap=-.2, direct_a_gate=True)
        self.assertTrue(retrieval.mapping_row('obj', 'seen', lookup)['joint_pass'])
        lookup['obj', 'C', 'seen'] = dict(input='C', successes=32, cross_gap=.2, direct_a_gate=True)
        self.assertFalse(retrieval.mapping_row('obj', 'seen', lookup)['joint_pass'])
        lookup['obj', 'C', 'seen'] = dict(input='C', successes=32, cross_gap=-.2, direct_a_gate=True)
        lookup['obj', 'A', 'seen']['direct_a_gate'] = False
        self.assertFalse(retrieval.mapping_row('obj', 'seen', lookup)['joint_pass'])

    def test_bootstrap_is_seeded_and_ordered(self):
        values = [1., 2., 3., 4.]
        low, high = retrieval.bootstrap(values)
        self.assertLessEqual(low, high)
        self.assertEqual((low, high), retrieval.bootstrap(values))
        self.assertLessEqual(retrieval.bootstrap(values, seed=1)[0], retrieval.bootstrap(values, seed=1)[1])


class OutputTests(unittest.TestCase):
    def test_reject_existing_directory_and_outside_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                retrieval.r1a.check_output(Path(tmp) / 'new')
            existing = Path(tmp) / 'taken'
            existing.mkdir()
            with patch.object(retrieval.r1a, 'RUNS', Path(tmp)), self.assertRaises(FileExistsError):
                retrieval.r1a.check_output(existing)


if __name__ == '__main__':
    unittest.main()
