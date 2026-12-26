import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cmorl.mo_hopper import OBJECTIVES, preference_vector
from scripts import eval_hopper_skill_reuse as reuse


def observation(seed, forward=0, energy=0, speed=0):
    row = dict.fromkeys(OBJECTIVES, 0.0)
    row.update(reset_seed=seed, state_hash=str(seed), length=500, terminated=False,
               speed_mps=speed, forward=forward, energy=energy)
    return row


class SkillReuseTests(unittest.TestCase):
    def setUp(self):
        self.candidates = {'old': preference_vector((0, 3), 1),
                           'request': preference_vector((0, 3))}
        self.data = {'old': {1: observation(1, 0, 10, 1), 2: observation(2, 0, 2, 2)},
                     'request': {1: observation(1, 2, 2), 2: observation(2, 4, 4)}}

    def summary(self):
        return reuse.summarize(self.data, self.candidates, ['request'], (1,), (2,))

    def test_common_grid_deduplicates_vertices(self):
        for common, n, targets in [({0, 3}, 11, 2), ({0, 3, 4}, 30, 4)]:
            grid, requests = reuse.panel(common)
            self.assertEqual(len({v.tobytes() for v in grid.values()}), n)
            self.assertEqual(len(requests), targets)
            self.assertTrue(set(requests) <= set(grid))
            for vector in grid.values():
                self.assertTrue(set(vector.nonzero()[0]) <= common)
                self.assertAlmostEqual(float(vector.sum()), 1.0)

    def test_held_out_loss_is_signed_and_scored_by_request(self):
        rows, scores, bands = self.summary()
        self.assertEqual(len(rows), 1)
        self.assertEqual(scores['request'], dict(selected='old', direct=4, available=1,
                                                 gap=-3, uniform=2.5))
        self.assertEqual(bands['slow']['selected'], 'old')
        self.assertFalse(bands['slow']['covered'])
        self.assertTrue(bands['stationary']['covered'])

    def test_direct_wins_ties_without_looking_at_holdout(self):
        self.data['old'][1]['energy'] = 4
        self.data['old'][2]['energy'] = 1000
        self.assertEqual(self.summary()[1]['request']['selected'], 'request')

    def test_reject_overlap_incomplete_or_unpaired(self):
        for holdout in [(1,), (2, 2), ()]:
            with self.assertRaises(ValueError):
                reuse.summarize(self.data, self.candidates, ['request'], (1,), holdout)
        self.data['old'][2]['state_hash'] = 'different'
        with self.assertRaisesRegex(ValueError, 'unpaired'):
            self.summary()
        del self.data['old'][2]
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.summary()

    def test_behavior_replacement_and_falls(self):
        row = observation(1, speed=1)
        self.assertTrue(reuse.success(row, 'slow'))
        row['terminated'] = True
        self.assertFalse(reuse.success(row, 'slow'))
        row.update(terminated=False, length=499)
        self.assertFalse(reuse.success(row, 'slow'))
        diff = reuse.compare(({}, {'slow': {'covered': True}}), ({}, {'fast': {'covered': True}}))
        self.assertEqual(diff['lost'], ['slow'])
        self.assertEqual(diff['gained'], ['fast'])
        self.assertEqual(diff['retained'], [])

    def test_native_speed_and_near_zero_distance(self):
        model = SimpleNamespace(env=SimpleNamespace(dt=0.01))
        for speed in [1.0, 0.0, -1.0]:
            row = dict(length=500, mean_effort=2., forward=500 * (1.5 * speed + 1 - 0.0004))
            with patch.object(reuse, 'rollout', return_value=(row, None, None)):
                measured = reuse.measure(model, 1, None)
            self.assertAlmostEqual(measured['speed_mps'], speed)
            self.assertAlmostEqual(measured['distance_m'], 5 * speed)
            if speed > 0:
                self.assertAlmostEqual(measured['effort_per_m'], 200.)
            else:
                self.assertIsNone(measured['effort_per_m'])

    def test_wrong_parent_age_is_rejected(self):
        wrong = SimpleNamespace(config=SimpleNamespace(seed=101), stage_index=0,
                                stats=SimpleNamespace(env_steps=499999))
        with patch.object(reuse, 'snapshot', return_value=wrong):
            with self.assertRaisesRegex(ValueError, 'unexpected training history'):
                reuse.load_parent(Path('runs'), 101, 1, {})

    def test_panel_files(self):
        def parent(root, seed, stage, audit):
            audit[f'{seed}/{stage}'] = {}
            return SimpleNamespace(encountered={0, 3} if stage == 1 else {0, 3, 4})

        with tempfile.TemporaryDirectory() as tmp, patch.object(reuse, 'load_parent', parent), \
                patch.object(reuse, 'measure', lambda model, seed, pref: observation(seed)), \
                patch.object(reuse, 'digest', return_value='test'), patch('builtins.print'):
            root = Path(tmp)
            out = root / 'out'
            audit = reuse.evaluate(root, out, (1,), (2,))
            self.assertEqual(len(audit['sources']), 12)
            self.assertEqual(audit['episodes'], 568)
            self.assertEqual(audit['choices'], 40)
            summary = json.loads((out / 'summary.json').read_text())
            self.assertEqual(summary['102/H3-H6']['retained'], ['stationary'])
            for name, rows in [('episodes', 568), ('choices', 40)]:
                self.assertEqual(len((out / f'{name}.csv').read_text().splitlines()), rows + 1)
            with self.assertRaises(FileExistsError):
                reuse.evaluate(root, out)
            with self.assertRaises(ValueError):
                reuse.evaluate(root, reuse.source(root, 101, 1)[0] / 'nested')
