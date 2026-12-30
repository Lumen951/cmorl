import copy
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cmorl.hopper_phase2b import Phase2BTrainer, Phase2BTrainerConfig
from cmorl.hopper_switch import Anchor, Fork, trajectory, STEPS, EARLY, SEEDS, SHORT, INTERVAL, EPISODES
from cmorl.mo_hopper_v2 import task_preference, task_visible_mask
from scripts import hopper_switch as runner


def populate_replay(t, n=16):
    rng = np.random.default_rng(123)
    for i in range(n):
        t.replay.add(rng.normal(size=11).astype(np.float32), rng.normal(size=3).astype(np.float32),
                     rng.normal(size=5).astype(np.float32)*t.visible_mask, t.visible_mask,
                     rng.normal(size=11).astype(np.float32), False, i)
        t.stats.env_steps += 1


class SwitchTests(unittest.TestCase):
    def setUp(self):
        t = Phase2BTrainer(Phase2BTrainerConfig(task='A', hidden_dim=16, batch_size=4,
                                               replay_capacity=64, warmup_steps=8, actor_delay=2))
        self.addCleanup(t.env.close)
        populate_replay(t)
        t.update_critic()
        t.update_actor()
        t.soft_update()
        self.parent = copy.deepcopy(t.snapshot_state())

    def fork(self, task):
        t = Fork.from_parent(copy.deepcopy(self.parent), task)
        self.addCleanup(t.env.close)
        return t

    def test_forks(self):
        a, b = self.fork('A'), self.fork('B')
        for t in (a,b):
            self.assertEqual(len(t.replay), 0)
            self.assertEqual(t.stats.actor_updates, 0)
            self.assertIsNone(t._last_observation)
            for net, state in self.parent['models'].items():
                for k, v in getattr(t, net).state_dict().items():
                    self.assertTrue(torch.equal(v, state[k]))
            for opt in ('actor', 'critic'):
                loaded = getattr(t, opt+'_optimizer').state_dict()
                for k, values in loaded['state'].items():
                    for key, value in values.items():
                        self.assertTrue(torch.equal(value, self.parent['optimizers'][opt]['state'][k][key]))
        np.testing.assert_array_equal(b.visible_mask, task_visible_mask(('B',)))
        np.testing.assert_array_equal(b.encountered_mask, b.visible_mask)
        np.testing.assert_array_equal(a.reset_environment(), b.reset_environment())
        np.testing.assert_array_equal(b._last_preference, task_preference('B'))
        self.assertTrue(torch.equal(a.noise_generator.get_state(), b.noise_generator.get_state()))
        # Compare with the usual post-warmup exploration rule using the same random stream.
        a.stats.env_steps = 8
        p = task_preference('B')
        np.testing.assert_array_equal(a.act(a._last_observation,p), b.act(b._last_observation,p))
        with self.assertRaises(ValueError):
            Fork.from_parent(self.parent,'C')

    def test_read_only_diagnostics_and_updates(self):
        a, b = self.fork('B'), self.fork('B')
        for t in (a,b):
            populate_replay(t)
        fixed = torch.as_tensor(a.replay.obs[:8]).clone()
        ref = Anchor(a, fixed)
        rows = []
        a.observer = lambda t, before: rows.append(ref.step(t, before))
        for _ in range(4):
            for t in (a,b):
                t.update_critic()
                t.update_actor()
                t.soft_update()
            d, units = ref.inspect(a)
            self.assertEqual(len(units), 32)
            self.assertTrue(0 <= d['cancellation'] <= 1)
            self.assertGreater(d['drift_rms'], 0)
            for net, state in a.snapshot_state()['models'].items():
                for k, v in state.items():
                    self.assertTrue(torch.equal(v, getattr(b,net).state_dict()[k]))
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row['parameter_l2'] > 0 for row in rows))
        self.assertEqual(rows[-1]['drift_rms'],d['drift_rms'])
        self.assertEqual(a.replay_rng.bit_generator.state, b.replay_rng.bit_generator.state)
        self.assertTrue(torch.equal(a.noise_generator.get_state(), b.noise_generator.get_state()))
        self.assertEqual(a._log_values(), b._log_values())

    def test_schedule_and_summary(self):
        self.assertEqual(EPISODES*2, 2816)
        self.assertEqual(EPISODES*2*500, 1408000)
        self.assertEqual((len(SEEDS), len(SHORT), EARLY), (32,8,(1,10,100,500)))
        rows = [dict(step=i,panel='full',success_count=32) for i in range(0,STEPS+1,INTERVAL)]
        rows[2]['success_count'] = 24
        rows.append(dict(step=10010,panel='early',success_count=0))
        result = trajectory(rows)
        self.assertEqual(result['drop_steps'], [50000])
        self.assertEqual(result['first_three_end'], 125000)
        self.assertEqual(result['recovery_delay'], 25000)
        self.assertAlmostEqual(result['deficit_auc'], .25/20)
        self.assertEqual(result['max_drawdown'], 8)
        with self.assertRaises(ValueError):
            trajectory(rows[1:])

    def test_panel_isolation_and_budget(self):
        def fake(actor, task, seeds, reward, policy_label):
            return [dict(reset_seed=i,length=500,base_success=True) for i in seeds]
        def summarize(rows, task):
            return dict(success_count=len(rows), mean_speed_mps=1 if task=='A' else 2,
                        jump_failure_totals={}, termination_causes={},task=task)
        with TemporaryDirectory() as tmp, patch.object(runner, 'evaluate_request',fake), \
                patch.object(runner,'summarize_episodes',summarize):
            root = Path(tmp)
            (root/'config.resolved.json').write_text('{}')
            b = runner.Branch(root, self.fork('B'), {'git':{}})
            self.assertTrue(b.evaluate()['B']['joint_pass'])
            b.t.stats.env_steps = 10010
            self.assertIsNone(b.evaluate(True)['B']['joint_pass'])
            self.assertEqual(b.count, 80)
            with (b.path/'evaluation/episodes.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),80)
            self.assertEqual(len(b.t.replay),0)
            b.count = EPISODES
            b.t.stats.env_steps = 25000
            with self.assertRaises((RuntimeError, ValueError, AssertionError)):
                b.evaluate()
