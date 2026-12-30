import copy
import math
import unittest

import torch

from cmorl.hopper_growth import GrowthFork, GrowthAnchor, region, SCHEDULE
from cmorl.hopper_phase2b import Phase2BTrainer, Phase2BTrainerConfig


class GrowthTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        parent = Phase2BTrainer(Phase2BTrainerConfig(task='A', hidden_dim=16, batch_size=4,
                               replay_capacity=128, warmup_steps=8, actor_delay=2))
        self.addCleanup(parent.env.close)
        parent.learn(20)
        self.t = GrowthFork.from_parent(copy.deepcopy(parent.snapshot_state()), 'B')
        self.addCleanup(self.t.env.close)
        self.t.learn(8)
        self.ref = GrowthAnchor(self.t, torch.randn(20,11))

    def test_preserves_function_and_adam(self):
        t = self.t
        q = t.q1
        for cycle in range(4):
            old, target, opt = t.actor, t.actor_target, t.actor_optimizer
            rng = torch.get_rng_state()
            birth = self.ref.expand(t, 8)
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            self.assertLess(birth['max_error'], 5e-5)
            self.assertIs(q,t.q1)
            for src, dst in ((old,t.actor),(target,t.actor_target)):
                for p,x in zip(src.parameters(),dst.parameters()):
                    self.assertTrue(torch.equal(x[region(p)],p))
            for p,x in zip(old.parameters(), t.actor.parameters()):
                for k in ('exp_avg','exp_avg_sq'):
                    v = t.actor_optimizer.state[x][k].clone()
                    self.assertTrue(torch.equal(v[region(p)],opt.state[p][k]))
                    v[region(p)]=0
                    self.assertEqual(int(v.count_nonzero()),0)
                self.assertEqual(opt.state[p]['step'],t.actor_optimizer.state[x]['step'])
            t.learn(14+6*cycle)
            self.assertGreater(float(t.actor.net[4].weight[:,-8:].detach().norm()),0)
            self.assertEqual(self.ref.cohort(t,birth)['age'],3)
            row,units = self.ref.inspect(t)
            self.assertEqual(len(units),2*birth['width'])
            self.assertGreater(row['drift_rms'],0)
            self.assertEqual(t.snapshot_state()['actor_meta']['hidden_dim'], birth['width'])
            t._log_values()

    def test_frozen_old_blocks(self):
        old = self.t.actor
        self.ref.expand(self.t,8,True)
        self.t.learn(28)
        for p,q in zip(old.parameters(),self.t.actor.parameters()):
            self.assertTrue(torch.equal(p,q[region(p)]))
        self.assertGreater(float(self.t.actor.net[4].weight[:,16:].detach().norm()),0)

    def test_single_row_effect_and_mixture(self):
        from scripts.probe_hopper_growth import neurons, revert, mix
        t = self.t
        before = copy.deepcopy(t.actor)
        t.learn(10)
        x, pref = self.ref.obs, self.ref.pref
        with torch.no_grad():
            a = t.actor(x,pref)
            rows = neurons(t.actor,before,[p.grad for p in t.actor.parameters()],x,pref,before,'AB',1)
            for r in rows:
                alt = revert(t.actor,before,r['layer'],[r['unit']])
                actual = ((alt(x,pref)-a)/(t.actor.action_high-t.actor.action_low)).square().mean().sqrt()
                self.assertAlmostEqual(float(actual),r['rollback_rms'],delta=1e-6)
            self.assertTrue(torch.equal(a,t.actor(x,pref)))
        self.assertEqual(mix(.5).tolist(),[.25,.25,.5,0.,0.])

    def test_readout_counterfactual(self):
        from cmorl.hopper_growth import GrowthFork
        import copy
        from cmorl.hopper_phase2b import Phase2BTrainer, Phase2BTrainerConfig
        from scripts.analyze_hopper_growth_paths import probe, intervene, old_step
        torch.manual_seed(812)
        base = Phase2BTrainer(Phase2BTrainerConfig(task='A',hidden_dim=16,batch_size=4,replay_capacity=128,warmup_steps=8,actor_delay=2))
        self.addCleanup(base.env.close)
        base.learn(12)
        a = GrowthFork.from_parent(copy.deepcopy(base.snapshot_state()),'B')
        self.addCleanup(a.env.close)
        obs = torch.randn(30,11)
        self.ref = GrowthAnchor(a, obs)
        a.learn(8)
        self.ref.expand(a,8)
        a.learn(16)
        row = probe(a.actor,base.actor,obs)
        self.assertTrue(all(v>=0 for v in row.values() if v is not None))
        self.assertTrue(all(math.isfinite(v) for v in row.values() if v is not None))
        with torch.no_grad():
            keep = copy.deepcopy(a.actor)
            keep.net[0].weight[:16],keep.net[0].weight[16:] = base.actor.net[0].weight,0.
            # Changing only old input rows, with downstream weights retained, does not preserve old actions.
            self.assertFalse(torch.allclose(keep(obs,torch.as_tensor([[.5,0,.5,0,0]])*torch.ones(len(obs),1)),base.actor(obs,torch.as_tensor([[.5,0,.5,0,0]])*torch.ones(len(obs),1))))
        self.assertGreater(float(old_step(a.actor,base.actor,base.actor).norm()),0)

    def test_schedule(self):
        for k in ('AGN','Direct'):
            self.assertEqual(sum(SCHEDULE[k].values()),32)
            self.assertEqual(min(SCHEDULE[k]),10000)
        self.assertEqual(SCHEDULE['Frozen8'][10000],SCHEDULE['AGN'][10000])
