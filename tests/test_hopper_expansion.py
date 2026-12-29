import unittest

import torch

from cmorl.hopper_expansion import BRANCH_REQUEST, FrozenExpansionActor
from cmorl.hopper_policy import PreferenceActor
from cmorl.mo_hopper_v2 import task_preference
from scripts.check_hopper_expansion import history, stability


class StabilityTests(unittest.TestCase):
    def setUp(self):
        self.curve = [dict(env_step=step, request=t, episodes=32, healthy_full_count=32,
                           success_count=26, mean_speed_mps=1.5 if t == 'B' else 1.,
                           mean_torso_height_m=0.8 if t == 'C' else 1.)
                      for step in (25000, 50000, 75000) for t in 'ABC']
        self.logs = [dict(env_steps=step, behavior_fraction_A=0.5,
                          behavior_fraction_B=0.2, behavior_fraction_C=0.3)
                     for step in range(5000, 75001, 5000)]

    def test_joint_requires_cross_gaps_and_counts_exposure(self):
        self.curve[5]['mean_torso_height_m'] = 1.
        rows = stability(self.curve, self.logs)
        stats = history(rows)
        self.assertEqual(stats['joint_steps'], [25000, 75000])
        self.assertEqual(stats['longest_streak'], 1)
        self.assertEqual(stats['B']['steps'], 15000)
        self.assertEqual(stats['C']['base_passes'], 3)
        self.curve[5]['mean_torso_height_m'] = 0.8
        self.curve[1]['mean_speed_mps'] = 1.49
        self.assertEqual(history(stability(self.curve, self.logs))['longest_streak'], 2)

    def test_reject_duplicate_or_incomplete_panel(self):
        for curve in (self.curve[:-1], self.curve + self.curve[:1]):
            with self.assertRaises(ValueError):
                stability(curve, self.logs)


class ExpansionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(925)
        self.original = PreferenceActor(hidden_dim=16)
        self.expanded = FrozenExpansionActor(self.original)
        self.obs = torch.randn(32, 11)
        self.prefs = torch.stack([*(torch.as_tensor(task_preference(t)) for t in 'ABC'),
                                  torch.tensor(BRANCH_REQUEST)]).repeat(8, 1)
        self.active = torch.arange(32) % 4 == 3

    def test_zero_insertion_identical_single_and_batched(self):
        self.assertTrue(torch.equal(self.expanded(self.obs, self.prefs),
                                    self.original(self.obs, self.prefs)))
        for x, w in zip(self.obs[:4], self.prefs[:4]):
            self.assertTrue(torch.equal(self.expanded(x, w), self.original(x, w)))

    def test_exact_route_and_bounds(self):
        with torch.no_grad():
            self.expanded.branch.output.bias.copy_(torch.tensor([100., -100., 100.]))
        prefs = self.prefs.clone()
        prefs[0] = prefs[3] + torch.tensor([1e-6, -1e-6, 0., 0., 0.])
        prefs[1] = torch.as_tensor(task_preference('J'))
        actions = self.expanded(self.obs, prefs)
        expected = self.original(self.obs, prefs)
        self.assertTrue(torch.equal(actions[~self.active], expected[~self.active]))
        self.assertTrue(torch.equal(actions[self.active], torch.tensor([2., -2., 4.]).expand(8, 3)))
        self.assertTrue(torch.equal(self.expanded(self.obs[3], prefs[3]), actions[3]))

    def test_old_only_bypasses_branch(self):
        def fail_if_called(*args):
            self.fail('old requests evaluated new parameters')
        hook = self.expanded.branch.register_forward_hook(fail_if_called)
        self.addCleanup(hook.remove)
        out = self.expanded(self.obs[:3], self.prefs[:3])
        self.assertFalse(out.requires_grad)
        self.assertTrue(torch.equal(out, self.original(self.obs[:3], self.prefs[:3])))

    def test_mixed_batch_old_rows_have_zero_branch_gradient(self):
        out = self.expanded(self.obs, self.prefs)
        out[~self.active].sum().backward()
        for p in self.expanded.branch.parameters():
            self.assertTrue(torch.equal(p.grad, torch.zeros_like(p)))

    def test_adam_updates_transfer_gradients_and_preserve_old_actions(self):
        # Only generated observations and targets, never evaluation states.
        branch = self.expanded.branch
        optimizer = torch.optim.Adam(branch.parameters(), lr=3e-4)
        old = {k: v.clone() for k, v in self.original.state_dict().items()}
        baseline = self.original(self.obs, self.prefs).detach()
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            out = self.expanded(self.obs, self.prefs)
            (out[self.active] - 0.7).square().mean().backward()
            self.assertGreater(branch.output.weight.grad.norm().item(), 0)
            for layer in (branch.first, branch.second, branch.lateral1, branch.lateral2):
                self.assertEqual(layer.weight.grad.norm().item() == 0, step == 0)
            optimizer.step()
            after = self.expanded(self.obs, self.prefs)
            self.assertTrue(torch.equal(after[~self.active], baseline[~self.active]))
            self.assertFalse(torch.equal(after[self.active], baseline[self.active]))
        for p in self.expanded.base.parameters():
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad)
            self.assertNotIn(p, optimizer.state)
        for k, v in old.items():
            self.assertTrue(torch.equal(self.expanded.base.state_dict()[k], v))
            self.assertTrue(torch.equal(self.original.state_dict()[k], v))

    def test_copy_is_independent_and_state_round_trips(self):
        with torch.no_grad():
            self.original.net[0].weight.fill_(1.)
            self.expanded.branch.output.bias.fill_(0.1)
        self.assertTrue(all(p.requires_grad for p in self.original.parameters()))
        self.assertFalse(torch.equal(self.original.net[0].weight, self.expanded.base.net[0].weight))
        restored = FrozenExpansionActor(self.original)
        restored.load_state_dict(self.expanded.state_dict())
        self.assertTrue(torch.equal(restored(self.obs, self.prefs), self.expanded(self.obs, self.prefs)))
        self.assertFalse(any(p.requires_grad for p in restored.base.parameters()))

    def test_reject_incompatible_inputs(self):
        for actor in (PreferenceActor(layers=1), PreferenceActor(preference_dim=4)):
            with self.assertRaises(ValueError):
                FrozenExpansionActor(actor)
        for obs, pref in [(self.obs, self.prefs[:2]), (self.obs, self.prefs[:, :4]),
                          (self.obs[0, :10], self.prefs[0])]:
            with self.assertRaises(ValueError):
                self.expanded(obs, pref)
