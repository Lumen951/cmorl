"""Tests for fixed-structure target-switch age measurements."""
import random
import unittest

import torch

from cmorl.age_probe import AgeProbeOptions, _definition, _exact_new_q, _fixed_transitions
from cmorl.contracts import ObjectiveStage
from cmorl.ftn import load_ftn_definition
from cmorl.core3_probe import ProbeConfig, TreeAgent


class AgeProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = load_ftn_definition("runs/assets/core3-ftn-17473bc2-20261203/fruit_data.py")
        cls.options = AgeProbeOptions(asset="unused", output="unused", old_updates=(0, 10),
                                      history_episodes=10, switch_episodes=10, new_updates=10)
        cls.definition = _definition(cls.full, cls.options)

    def test_fixed_data_and_masks(self):
        original = _fixed_transitions(self.definition, 20, 12, self.definition.objective_ids)
        repeated = _fixed_transitions(self.definition, 20, 12, self.definition.objective_ids)
        hidden = _fixed_transitions(self.definition, 20, 12, (self.options.old_objective,))
        self.assertEqual(original, repeated)
        self.assertEqual(len(original), 140)
        self.assertTrue(all(row.reward.observed_mask == (True, True) for row in original))
        self.assertTrue(all(row.reward.observed_mask == (True, False) for row in hidden))
        self.assertEqual([row.state for row in original], [row.state for row in hidden])
        self.assertEqual([row.action for row in original], [row.action for row in hidden])

    def test_exact_q_targets_match_tree_enumeration(self):
        nodes = list(range(127))
        for action in (0, 1):
            actual = _exact_new_q(self.definition, nodes, action, gamma=0.99)
            expected = []
            base = 127
            for node in nodes:
                depth = (node + 1).bit_length() - 1
                child = 2 * node + 1 + action
                leaves = []
                for leaf in range(128):
                    leaf_node = base + leaf
                    child_depth = (child + 1).bit_length() - 1
                    if ((leaf_node + 1) >> (7 - child_depth)) - 1 == child:
                        leaves.append(leaf)
                expected.append(max(self.definition.leaf_rewards[leaf][1] for leaf in leaves)
                                * 0.99 ** (6 - depth))
            self.assertTrue(torch.allclose(actual, torch.tensor(expected), atol=1e-6))

    def test_update_loss_can_select_only_exposed_objective(self):
        config = ProbeConfig(environment="ftn7", width=8, batch_size=2, warmup=2,
                             replay_capacity=16, learning_rate=0.001, steps_per_stage=7)
        agent = TreeAgent(255, config)
        agent.start_stage(ObjectiveStage("history", ("protein", "water"), ("protein",)))
        agent.loss_objective_indices = (0,)
        agent.update_preferences = lambda: torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        for item in _fixed_transitions(self.definition, 1, 18, ("protein",)):
            agent.observe(item)
        loss, _ = agent.update()
        self.assertTrue(torch.isfinite(torch.tensor(loss["q_loss"])))
        self.assertEqual(agent.loss_objective_indices, (0,))

    def test_options_reject_unordered_ages(self):
        with self.assertRaises(ValueError):
            AgeProbeOptions(asset="x", output="x", old_updates=(100, 10))


if __name__ == "__main__":
    unittest.main()
