"""Validate controlled preference interventions and exact trajectory reuse."""
from copy import deepcopy
from dataclasses import replace
import random
import unittest

import torch

from cmorl.core3_probe import ProbeConfig, TreeAgent, restore_agent, sample_preferences
from cmorl.coverage_probe import anchored_rows, collect, configure_update_anchor, tensor_digest
from cmorl.devices import isolated_rng
from cmorl.envs import TreeDefinition
from cmorl.ftn import FTN_SCHEDULE


class CoverageControlTests(unittest.TestCase):
    def test_anchor_changes_only_selected_rows_and_keeps_default_rng_draws(self):
        source = random.Random(4)
        weights = sample_preferences(32, 6, source)
        state = source.getstate()
        original = weights.clone()
        actual = anchored_rows(weights, 16)
        self.assertEqual(state, source.getstate())
        self.assertTrue(torch.equal(weights, original))
        self.assertTrue(torch.equal(actual[16:], weights[16:]))
        self.assertTrue(torch.equal(actual[:16, -1], torch.ones(16)))
        self.assertEqual(float(actual[:16, :-1].abs().sum()), 0)
        self.assertTrue(torch.equal(anchored_rows(weights, 0), weights))
        for count in (-1, 33, 1.5, True):
            with self.assertRaises(ValueError):
                anchored_rows(weights, count)

    def test_fixed_transitions_and_draws_reproduce_collector_and_allow_update_control(self):
        config = ProbeConfig(environment="ftn7", width=8, batch_size=32, warmup=32,
                             replay_capacity=100, learning_rate=.0003)
        definition = TreeDefinition(FTN_SCHEDULE[-1].known_ids,
                                    tuple(tuple(float((leaf + index) % 11) for index in range(6)) for leaf in range(128)))
        with isolated_rng(torch.device("cpu"), 17):
            collector = TreeAgent(255, config)
            for stage in FTN_SCHEDULE:
                collector.start_stage(stage)
            initial = deepcopy(collector.training_state())
            data = collect(collector, definition, 70, 2)
            self.assertEqual(sum(row["anchored"] for row in data["episodes"]), 5)
            self.assertEqual(len(data["transitions"]), 70)
            self.assertTrue(all(item.reward.observed_mask == (False, False, False, False, True, True)
                                for item in data["transitions"]))
            regular = restore_agent(deepcopy(initial))
            altered = restore_agent(deepcopy(initial))
            configure_update_anchor(regular, 0)
            configure_update_anchor(altered, 16)
            updates = 0
            for step, transition in enumerate(data["transitions"]):
                for agent in (regular, altered):
                    if step % 7 == 0:
                        sample_preferences(1, 6, agent.preference_rng)
                    agent.observe(transition)
                if len(regular.replay) >= 32:
                    self.assertEqual(regular.batch_rng.getstate(), altered.batch_rng.getstate())
                    actual = regular.update()
                    altered.update()
                    self.assertEqual(actual[0]["q_loss"], data["losses"][updates])
                    self.assertEqual(regular.preference_rng.getstate(), altered.preference_rng.getstate())
                    updates += 1
            self.assertEqual(updates, 39)
            self.assertEqual(tensor_digest(regular.q), data["final_q_sha256"])
            self.assertEqual(tensor_digest(regular.target), data["final_target_sha256"])
            self.assertNotEqual(tensor_digest(regular.q), tensor_digest(altered.q))
            self.assertEqual(regular.reward_table.state_dict(), altered.reward_table.state_dict())
            self.assertEqual(regular.replay.state_dict(), altered.replay.state_dict())

    def test_update_hook_preserves_default_samples(self):
        config = ProbeConfig(environment="ftn7", batch_size=4)
        with isolated_rng(torch.device("cpu"), 0):
            agent = TreeAgent(255, config)
            agent.start_stage(FTN_SCHEDULE[0])
            reference_rng = random.Random()
            reference_rng.setstate(agent.preference_rng.getstate())
            expected = sample_preferences(4, 2, reference_rng)
            self.assertTrue(torch.equal(agent.update_preferences(), expected))
            self.assertEqual(agent.preference_rng.getstate(), reference_rng.getstate())


if __name__ == "__main__":
    unittest.main()
