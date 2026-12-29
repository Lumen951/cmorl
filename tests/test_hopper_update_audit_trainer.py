"""Integration checks for full-state capture, replay and audited training hooks."""
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from cmorl.hopper_phase2b import Phase2BTrainer, Phase2BTrainerConfig
from cmorl.hopper_update_audit_trainer import (
    AuditedPhase2BTrainer,
    capture_env_state,
    capture_full_state,
    replay_position,
    restore_env_state,
    restore_full_state,
)
from cmorl.mo_hopper_v2 import RewardV2Config


def small_config():
    return Phase2BTrainerConfig(
        hidden_dim=16, layers=2, batch_size=4, replay_capacity=128,
        warmup_steps=4, actor_delay=2, soft_update_mode="actor_update",
        task="shared", seed=202,
    )


class StateTests(unittest.TestCase):
    def test_env_and_trainer_state_restore_exactly(self):
        torch.set_num_threads(1)
        config, reward = small_config(), RewardV2Config()
        trainer = Phase2BTrainer(config, reward)
        trainer.learn(9, log_every=4)
        payload = capture_full_state(trainer)
        twin = Phase2BTrainer(config, reward)
        restore_full_state(twin, payload)
        restored_env = capture_env_state(twin.env)
        self.assertTrue(np.array_equal(restored_env["mj_state"], payload["env"]["mj_state"]))
        self.assertTrue(np.array_equal(twin._last_observation, trainer._last_observation))
        action = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        expected = trainer.env.step(action)
        actual = twin.env.step(action)
        self.assertTrue(np.array_equal(expected[0], actual[0]))
        self.assertTrue(np.array_equal(expected[1], actual[1]))
        self.assertEqual(expected[2:4], actual[2:4])

    def test_disabled_audit_matches_vanilla_training(self):
        torch.set_num_threads(1)
        config, reward = small_config(), RewardV2Config()
        vanilla = Phase2BTrainer(config, reward)
        audited = AuditedPhase2BTrainer(config, reward)
        for trainer in (vanilla, audited):
            trainer.learn(16, log_every=5)
        self.assertEqual(asdict(vanilla.stats), asdict(audited.stats))
        for left, right in zip(vanilla.actor.parameters(), audited.actor.parameters()):
            self.assertTrue(torch.equal(left, right))
        for left, right in zip(vanilla.q1.parameters(), audited.q1.parameters()):
            self.assertTrue(torch.equal(left, right))
        self.assertTrue(torch.equal(
            vanilla.noise_generator.get_state(), audited.noise_generator.get_state()
        ))
        self.assertEqual(vanilla._episode_index, audited._episode_index)

    def test_enabled_audit_keeps_training_path_and_saves_replayable_positions(self):
        torch.set_num_threads(1)
        config, reward = small_config(), RewardV2Config()
        vanilla = Phase2BTrainer(config, reward)
        audited = AuditedPhase2BTrainer(config, reward)
        with tempfile.TemporaryDirectory() as directory:
            memory = audited._memory = None
            audited.configure_audit(
                audit_from=4, audit_until=16, position_steps=[6],
                position_dir=directory, reference_count=2, verify_count=2,
                memory_per_task=32, reference_fraction=0.5,
                memory_seed_offset=5100, sample_seed_offset=6100,
            )
            states = np.random.default_rng(3).normal(size=(32, 11)).astype(np.float32)
            for index, task in enumerate(("A", "B", "C")):
                for slot in range(32):
                    audited._memory.add(
                        task, states[(slot + index) % 32],
                        transfer_id=1000 + index * 100 + slot,
                    )
            vanilla.learn(16, log_every=5)
            audited.learn(16, log_every=5)
            self.assertEqual(asdict(vanilla.stats), asdict(audited.stats))
            for left, right in zip(vanilla.actor.parameters(), audited.actor.parameters()):
                self.assertTrue(torch.equal(left, right))
            self.assertTrue(torch.equal(
                vanilla.noise_generator.get_state(), audited.noise_generator.get_state()
            ))
            self.assertEqual([row["env_step"] for row in audited.audit_rows],
                             [6, 8, 10, 12, 14, 16])
            folder = Path(directory) / "step_0000006"
            expected_files = {"state.pt", "batch.pt", "expected.pt", "candidates.pt",
                              "metadata.json"}
            self.assertEqual({path.name for path in folder.iterdir()}, expected_files)
            twin = Phase2BTrainer(config, reward)
            result = replay_position(folder, twin)
            self.assertTrue(result["batch_identical"])
            self.assertTrue(result["last_observation_identical"])
            self.assertLessEqual(result["env_state_max_abs_diff"], 1e-12)
            self.assertLessEqual(result["replayed_actor_max_abs_diff"], 1e-7)
            self.assertLessEqual(result["replayed_optimizer_max_abs_diff"], 1e-7)
            self.assertTrue(result["actor_updates_matches"])
            self.assertLessEqual(result["actor_loss_max_abs_diff"], 1e-7)


if __name__ == "__main__":
    unittest.main()
