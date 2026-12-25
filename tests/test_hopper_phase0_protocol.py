"""Acceptance tests for the SPEC-026 clean protocol and fork overrides."""

from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cmorl.hopper_trainer import (
    GRID_WEIGHTS,
    HopperTrainer,
    HopperTrainerConfig,
)


def _small_config(**overrides) -> HopperTrainerConfig:
    values = dict(
        seed=7,
        hidden_dim=16,
        layers=2,
        batch_size=8,
        replay_capacity=64,
        warmup_steps=4,
        reward_batch_size=8,
        actor_delay=2,
    )
    values.update(overrides)
    return HopperTrainerConfig(**values)


def _trained(**overrides) -> HopperTrainer:
    config = _small_config(
        batch_size=4,
        reward_batch_size=4,
        hidden_dim=8,
        **overrides,
    )
    trainer = HopperTrainer(config)
    trainer.learn(12, 0, (0, 3), log_every=100)
    return trainer


class PreferenceSamplingTests(unittest.TestCase):
    def test_mixture_concentrates_on_current_pair_and_records_coverage(self):
        config = _small_config(
            preference_sampling="mixture",
            preference_exact_weight=0.4,
            preference_grid_weight=0.4,
            preference_dirichlet_weight=0.2,
        )
        trainer = HopperTrainer(config)
        trainer.set_stage(1, (3, 4))
        preferences = [trainer.sample_preference() for _ in range(600)]
        counts = trainer.preference_coverage()
        self.assertEqual(counts["total"], 600)
        self.assertEqual(sum(counts["source_counts"].values()), 600)
        self.assertGreater(counts["source_counts"]["exact"], 0)
        self.assertGreater(counts["source_counts"]["grid"], 0)
        self.assertGreater(counts["source_counts"]["dirichlet"], 0)
        self.assertGreaterEqual(
            counts["exact_current_pair_fraction"],
            counts["source_counts"]["exact"] / 600,
        )
        self.assertEqual(counts["exact_current_pair_count"], sum(
            1 for p in preferences if tuple(p) == (0, 0, 0, 0.5, 0.5)
        ))
        self.assertGreater(counts["grid_cells_covered"], 0)
        self.assertGreater(counts["unique_preferences"], 3)
        for preference in preferences:
            self.assertAlmostEqual(float(preference.sum()), 1.0, places=5)
            for index in (1, 2):
                self.assertEqual(float(preference[index]), 0.0)
        self.assertTrue(any(tuple(p) == (0, 0, 0, 0.5, 0.5) for p in map(tuple, preferences)))

    def test_grid_mode_covers_weights_and_pairs_only_over_encountered(self):
        config = _small_config(preference_sampling="grid")
        trainer = HopperTrainer(config)
        trainer.set_stage(1, (3, 4))
        trainer.set_stage(2, (4, 0))  # encountered {0, 3, 4}
        preferences = np.stack([trainer.sample_preference() for _ in range(800)])
        self.assertTrue(np.all(preferences[:, [1, 2]] == 0.0))
        for row in preferences:
            support = np.flatnonzero(row > 1e-6)
            self.assertIn(len(support), (1, 2))
            if len(support) == 2:
                self.assertIn(round(float(row[support[0]]), 3), GRID_WEIGHTS)
            else:
                self.assertAlmostEqual(float(row[support[0]]), 1.0, places=5)
        self.assertEqual(trainer.preference_source_counts["grid"], 800)
        coverage = trainer.preference_coverage()
        self.assertEqual(coverage["grid_cells_total"], 3 * 3 + 3)

    def test_mixture_rejects_bad_weights(self):
        with self.assertRaises(ValueError):
            HopperTrainer(_small_config(
                preference_sampling="mixture",
                preference_exact_weight=0.5,
                preference_grid_weight=0.5,
                preference_dirichlet_weight=0.5,
            ))


class PairedStreamTests(unittest.TestCase):
    def test_paired_streams_are_identical_across_different_snapshot_rngs(self):
        source = _trained()
        with tempfile.TemporaryDirectory() as directory:
            path = source.save_snapshot(Path(directory) / "snapshot.pt")
            first = HopperTrainer.from_snapshot(path)
            second = HopperTrainer.from_snapshot(path)
        # Deliberately make the pre-fork RNG state differ.
        second.exploration_rng = np.random.default_rng(999)
        second.preference_rng = np.random.default_rng(998)
        second.replay_rng = np.random.default_rng(997)
        second.augment_rng = np.random.default_rng(996)
        second.noise_generator.manual_seed(995)
        second.env.set_rng_state(np.random.default_rng(994).bit_generator.state)
        overrides = dict(
            paired_seed=4242,
            preference_sampling="mixture",
            preference_exact_weight=0.4,
            preference_grid_weight=0.4,
            preference_dirichlet_weight=0.2,
        )
        first.apply_fork_overrides(**overrides)
        second.apply_fork_overrides(**overrides)
        first.learn(20, 1, (3, 4), log_every=100)
        second.learn(20, 1, (3, 4), log_every=100)
        self.assertEqual(first.stats, second.stats)
        for name in ("actor", "q1", "q2", "actor_target", "q1_target", "q2_target", "reward_model"):
            left = getattr(first, name).state_dict()
            right = getattr(second, name).state_dict()
            for key, value in left.items():
                self.assertTrue(torch.equal(value, right[key]), msg=f"{name}.{key}")
        for key in ("obs", "action", "rewards", "visible", "preference", "next_obs", "done"):
            self.assertTrue(
                np.array_equal(getattr(first.replay, key), getattr(second.replay, key)),
                msg=key,
            )
        self.assertEqual(first._paired_episode, second._paired_episode)
        self.assertEqual(first._paired_steps, second._paired_steps)
        self.assertEqual(first._paired_critic_updates, second._paired_critic_updates)
        self.assertGreater(first.preference_coverage()["total"], 0)

    def test_paired_episode_reset_uses_episode_indexed_initial_state(self):
        config = _small_config(paired_seed=123)
        first = HopperTrainer(config)
        second = HopperTrainer(config)
        first.set_stage(1, (3, 4))
        second.set_stage(1, (3, 4))
        second.env.set_rng_state(np.random.default_rng(1).bit_generator.state)
        first.reset_environment()
        second.reset_environment()
        self.assertTrue(np.array_equal(first._last_observation, second._last_observation))
        self.assertTrue(np.array_equal(first._last_preference, second._last_preference))
        first.reset_environment()
        second.reset_environment()
        self.assertTrue(np.array_equal(first._last_observation, second._last_observation))
        self.assertTrue(np.array_equal(first._last_preference, second._last_preference))


class ForkOverrideTests(unittest.TestCase):
    def test_critic_lr_override_changes_only_optimizer_lr_and_records(self):
        source = _trained()
        with tempfile.TemporaryDirectory() as directory:
            path = source.save_snapshot(Path(directory) / "snapshot.pt")
            fork = HopperTrainer.from_snapshot(path, critic_lr_factor=0.1)
            reset = HopperTrainer.from_snapshot(path, reset_critic_adam=True)
        self.assertAlmostEqual(fork.config.critic_lr, source.config.critic_lr * 0.1)
        for group in fork.critic_optimizer.param_groups:
            self.assertAlmostEqual(group["lr"], fork.config.critic_lr)
        self.assertTrue(fork.fork_overrides)
        self.assertEqual(fork.fork_overrides[0]["before"]["critic_lr"], source.config.critic_lr)
        self.assertEqual(fork.fork_overrides[0]["after"]["critic_lr"], fork.config.critic_lr)
        # Actor and reward optimizer states are untouched; critic moments survive.
        self.assertEqual(fork.actor_optimizer.state_dict()["param_groups"],
                         source.actor_optimizer.state_dict()["param_groups"])
        self.assertEqual(fork.reward_optimizer.state_dict()["param_groups"],
                         source.reward_optimizer.state_dict()["param_groups"])
        self.assertEqual(fork.critic_optimizer.state_dict()["state"].keys(),
                         source.critic_optimizer.state_dict()["state"].keys())
        # Reset Adam replaces only critic moments.
        self.assertEqual(reset.critic_optimizer.state_dict()["state"], {})
        self.assertEqual(reset.config.critic_lr, source.config.critic_lr)
        self.assertTrue(reset.fork_overrides[0]["reset_critic_adam"])
        # Model predictions before any new update are identical.
        obs = torch.randn(4, source.observation_dim)
        action = torch.zeros(4, source.action_dim)
        pref = torch.tensor([[0.0, 0.0, 0.0, 0.5, 0.5]]).expand(4, -1)
        with torch.no_grad():
            base = source.q1(obs, action, pref)
            for other in (fork, reset):
                torch.testing.assert_close(other.q1(obs, action, pref), base)
                for name in ("actor", "q2", "q1_target", "q2_target", "reward_model"):
                    left = getattr(source, name).state_dict()
                    right = getattr(other, name).state_dict()
                    for key, value in left.items():
                        self.assertTrue(torch.equal(value, right[key]), msg=f"{name}.{key}")

    def test_snapshot_after_fork_roundtrip_keeps_override_config(self):
        source = _trained()
        with tempfile.TemporaryDirectory() as directory:
            path = source.save_snapshot(Path(directory) / "snapshot.pt")
            fork = HopperTrainer.from_snapshot(
                path, critic_lr_factor=0.1, paired_seed=55,
                preference_sampling="exact",
            )
            new_path = fork.save_snapshot(Path(directory) / "fork.pt")
            restored = HopperTrainer.from_snapshot(new_path)
        self.assertEqual(restored.config, fork.config)
        self.assertAlmostEqual(restored.config.critic_lr, source.config.critic_lr * 0.1)
        self.assertEqual(restored.config.paired_seed, 55)
        self.assertEqual(restored.fork_overrides, fork.fork_overrides)
        self.assertEqual(restored.critic_optimizer.state_dict()["state"].keys(),
                         fork.critic_optimizer.state_dict()["state"].keys())

    def test_undeclared_fork_override_is_rejected(self):
        source = _trained()
        with self.assertRaises(ValueError):
            source.apply_fork_overrides(actor_lr=0.0)
        with self.assertRaises(ValueError):
            source.apply_fork_overrides(critic_lr_factor=0.0)


class EvaluationIsolationTests(unittest.TestCase):
    def test_evaluation_is_deterministic_and_leaves_training_state_untouched(self):
        source = _trained(paired_seed=11)
        source.set_stage(1, (3, 4))
        source._last_observation = source.env.reset()
        source._last_preference = np.array([0, 0, 0, 0.5, 0.5], dtype=np.float32)
        size_before = len(source.replay)
        actor_before = {k: v.clone() for k, v in source.actor.state_dict().items()}
        first = source.evaluate(np.array([0, 0, 0, 0.5, 0.5], dtype=np.float32), episodes=1)
        source.exploration_rng = np.random.default_rng(999)
        second = source.evaluate(np.array([0, 0, 0, 0.5, 0.5], dtype=np.float32), episodes=1)
        self.assertEqual(first["episode_length"], second["episode_length"])
        self.assertTrue(np.array_equal(first["returns"], second["returns"]))
        self.assertEqual(len(source.replay), size_before)
        for index in (0, 1, 2):
            self.assertEqual(float(first["returns"][index]), 0.0)
        for key, value in actor_before.items():
            self.assertTrue(torch.equal(value, source.actor.state_dict()[key]))


if __name__ == "__main__":
    unittest.main()
