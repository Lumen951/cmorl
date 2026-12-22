"""Tests for the SPEC-025 Hopper continuous-control trainer candidate."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from cmorl.hopper_trainer import (
    HopperReplay,
    HopperTrainer,
    HopperTrainerConfig,
    resolve_stage,
)
from cmorl.mo_hopper import OBJECTIVES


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


def _fill_replay(trainer: HopperTrainer, count: int, visible=(0, 3), seed=0) -> None:
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(OBJECTIVES), dtype=bool)
    mask[list(visible)] = True
    for _ in range(count):
        obs = rng.normal(size=trainer.observation_dim).astype(np.float32)
        action = rng.uniform(trainer.env.action_low, trainer.env.action_high).astype(np.float32)
        next_obs = rng.normal(size=trainer.observation_dim).astype(np.float32)
        rewards = rng.normal(size=trainer.num_objectives).astype(np.float32) * mask
        preference = mask.astype(np.float32) * 0.5
        trainer.replay.add(obs, action, rewards, mask, next_obs, False, preference)


class ResolveStageTests(unittest.TestCase):
    def test_stage_names_and_indices(self):
        self.assertEqual(resolve_stage("forward_energy"), (0, 3))
        self.assertEqual(resolve_stage("energy_low"), (3, 4))
        self.assertEqual(resolve_stage("forward,energy"), (0, 3))
        self.assertEqual(resolve_stage("0,3"), (0, 3))
        with self.assertRaises(ValueError):
            resolve_stage("not_a_stage")


class ReplayTests(unittest.TestCase):
    def test_add_sample_and_clear(self):
        replay = HopperReplay(capacity=4, obs_dim=3, action_dim=2, preference_dim=1, num_objectives=2)
        for index in range(4):
            replay.add(
                np.full(3, index, dtype=np.float32),
                np.zeros(2, dtype=np.float32),
                np.zeros(2, dtype=np.float32),
                np.array([True, False]),
                np.full(3, index, dtype=np.float32),
                False,
                np.zeros(1, dtype=np.float32),
            )
        self.assertEqual(len(replay), 4)
        batch = replay.sample(4, np.random.default_rng(0))
        self.assertEqual(tuple(batch["obs"].shape), (4, 3))
        self.assertEqual(tuple(batch["rewards"].shape), (4, 2))
        replay.add(
            np.full(3, 9, dtype=np.float32),
            np.zeros(2, dtype=np.float32),
            np.zeros(2, dtype=np.float32),
            np.array([True, False]),
            np.full(3, 9, dtype=np.float32),
            True,
            np.zeros(1, dtype=np.float32),
        )
        self.assertEqual(len(replay), 4)  # capacity cap, oldest slot overwritten
        replay.clear()
        self.assertEqual(len(replay), 0)


class StageTests(unittest.TestCase):
    def test_stage_switch_clears_replay_and_freezes_reward_heads(self):
        trainer = HopperTrainer(_small_config())
        trainer.set_stage(0, (0, 3))
        self.assertEqual(trainer.encountered, {0, 3})
        self.assertTrue(np.array_equal(trainer.visible_mask, np.array([1, 0, 0, 1, 0], dtype=bool)))
        self.assertTrue(all(p.requires_grad for p in trainer.reward_model.parameters()))
        _fill_replay(trainer, 4, visible=(0, 3))
        self.assertEqual(len(trainer.replay), 4)

        trainer.set_stage(1, (3, 4))
        self.assertEqual(len(trainer.replay), 0)
        self.assertEqual(trainer.encountered, {0, 3, 4})
        self.assertTrue(np.array_equal(trainer.encountered_mask, np.array([1, 0, 0, 1, 1], dtype=bool)))
        for parameter in trainer.reward_model.encoder.parameters():
            self.assertFalse(parameter.requires_grad)
        for parameter in trainer.reward_model.state_head.parameters():
            self.assertFalse(parameter.requires_grad)
        for index in (3, 4):
            for parameter in trainer.reward_model.reward_heads[index].parameters():
                self.assertTrue(parameter.requires_grad)
        for index in (0, 1, 2):
            for parameter in trainer.reward_model.reward_heads[index].parameters():
                self.assertFalse(parameter.requires_grad)

    def test_preference_only_over_encountered_objectives(self):
        trainer = HopperTrainer(_small_config())
        trainer.set_stage(0, (0, 3))
        preference = trainer.sample_preference()
        self.assertAlmostEqual(float(preference.sum()), 1.0, places=5)
        self.assertEqual(float(preference[1]), 0.0)
        self.assertEqual(float(preference[2]), 0.0)
        self.assertEqual(float(preference[4]), 0.0)
        self.assertGreater(float(preference[0]), 0.0)
        self.assertGreater(float(preference[3]), 0.0)

        trainer.set_stage(1, (3, 4))
        preference = trainer.sample_preference()
        self.assertAlmostEqual(float(preference.sum()), 1.0, places=5)
        self.assertEqual(float(preference[1]), 0.0)
        self.assertEqual(float(preference[2]), 0.0)
        self.assertGreater(float(preference[4]), 0.0)


class RewardCompletionTests(unittest.TestCase):
    def test_visible_true_old_predicted_future_zero(self):
        trainer = HopperTrainer(_small_config())
        trainer.set_stage(0, (0, 3))
        _fill_replay(trainer, 8, visible=(0, 3), seed=1)
        batch = trainer.replay.sample(8, np.random.default_rng(3))
        completed = trainer.complete_rewards(batch)
        torch.testing.assert_close(completed[:, [0, 3]], batch["rewards"][:, [0, 3]])
        for index in (1, 2, 4):
            self.assertTrue(torch.all(completed[:, index] == 0.0))

        trainer.set_stage(1, (3, 4))
        _fill_replay(trainer, 8, visible=(3, 4), seed=2)
        batch = trainer.replay.sample(8, np.random.default_rng(4))
        with torch.no_grad():
            _, predicted = trainer.reward_model(batch["obs"], batch["action"])
        completed = trainer.complete_rewards(batch)
        torch.testing.assert_close(completed[:, [3, 4]], batch["rewards"][:, [3, 4]])
        torch.testing.assert_close(completed[:, 0], predicted[:, 0])
        for index in (1, 2):
            self.assertTrue(torch.all(completed[:, index] == 0.0))


class UpdateTests(unittest.TestCase):
    def test_updates_are_finite_and_move_parameters(self):
        trainer = HopperTrainer(_small_config())
        trainer.set_stage(0, (0, 3))
        _fill_replay(trainer, 16, visible=(0, 3), seed=5)
        before = trainer.actor.net[0].weight.detach().clone()
        critic_loss = trainer.update_critic()
        actor_loss = trainer.update_actor()
        reward_loss = trainer.update_reward_model()
        trainer.soft_update()
        for value in (critic_loss, actor_loss, reward_loss):
            self.assertTrue(np.isfinite(value))
        self.assertEqual(trainer.stats.critic_updates, 1)
        self.assertEqual(trainer.stats.actor_updates, 1)
        self.assertEqual(trainer.stats.reward_updates, 1)
        self.assertFalse(torch.equal(before, trainer.actor.net[0].weight.detach()))
        for parameter in list(trainer.q1.parameters()) + list(trainer.q2.parameters()):
            self.assertTrue(torch.all(torch.isfinite(parameter)))

    def test_frozen_encoder_does_not_move_in_later_stage(self):
        trainer = HopperTrainer(_small_config())
        trainer.set_stage(0, (0, 3))
        _fill_replay(trainer, 16, visible=(0, 3), seed=5)
        trainer.update_reward_model()
        trainer.set_stage(1, (3, 4))
        encoder_before = trainer.reward_model.encoder[0].weight.detach().clone()
        _fill_replay(trainer, 16, visible=(3, 4), seed=6)
        trainer.update_reward_model()
        self.assertTrue(torch.equal(encoder_before, trainer.reward_model.encoder[0].weight.detach()))


class LearnLoopTests(unittest.TestCase):
    def test_learn_runs_environment_and_optimizer_updates(self):
        config = _small_config(warmup_steps=4, batch_size=4, reward_batch_size=4, hidden_dim=8)
        trainer = HopperTrainer(config)
        logged = []
        stats = trainer.learn(12, 0, (0, 3), log_every=4, on_log=lambda _trainer, values: logged.append(values))
        self.assertEqual(stats.env_steps, 12)
        self.assertGreater(stats.critic_updates, 0)
        self.assertGreater(stats.actor_updates, 0)
        self.assertGreater(stats.reward_updates, 0)
        self.assertEqual(stats.critic_updates % config.actor_delay, 0)
        self.assertEqual(stats.actor_updates, stats.critic_updates // config.actor_delay)
        self.assertTrue(np.isfinite(stats.critic_loss))
        self.assertTrue(np.isfinite(stats.actor_loss))
        self.assertTrue(np.isfinite(stats.reward_loss))
        self.assertTrue(logged)
        self.assertEqual(logged[-1]["env_steps"], 12)

    def test_truncated_episodes_reset_without_terminating(self):
        config = _small_config(warmup_steps=100, batch_size=4, reward_batch_size=4, hidden_dim=8)
        trainer = HopperTrainer(config)
        trainer.env.max_episode_steps = 2
        stats = trainer.learn(8, 0, (0, 3), log_every=100)
        self.assertEqual(stats.env_steps, 8)
        self.assertGreaterEqual(stats.episodes, 3)
        # truncation must not be stored as a terminal bootstrap flag
        self.assertFalse(bool(trainer.replay.done.any()))


if __name__ == "__main__":
    unittest.main()
