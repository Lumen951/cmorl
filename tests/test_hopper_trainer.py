"""Tests for the SPEC-025 Hopper continuous-control trainer candidate."""

from __future__ import annotations

from pathlib import Path
import tempfile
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


class StabilityOptionTests(unittest.TestCase):
    def test_soft_update_mode_actor_update_matches_actor_cadence(self):
        for mode in ("every_step", "actor_update"):
            config = _small_config(
                warmup_steps=4,
                batch_size=4,
                reward_batch_size=4,
                hidden_dim=8,
                actor_delay=3,
                soft_update_mode=mode,
            )
            trainer = HopperTrainer(config)
            calls = {"count": 0}
            original = trainer.soft_update

            def counting():
                calls["count"] += 1
                return original()

            trainer.soft_update = counting  # type: ignore[method-assign]
            stats = trainer.learn(9, 0, (0, 3), log_every=100)
            expected = stats.actor_updates if mode == "actor_update" else stats.critic_updates
            self.assertEqual(calls["count"], expected, msg=mode)
            self.assertGreater(expected, 0)

    def test_soft_update_mode_rejects_unknown_value(self):
        with self.assertRaises(ValueError):
            HopperTrainer(_small_config(soft_update_mode="sometimes"))

    def test_preference_augment_adds_copies_per_transition(self):
        config = _small_config(warmup_steps=100, batch_size=8, reward_batch_size=8, hidden_dim=8, preference_augment=2)
        trainer = HopperTrainer(config)
        trainer.learn(6, 0, (0, 3), log_every=100)
        self.assertEqual(len(trainer.replay), 6 * (1 + 2))

    def test_xavier_init_zeroes_linear_biases(self):
        trainer = HopperTrainer(_small_config(xavier_init=True, hidden_dim=16))
        for module in list(trainer.actor.modules()) + list(trainer.q1.modules()):
            if isinstance(module, torch.nn.Linear) and module.bias is not None:
                self.assertTrue(torch.all(module.bias == 0))

    def test_scaled_exploration_noise_uses_action_high(self):
        trainer = HopperTrainer(
            _small_config(warmup_steps=0, scale_exploration_noise=True, hidden_dim=16)
        )
        trainer.set_stage(0, (0, 3))
        obs = np.zeros(trainer.observation_dim, dtype=np.float32)
        preference = trainer.sample_preference()
        with torch.no_grad():
            base = trainer.actor(
                torch.as_tensor(obs).unsqueeze(0),
                torch.as_tensor(preference).unsqueeze(0),
            ).squeeze(0).numpy()
        samples = np.stack([trainer.act(obs, preference, explore=True) for _ in range(400)])
        tolerance = np.abs(trainer.env.action_high) * 0.01 + 0.05
        self.assertTrue(
            np.all(np.abs(samples.std(axis=0) - 0.1 * np.abs(trainer.env.action_high)) < tolerance)
        )
        self.assertTrue(np.all(np.isfinite(base)))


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

    def test_evaluate_reports_only_visible_objectives(self):
        trainer = HopperTrainer(_small_config())
        trainer.set_stage(0, (0, 3))
        preference = trainer.sample_preference()
        result = trainer.evaluate(preference, episodes=1)
        self.assertEqual(result["returns"].shape, (5,))
        self.assertGreater(result["episode_length"], 0.0)
        for index in (1, 2, 4):
            self.assertEqual(float(result["returns"][index]), 0.0)

    def test_truncated_episodes_reset_without_terminating(self):
        config = _small_config(warmup_steps=100, batch_size=4, reward_batch_size=4, hidden_dim=8)
        trainer = HopperTrainer(config)
        trainer.env.max_episode_steps = 2
        stats = trainer.learn(8, 0, (0, 3), log_every=100)
        self.assertEqual(stats.env_steps, 8)
        self.assertGreaterEqual(stats.episodes, 3)
        # truncation must not be stored as a terminal bootstrap flag
        self.assertFalse(bool(trainer.replay.done.any()))


class SnapshotTests(unittest.TestCase):
    def _trained(self, **overrides):
        config = _small_config(warmup_steps=4, batch_size=4, reward_batch_size=4, hidden_dim=8, **overrides)
        trainer = HopperTrainer(config)
        trainer.learn(16, 0, (0, 3), log_every=100)
        return trainer, config

    def test_snapshot_roundtrip_restores_models_optimizers_and_rng(self):
        trainer, config = self._trained(
            preference_augment=1, soft_update_mode="actor_update"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = trainer.save_snapshot(Path(directory) / "snapshot.pt")
            restored = HopperTrainer.from_snapshot(path)
        self.assertEqual(restored.config, config)
        for left, right in (
            (trainer.actor, restored.actor),
            (trainer.actor_target, restored.actor_target),
            (trainer.q1, restored.q1),
            (trainer.q2, restored.q2),
            (trainer.q1_target, restored.q1_target),
            (trainer.q2_target, restored.q2_target),
            (trainer.reward_model, restored.reward_model),
        ):
            for key, value in left.state_dict().items():
                self.assertTrue(torch.equal(value, right.state_dict()[key]))
        for name in ("actor_optimizer", "critic_optimizer", "reward_optimizer"):
            left = getattr(trainer, name).state_dict()
            right = getattr(restored, name).state_dict()
            self.assertEqual(left["param_groups"], right["param_groups"])
            for key, value in left["state"].items():
                for item, item_value in value.items():
                    if torch.is_tensor(item_value):
                        self.assertTrue(torch.equal(item_value, right["state"][key][item]))
                    else:
                        self.assertEqual(item_value, right["state"][key][item])
        self.assertEqual(restored.stage_index, 0)
        self.assertEqual(restored.visible_objectives, (0, 3))
        self.assertEqual(restored.encountered, {0, 3})
        self.assertEqual(restored.stats, trainer.stats)
        self.assertEqual(restored.exploration_rng.bit_generator.state, trainer.exploration_rng.bit_generator.state)
        self.assertEqual(restored.preference_rng.bit_generator.state, trainer.preference_rng.bit_generator.state)
        self.assertEqual(restored.replay_rng.bit_generator.state, trainer.replay_rng.bit_generator.state)
        self.assertEqual(restored.augment_rng.bit_generator.state, trainer.augment_rng.bit_generator.state)
        self.assertTrue(torch.equal(restored.noise_generator.get_state(), trainer.noise_generator.get_state()))
        self.assertEqual(restored.env.get_rng_state(), trainer.env.get_rng_state())
        self.assertEqual(len(restored.replay), 0)
        self.assertIsNone(restored._last_observation)

    def test_two_restores_follow_identical_continuation(self):
        trainer, _ = self._trained(soft_update_mode="actor_update")
        with tempfile.TemporaryDirectory() as directory:
            path = trainer.save_snapshot(Path(directory) / "snapshot.pt")
            first = HopperTrainer.from_snapshot(path)
            second = HopperTrainer.from_snapshot(path)
        first.learn(24, 0, (0, 3), log_every=100)
        second.learn(24, 0, (0, 3), log_every=100)
        self.assertEqual(first.stats, second.stats)
        for key, value in first.actor.state_dict().items():
            self.assertTrue(torch.equal(value, second.actor.state_dict()[key]))
        for key, value in first.q1.state_dict().items():
            self.assertTrue(torch.equal(value, second.q1.state_dict()[key]))

    def test_snapshot_after_stage_switch_keeps_frozen_reward_encoder(self):
        trainer, _ = self._trained()
        trainer.learn(32, 1, (3, 4), log_every=100)
        with tempfile.TemporaryDirectory() as directory:
            path = trainer.save_snapshot(Path(directory) / "snapshot.pt")
            restored = HopperTrainer.from_snapshot(path)
        self.assertEqual(restored.stage_index, 1)
        self.assertEqual(restored.visible_objectives, (3, 4))
        self.assertEqual(restored.encountered, {0, 3, 4})
        self.assertTrue(any(not p.requires_grad for p in restored.reward_model.parameters()))
        optimizer_params = sum(
            p.numel() for group in restored.reward_optimizer.param_groups for p in group["params"]
        )
        trainable_params = sum(
            p.numel() for p in restored.reward_model.parameters() if p.requires_grad
        )
        self.assertEqual(optimizer_params, trainable_params)
        self.assertEqual(restored.stats, trainer.stats)

    def test_snapshot_config_mismatch_is_rejected(self):
        trainer, _ = self._trained()
        state = trainer.snapshot_state()
        other = HopperTrainer(_small_config(hidden_dim=32))
        with self.assertRaises(ValueError):
            other.load_snapshot_state(state)
        broken = dict(state, format="unknown")
        with self.assertRaises(ValueError):
            trainer.load_snapshot_state(broken)


class MultiStageLearnTests(unittest.TestCase):
    def test_stage_switch_resets_episode_and_replay_and_extends_preferences(self):
        config = _small_config(warmup_steps=100, batch_size=4, reward_batch_size=4, hidden_dim=8)
        trainer = HopperTrainer(config)
        trainer.learn(10, 0, (0, 3), log_every=100)
        self.assertFalse(trainer.env._done)
        self.assertEqual(set(np.flatnonzero(trainer._last_preference)), {0, 3})
        trainer.learn(20, 1, (3, 4), log_every=100)
        self.assertEqual(trainer.stats.env_steps, 20)
        self.assertEqual(len(trainer.replay), 10)
        self.assertLessEqual(trainer.env._step_count, 10)
        encountered = set(np.flatnonzero(trainer.encountered_mask))
        self.assertEqual(encountered, {0, 3, 4})
        self.assertTrue(set(np.flatnonzero(trainer._last_preference)) <= {0, 3, 4})
        self.assertEqual(set(np.flatnonzero(trainer.visible_mask)), {3, 4})


if __name__ == "__main__":
    unittest.main()
