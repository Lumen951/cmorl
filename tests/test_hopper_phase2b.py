"""Tests for SPEC-027 Phase 2B rewards, jump events, trainer and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cmorl.hopper_phase2b import (
    Phase2BTrainer,
    Phase2BTrainerConfig,
    evaluate_request,
    load_actor_from_snapshot,
    summarize_episodes,
)
from cmorl.mo_hopper import MOHopperEnv
from cmorl.mo_hopper_v2 import (
    MOHopperV2Env,
    REWARD_VERSION,
    RewardV2Config,
    SHARED_TASKS,
    TARGET_SPEED,
    TASK_OBJECTIVES,
    V2_OBJECTIVES,
    task_preference,
    task_visible_mask,
)


def _tiny_config(**overrides) -> Phase2BTrainerConfig:
    values = dict(
        seed=202,
        task="A",
        hidden_dim=8,
        layers=2,
        batch_size=4,
        replay_capacity=64,
        warmup_steps=4,
        actor_delay=2,
    )
    values.update(overrides)
    return Phase2BTrainerConfig(**values)


class EnvDynamicsAndRewardTests(unittest.TestCase):
    def test_versioned_slots_and_task_requests(self):
        self.assertEqual(REWARD_VERSION, "cmorl-mo-hopper-phase2b-v6")
        self.assertEqual(V2_OBJECTIVES, ("track_slow", "track_fast", "energy", "low", "jump"))
        self.assertEqual(SHARED_TASKS, ("A", "B", "C"))
        self.assertEqual(TARGET_SPEED, {"A": 1.0, "B": 2.0, "C": 1.0})
        np.testing.assert_allclose(task_preference("A"), [0.5, 0.0, 0.5, 0.0, 0.0])
        np.testing.assert_allclose(task_preference("B"), [0.0, 0.5, 0.5, 0.0, 0.0])
        np.testing.assert_allclose(task_preference("C"), [0.5, 0.0, 0.0, 0.5, 0.0])
        np.testing.assert_allclose(task_preference("J"), [0.0, 0.0, 0.5, 0.0, 0.5])
        np.testing.assert_array_equal(task_visible_mask(("A", "B", "C")), [1, 1, 1, 1, 0])
        np.testing.assert_array_equal(task_visible_mask(("J",)), [0, 0, 1, 0, 1])
        self.assertEqual(set(TASK_OBJECTIVES), {"A", "B", "C", "J"})
        self.assertAlmostEqual(float(task_preference("A").sum()), 1.0)

    def test_dynamics_match_legacy_environment(self):
        legacy = MOHopperEnv(seed=10100)
        versioned = MOHopperV2Env(seed=10100, reward=RewardV2Config())
        np.testing.assert_array_equal(legacy.reset(), versioned.reset())
        rng = np.random.default_rng(10100)
        for _ in range(120):
            action = rng.uniform(legacy.action_low, legacy.action_high)
            old = legacy.step(action)
            new = versioned.step(action)
            np.testing.assert_array_equal(old[0], new[0])
            self.assertEqual(old[2:4], new[2:4])
            if old[2] or old[3]:
                break
        self.assertTrue(versioned._has_ground_contact() or versioned._done)

    def test_legacy_rewards_are_untouched(self):
        a = MOHopperEnv(seed=7)
        b = MOHopperV2Env(seed=7, reward=RewardV2Config())
        a.reset()
        b.reset()
        action = np.array([0.2, -0.1, 0.3], dtype=np.float32)
        old = a.step(action)
        new = b.step(action)
        self.assertNotAlmostEqual(float(old[1][0]), float(new[1][0]))
        np.testing.assert_array_equal(old[0], new[0])

    def test_reward_v2_formulas(self):
        reward = RewardV2Config()
        env = MOHopperV2Env(seed=0, reward=reward)
        env.reset()
        action = np.array([0.7, -0.3, 1.1], dtype=np.float32)
        _, values, _, _, info = env.step(action)
        speed = info["speed"]
        height = info["height"]
        action_sq = float(np.square(action).sum())
        expected = np.array(
            [
                1.0 - abs(speed - 1.0),
                1.0 - abs(speed - 2.0),
                1.0 - 0.05 * action_sq,
                1.0 - reward.low_gain * (height - reward.low_target_height) ** 2,
                0.0,
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(values, expected, rtol=1e-5, atol=1e-5)
        self.assertGreaterEqual(float(values[2]), -0.2)

    def test_action_is_clipped_before_reward(self):
        reward = RewardV2Config()
        env = MOHopperV2Env(seed=1, reward=reward)
        env.reset()
        _, values, _, _, info = env.step(np.array([100.0, -100.0, 100.0], dtype=np.float32))
        clipped = np.array([2.0, -2.0, 4.0], dtype=np.float32)
        self.assertAlmostEqual(info["action_sq"], float(np.square(clipped).sum()), places=5)
        self.assertAlmostEqual(float(values[2]), 1.0 - 0.05 * info["action_sq"], places=5)


class JumpStateMachineTests(unittest.TestCase):
    def setUp(self):
        self.reward = RewardV2Config()
        self.env = MOHopperV2Env(seed=0, reward=self.reward)
        self.env._reset_jump_state()

    def _ground(self, start: int, height: float = 1.2, count: int = 3) -> int:
        step = start
        for _ in range(count):
            self.env._update_jump_state(
                torso_height=height, healthy=True, contact=True, substep=step
            )
            step += 1
        return step

    def test_airborne_before_first_stable_contact_is_ignored(self):
        step = 0
        for _ in range(40):
            self.env._update_jump_state(
                torso_height=1.25, healthy=True, contact=False, substep=step
            )
            step += 1
        step = self._ground(step)
        self.env._update_jump_state(torso_height=1.21, healthy=True, contact=False, substep=step)
        self.assertEqual(self.env.jump_events, [])
        self.assertEqual(self.env.jump_failures["insufficient_rise"], 0)

    def test_complete_jump_requires_air_time_rise_landing_and_health_hold(self):
        step = self._ground(0, height=1.20)
        for index in range(self.reward.jump_airborne_substeps):
            self.env._update_jump_state(
                torso_height=1.20 + 0.07 * (index + 1) / self.reward.jump_airborne_substeps,
                healthy=True,
                contact=False,
                substep=step,
            )
            step += 1
        self.assertTrue(self.env._takeoff_active)
        self.assertEqual(self.env.jump_events, [])
        self.env._update_jump_state(torso_height=1.27, healthy=True, contact=True, substep=step)
        step += 1
        self.assertTrue(self.env._landing_pending)
        for _ in range(self.reward.jump_landing_health_substeps - 1):
            self.env._update_jump_state(torso_height=1.20, healthy=True, contact=True, substep=step)
            step += 1
        self.assertEqual(len(self.env.jump_events), 1)
        event = self.env.jump_events[0]
        self.assertGreaterEqual(event["rise"], 0.05)
        self.assertGreaterEqual((event["landed_substep"] - event["takeoff_substep"]) * 0.002, 0.05)
        self.assertEqual(event["landing_hold_substeps"], 100)
        self.assertAlmostEqual(event["landing_hold_time"], 0.2, places=6)
        self.assertEqual(event["completed_substep"] - event["landed_substep"] + 1, 100)
        self.assertGreaterEqual((event["landed_time"] - event["takeoff_time"]), 0.05)

    def test_rebound_and_next_jump_cannot_reuse_an_old_peak(self):
        for hold in (1, 100):
            with self.subTest(hold=hold):
                self.env._reset_jump_state()
                step = self._ground(0)
                for height, duration in ((1.30, hold), (1.21, 100)):
                    for _ in range(25):
                        self.env._update_jump_state(
                            torso_height=height, healthy=True, contact=False, substep=step
                        )
                        step += 1
                    step = self._ground(step, count=duration)
                self.assertEqual(len(self.env.jump_events), int(hold == 100))
                self.assertEqual(self.env.jump_failures['insufficient_rise'], 1)

    def test_jump_rewards_are_one_time_and_landing_hold_based(self):
        step = self._ground(0, height=1.20)
        self.env._update_jump_state(torso_height=1.23, healthy=True, contact=False, substep=step)
        self.assertEqual(self.env._new_jump_dense, 0.0)
        for _ in range(self.reward.jump_airborne_substeps - 1):
            step += 1
            self.env._update_jump_state(
                torso_height=1.23, healthy=True, contact=False, substep=step
            )
        self.assertAlmostEqual(self.env._new_jump_dense, self.reward.jump_takeoff_reward)
        extra_step = step + 1
        self.env._update_jump_state(torso_height=1.23, healthy=True, contact=False, substep=extra_step)
        self.assertAlmostEqual(self.env._new_jump_dense, self.reward.jump_takeoff_reward)
        self.env._update_jump_state(torso_height=1.26, healthy=True, contact=False, substep=extra_step + 1)
        self.assertAlmostEqual(
            self.env._new_jump_dense,
            self.reward.jump_takeoff_reward + self.reward.jump_rise_reward,
        )
        for _ in range(30):
            extra_step += 1
            self.env._update_jump_state(
                torso_height=1.26, healthy=True, contact=False, substep=extra_step
            )
        self.assertAlmostEqual(
            self.env._new_jump_dense,
            self.reward.jump_takeoff_reward + self.reward.jump_rise_reward,
        )
        before_landing = self.env._new_jump_dense
        landing_step = extra_step + 1
        self.env._update_jump_state(torso_height=1.26, healthy=True, contact=True, substep=landing_step)
        self.assertEqual(self.env._new_jump_landings, 1)
        self.assertAlmostEqual(
            self.env._new_jump_dense - before_landing,
            self.reward.jump_landing_reward + self.reward.jump_landing_hold_substep_reward,
            places=6,
        )
        for _ in range(self.reward.jump_landing_health_substeps - 2):
            landing_step += 1
            self.env._update_jump_state(
                torso_height=1.20, healthy=True, contact=True, substep=landing_step
            )
        self.assertEqual(self.env.jump_events, [])
        landing_step += 1
        self.env._update_jump_state(torso_height=1.20, healthy=True, contact=True, substep=landing_step)
        self.assertEqual(len(self.env.jump_events), 1)
        self.assertEqual(self.env._new_jump_events, 1)
        expected_dense = (
            self.reward.jump_takeoff_reward
            + self.reward.jump_rise_reward
            + self.reward.jump_landing_reward
            + self.reward.jump_landing_hold_substep_reward
            * self.reward.jump_landing_health_substeps
        )
        self.assertAlmostEqual(self.env._new_jump_dense, expected_dense, places=6)

    def test_insufficient_rise_and_unstable_landing_are_failures(self):
        step = self._ground(0, height=1.20)
        for _ in range(self.reward.jump_airborne_substeps):
            self.env._update_jump_state(torso_height=1.24, healthy=True, contact=False, substep=step)
            step += 1
        self.env._update_jump_state(torso_height=1.24, healthy=True, contact=True, substep=step)
        self.assertEqual(self.env.jump_events, [])
        self.assertEqual(self.env.jump_failures["insufficient_rise"], 1)

        self.env._reset_jump_state()
        step = self._ground(0, height=1.20)
        for _ in range(self.reward.jump_airborne_substeps):
            self.env._update_jump_state(torso_height=1.27, healthy=True, contact=False, substep=step)
            step += 1
        self.env._update_jump_state(torso_height=1.27, healthy=True, contact=True, substep=step)
        self.assertTrue(self.env._landing_pending)
        self.env._update_jump_state(torso_height=1.27, healthy=True, contact=False, substep=step + 1)
        self.assertEqual(self.env.jump_events, [])
        self.assertEqual(self.env.jump_failures["unstable_landing"], 1)

    def test_unhealthy_or_short_landing_does_not_count(self):
        self.reward = RewardV2Config(jump_landing_health_substeps=20)
        self.env = MOHopperV2Env(seed=0, reward=self.reward)
        self.env._reset_jump_state()
        step = 0
        for _ in range(3):
            self.env._update_jump_state(torso_height=1.2, healthy=True, contact=True, substep=step)
            step += 1
        for _ in range(25):
            self.env._update_jump_state(torso_height=1.27, healthy=True, contact=False, substep=step)
            step += 1
        self.env._update_jump_state(torso_height=1.27, healthy=True, contact=True, substep=step)
        self.env._update_jump_state(torso_height=1.27, healthy=False, contact=True, substep=step + 1)
        self.assertEqual(self.env.jump_events, [])
        self.assertEqual(self.env.jump_failures["unhealthy"], 1)


class TrainerTests(unittest.TestCase):
    def test_terminal_log_is_emitted_once(self):
        for budget in (10, 11):
            logged = []
            trainer = Phase2BTrainer(Phase2BTrainerConfig(replay_capacity=512), RewardV2Config())
            trainer.learn(budget, log_every=5, on_log=lambda _, row: logged.append(row['env_steps']))
            self.assertEqual(logged, [5, 10] if budget == 10 else [5, 10, 11])

    def test_shared_trainer_counts_and_preference_balance(self):
        torch.set_num_threads(1)
        trainer = Phase2BTrainer(_tiny_config(task="shared", replay_capacity=256), RewardV2Config())
        np.testing.assert_array_equal(trainer.visible_mask, [1, 1, 1, 1, 0])
        logs = []
        stats = trainer.learn(40, log_every=10, on_log=lambda active, values: logs.append(values))
        self.assertEqual(stats.env_steps, 40)
        self.assertGreater(stats.critic_updates, 0)
        self.assertEqual(stats.actor_updates, stats.critic_updates // 2)
        self.assertGreaterEqual(len(trainer.replay), 40)
        for column in (0, 1, 2, 3):
            self.assertTrue(bool((trainer.replay.rewards[:, column] != 0).any()))
        self.assertTrue(bool((trainer.replay.rewards[:, 4] == 0).all()))
        self.assertEqual(logs[-1]["env_steps"], 40)
        self.assertIn("critic_q_abs", logs[-1])
        self.assertIn("jump_events_seen", logs[-1])
        self.assertIn("behavior_fraction_A", logs[-1])
        preferences = trainer._sample_training_preferences(300, np.random.default_rng(1))
        allowed = np.stack([task_preference(task) for task in SHARED_TASKS])
        for row in preferences.numpy():
            self.assertTrue(any(np.allclose(row, candidate) for candidate in allowed))
        counts = [
            sum(np.allclose(row, candidate) for row in preferences.numpy()) for candidate in allowed
        ]
        self.assertTrue(all(count > 40 for count in counts))

    def test_expert_masks_non_visible_objectives_and_jump(self):
        for task in ("A", "B", "C", "J"):
            trainer = Phase2BTrainer(_tiny_config(task=task, replay_capacity=128), RewardV2Config())
            expected = task_visible_mask((task,))
            np.testing.assert_array_equal(trainer.visible_mask, expected)
            trainer.learn(20, log_every=10)
            stored = trainer.replay.rewards[:trainer.replay.size]
            hidden = ~expected
            if hidden.any():
                self.assertTrue(bool((stored[:, hidden] == 0).all()), msg=task)
            for parameter in list(trainer.actor.parameters()) + list(trainer.q1.parameters()):
                self.assertTrue(bool(torch.all(torch.isfinite(parameter))), msg=task)

    def test_actor_updates_can_be_disabled_by_delay_and_soft_updates(self):
        trainer = Phase2BTrainer(
            _tiny_config(task="A", warmup_steps=4, batch_size=4, replay_capacity=64),
            RewardV2Config(),
        )
        calls = {"count": 0}
        original = trainer.soft_update

        def counting():
            calls["count"] += 1
            return original()

        trainer.soft_update = counting  # type: ignore[method-assign]
        stats = trainer.learn(20, log_every=100)
        self.assertEqual(calls["count"], stats.critic_updates)
        self.assertEqual(stats.actor_updates, stats.critic_updates // 2)

    def test_snapshot_contains_actor_optimizers_and_restores_actor(self):
        torch.set_num_threads(1)
        trainer = Phase2BTrainer(_tiny_config(task="shared"), RewardV2Config())
        trainer.learn(12, log_every=100)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "final.pt"
            trainer.save_snapshot(path)
            actor, payload = load_actor_from_snapshot(path)
        obs = np.zeros((1, 11), dtype=np.float32)
        pref = torch.as_tensor(task_preference("B")).unsqueeze(0)
        with torch.no_grad():
            np.testing.assert_allclose(
                trainer.actor(torch.as_tensor(obs), pref).numpy(),
                actor(torch.as_tensor(obs), pref).numpy(),
                atol=1e-6,
            )
        self.assertIn("critic", payload["optimizers"])
        self.assertEqual(payload["reward_config"]["version"], REWARD_VERSION)

    def test_fixed_panel_evaluation_is_deterministic_and_summary(self):
        torch.set_num_threads(1)
        trainer = Phase2BTrainer(_tiny_config(task="A"), RewardV2Config())
        rows1 = evaluate_request(trainer.actor, "A", (10000, 10001), RewardV2Config())
        rows2 = evaluate_request(trainer.actor, "A", (10000, 10001), RewardV2Config())
        self.assertEqual(rows1, rows2)
        self.assertEqual(len(rows1), 2)
        first = rows1[0]
        self.assertEqual(first["reset_seed"], 10000)
        self.assertEqual(first["task"], "A")
        self.assertEqual(first["target_speed_mps"], 1.0)
        self.assertEqual(first["target_distance_m"], 5.0)
        self.assertIn(first["termination_cause"], ("time_limit", "height", "angle", "height+angle"))
        summary = summarize_episodes(rows1, "A")
        self.assertEqual(summary["episodes"], 2)
        self.assertIn("success_count", summary)
        self.assertIn("termination_causes", summary)
        self.assertEqual(json.loads(first["jump_events_json"]), [])
        zero = evaluate_request(None, "J", (10000,), RewardV2Config(), policy_label="zero")
        self.assertFalse(zero[0]["base_success"])
        self.assertEqual(zero[0]["jump_events"], 0)


if __name__ == "__main__":
    unittest.main()