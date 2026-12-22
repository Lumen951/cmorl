import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from cmorl.hopper_policy import PreferenceActor, load_live_actor, save_live_actor
from cmorl.mo_hopper import (
    CORE3_STAGES,
    MOHopperEnv,
    OBJECTIVES,
    PILOT_HISTORY_STAGES,
    mask_rewards,
    preference_vector,
)


class MOHopperEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.env = MOHopperEnv(seed=0)

    def test_reset_observation_and_reward_shapes(self):
        obs = self.env.reset()
        self.assertEqual(obs.shape, (11,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertEqual(self.env.obs_dim, 11)
        self.assertEqual(self.env.action_dim, 3)
        self.assertEqual(OBJECTIVES, ("forward", "jump", "backward", "energy", "low"))
        self.assertAlmostEqual(float(self.env._qpos0[1]), 1.25, places=6)
        self.assertLessEqual(abs(float(self.env.data.qpos[1]) - 1.25), 0.005 + 1e-6)

    def test_step_returns_five_rewards_and_health_flags(self):
        self.env.reset()
        obs, rewards, terminated, truncated, info = self.env.step(np.zeros(3, dtype=np.float32))
        self.assertEqual(obs.shape, (11,))
        self.assertEqual(rewards.shape, (5,))
        self.assertEqual(rewards.dtype, np.float32)
        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)
        self.assertIn("height", info)

    def test_same_seed_and_actions_reproduce(self):
        env_a = MOHopperEnv(seed=7)
        env_b = MOHopperEnv(seed=7)
        obs_a = env_a.reset()
        obs_b = env_b.reset()
        np.testing.assert_array_equal(obs_a, obs_b)
        actions = [np.array([0.1, -0.2, 0.3])] * 3
        for action in actions:
            result_a = env_a.step(action)
            result_b = env_b.step(action)
            np.testing.assert_array_equal(result_a[0], result_b[0])
            np.testing.assert_array_equal(result_a[1], result_b[1])
            self.assertEqual(result_a[2:4], result_b[2:4])

    def test_rewards_match_core3_formulas(self):
        env = self.env
        env.reset()
        action = np.array([0.5, -0.25, 1.0], dtype=np.float32)
        qpos_before = float(env.data.qpos[0])
        pos_before = env.data.xpos[env._torso_id].copy()
        init_z = float(env._init_pos[2])

        _, rewards, _, _, _ = env.step(action)

        action_sq = float(np.square(action).sum())
        bonus = 1.0 - 2e-4 * action_sq
        new_pos = env.data.xpos[env._torso_id]
        expected_forward = 1.5 * (float(env.data.qpos[0]) - qpos_before) / env.dt + bonus
        expected_jump = 12.0 * (float(env.data.qpos[1]) - 1.25) + bonus
        expected_backward = -(float(new_pos[0]) - float(pos_before[0])) * 40.0
        expected_energy = 5.0 - action_sq
        expected_low = -(float(new_pos[2]) - init_z) * 12.0

        expected = np.array(
            [expected_forward, expected_jump, expected_backward, expected_energy, expected_low],
            dtype=np.float32,
        )
        np.testing.assert_allclose(rewards, expected, rtol=1e-5, atol=1e-5)

    def test_action_is_clipped_to_core3_bounds(self):
        env = self.env
        env.reset()
        _, rewards, _, _, _ = env.step(np.array([100.0, -100.0, 100.0], dtype=np.float32))
        clipped = np.array([2.0, -2.0, 4.0], dtype=np.float32)
        self.assertAlmostEqual(float(rewards[3]), 5.0 - float(np.square(clipped).sum()), places=5)
        np.testing.assert_allclose(env.data.ctrl, clipped)

    def test_truncation_at_max_episode_steps(self):
        env = MOHopperEnv(seed=1, max_episode_steps=3)
        env.reset()
        for index in range(3):
            _, _, terminated, truncated, _ = env.step(np.zeros(3, dtype=np.float32))
            if index < 2:
                self.assertFalse(truncated)
        self.assertTrue(truncated)
        self.assertFalse(terminated)

    def test_unhealthy_height_is_terminated(self):
        env = self.env
        env.reset()
        env.data.qpos[1] = 0.1
        _, _, terminated, _, _ = env.step(np.zeros(3, dtype=np.float32))
        self.assertTrue(terminated)

    def test_stage_schedule_and_masking_helpers(self):
        self.assertEqual(CORE3_STAGES, ((0, 3), (3, 1), (1, 2), (2, 4), (4, 0)))
        self.assertEqual(PILOT_HISTORY_STAGES, ((0, 3), (3, 4), (4, 0)))
        preference = preference_vector((0, 3))
        np.testing.assert_allclose(preference, [0.5, 0.0, 0.0, 0.5, 0.0])
        rewards = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        np.testing.assert_allclose(mask_rewards(rewards, (3, 4)), [0.0, 0.0, 0.0, 4.0, 5.0])


class PreferenceActorCheckpointTests(unittest.TestCase):
    def test_actions_stay_inside_action_bounds(self):
        torch.manual_seed(0)
        actor = PreferenceActor()
        obs = torch.zeros(4, 11)
        pref = torch.tensor([[0.5, 0.0, 0.0, 0.5, 0.0]] * 4)
        with torch.no_grad():
            actions = actor(obs, pref)
        self.assertEqual(actions.shape, (4, 3))
        low = torch.tensor([-2.0, -2.0, -4.0])
        high = torch.tensor([2.0, 2.0, 4.0])
        self.assertTrue(bool((actions >= low).all()) and bool((actions <= high).all()))

    def test_save_and_load_roundtrip(self):
        torch.manual_seed(1)
        actor = PreferenceActor()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "live" / "actor.pt"
            save_live_actor(path, actor, step=42, preference=preference_vector((0, 3)))
            loaded, payload = load_live_actor(path)
        self.assertEqual(payload["step"], 42)
        obs = torch.zeros(1, 11)
        pref = torch.tensor([[0.5, 0.0, 0.0, 0.5, 0.0]])
        with torch.no_grad():
            np.testing.assert_allclose(actor(obs, pref).numpy(), loaded(obs, pref).numpy(), atol=1e-6)


if __name__ == "__main__":
    unittest.main()

