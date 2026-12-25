"""Protocol checks for the Phase 0A offline critic refit script."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from cmorl.hopper_trainer import HopperTrainer, HopperTrainerConfig
from cmorl.mo_hopper import preference_vector
from scripts.refit_hopper_critic import (
    fit_critic,
    forced_trajectory,
    rank_summary,
    slope_summary,
)


def _trainer() -> HopperTrainer:
    trainer = HopperTrainer(HopperTrainerConfig(
        seed=7, hidden_dim=8, layers=2, batch_size=4, reward_batch_size=4,
        replay_capacity=64, warmup_steps=4, actor_delay=2,
    ))
    trainer.set_stage(1, (3, 4))
    return trainer


class RefitHelperTests(unittest.TestCase):
    def test_forced_rollout_is_deterministic_and_does_not_move_models(self):
        trainer = _trainer()
        pref = preference_vector((3, 4))
        before = {k: v.clone() for k, v in trainer.q1.state_dict().items()}
        first = forced_trajectory(trainer, 9310, pref, np.zeros(3, dtype=np.float32))
        second = forced_trajectory(trainer, 9310, pref, np.zeros(3, dtype=np.float32))
        self.assertEqual(first["length"], second["length"])
        self.assertTrue(np.array_equal(first["states"], second["states"]))
        self.assertTrue(np.allclose(first["start_return"], second["start_return"]))
        self.assertAlmostEqual(
            float(first["start_return"] @ pref),
            sum(float(pref @ reward) * trainer.config.gamma ** index
                for index, reward in enumerate(first["rewards"])),
        )
        self.assertTrue(all(torch.equal(v, trainer.q1.state_dict()[k]) for k, v in before.items()))
        self.assertEqual(len(trainer.replay), 0)

    def test_fit_critic_changes_only_copies(self):
        trainer = _trainer()
        rng = np.random.default_rng(0)
        states = rng.normal(size=(32, trainer.observation_dim)).astype(np.float32)
        actions = rng.normal(size=(32, trainer.action_dim)).astype(np.float32)
        preferences = np.tile(preference_vector((3, 4)), (32, 1))
        targets = rng.normal(size=(32, trainer.num_objectives)).astype(np.float32)
        encountered = np.array([True, False, False, True, True])
        q_before = {k: v.clone() for k, v in trainer.q1.state_dict().items()}
        optimizer_before = {
            key: {k: (v.clone() if torch.is_tensor(v) else v) for k, v in value.items()}
            for key, value in trainer.critic_optimizer.state_dict()["state"].items()
        }
        for mode in ("retain", "reset"):
            models, meta = fit_critic(
                trainer, mode, states, actions, preferences, targets, encountered,
                updates=2, batch_size=8, seed=3,
            )
            self.assertEqual(meta["fit_rows"], 32)
            self.assertTrue(np.isfinite(meta["fit_mse_final"]))
            self.assertTrue(np.isfinite(meta["fit_mse_initial"]))
            for model in models:
                for parameter in model.parameters():
                    self.assertTrue(torch.all(torch.isfinite(parameter)))
        self.assertTrue(all(torch.equal(v, trainer.q1.state_dict()[k]) for k, v in q_before.items()))
        after = trainer.critic_optimizer.state_dict()["state"]
        self.assertEqual(set(after), set(optimizer_before))

    def test_summary_requires_critic_and_horizon_fields(self):
        rows = [dict(stage="H3", pair="energy_low", condition="before", split="heldout",
                     horizon="terminal", reset_seed=s, q1_correct=value)
                for s, value in [(1, 1), (2, 0), (3, None)]]
        result = rank_summary(rows, "q1", "terminal", "H3", "energy_low", "before", "heldout")
        self.assertEqual((result["rank_seeds"], result["rank_ties"], result["rank_correct"]), (2, 1, 1))
        slope = slope_summary([
            dict(stage="H3", pair="energy_low", condition="before", split="heldout",
                 critic="q1", reset_seed=1, q1_correct=1),
            dict(stage="H3", pair="energy_low", condition="before", split="heldout",
                 critic="q2", reset_seed=1, q2_correct=0),
        ], "q1", "H3", "energy_low", "before", "heldout")
        self.assertEqual(slope["slope_correct"], 1)


if __name__ == "__main__":
    unittest.main()
