import json
import unittest

from cmorl.contracts import ObjectiveStage, ObservedReward, validate_schedule
from cmorl.envs import DEFAULT_SCHEDULE, MaskedTree, OBJECTIVE_IDS, TreeDefinition
from cmorl.evaluation import evaluate, leaf_return, oracle_leaf, preference_grid, utility
from cmorl.smoke import run


class RewardBoundaryTests(unittest.TestCase):
    def test_unobserved_rewards_are_not_zero_even_on_nonterminal_steps(self):
        env = MaskedTree(TreeDefinition(), DEFAULT_SCHEDULE[0])
        env.reset()
        reward = env.step(0).reward
        self.assertEqual(reward.values, (0.0, 0.0, None))
        self.assertEqual(reward.observed_mask, (True, True, False))

    def test_every_leaf_is_reachable_and_masked_by_objective_identity(self):
        definition = TreeDefinition()
        for stage in DEFAULT_SCHEDULE:
            for leaf, expected in enumerate(definition.leaf_rewards):
                with self.subTest(stage=stage.name, leaf=leaf):
                    env = MaskedTree(definition, stage)
                    node = env.reset()
                    for level in range(definition.depth):
                        bit = (leaf >> (definition.depth - level - 1)) & 1
                        step = env.step(bit)
                        self.assertEqual(step.observation, 2 * node + 1 + bit)
                        self.assertEqual(step.terminated, level == definition.depth - 1)
                        node = step.observation
                    self.assertEqual(step.reward.values, tuple(
                        value if name in stage.active_ids else None
                        for name, value in zip(OBJECTIVE_IDS, expected)
                    ))
                    self.assertFalse(step.truncated)

    def test_environment_lifecycle_and_mid_episode_switch(self):
        env = MaskedTree(TreeDefinition(), DEFAULT_SCHEDULE[0])
        with self.assertRaises(RuntimeError):
            env.step(0)
        env.reset()
        with self.assertRaises(RuntimeError):
            env.set_stage(DEFAULT_SCHEDULE[1])
        for _ in range(3):
            env.step(0)
        with self.assertRaises(RuntimeError):
            env.step(0)
        env.set_stage(DEFAULT_SCHEDULE[1])
        self.assertEqual(env.reset(), 0)

    def test_reject_invalid_actions(self):
        env = MaskedTree(TreeDefinition(), DEFAULT_SCHEDULE[0])
        env.reset()
        for action in (-1, 2, True, 0.0):
            with self.subTest(action=action), self.assertRaises(ValueError):
                env.step(action)

    def test_new_objective_must_be_observable_on_introduction(self):
        invalid = ObjectiveStage("bad", OBJECTIVE_IDS, ("food",))
        with self.assertRaises(ValueError):
            validate_schedule((invalid,), OBJECTIVE_IDS)

    def test_known_objectives_cannot_disappear_or_reorder(self):
        for stage in (
            ObjectiveStage("bad", ("food",), ("food",)),
            ObjectiveStage("bad", ("safety", "food"), ("food",)),
        ):
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                validate_schedule((DEFAULT_SCHEDULE[0], stage), OBJECTIVE_IDS)

    def test_missing_and_nonfinite_reward_contract(self):
        self.assertEqual(ObservedReward(("a",), (None,)).observed_mask, (False,))
        for values in ((float("nan"),), (float("inf"),), (1.0, 2.0)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ObservedReward(("a",), values)


class ExactEvaluationTests(unittest.TestCase):
    def test_terminal_reward_discount_uses_depth_minus_one(self):
        self.assertEqual(leaf_return(TreeDefinition(), 0, gamma=0.5), (0.25, 0.0, 0.0))
        self.assertEqual(leaf_return(TreeDefinition(), 0, gamma=0.0), (0.0, 0.0, 0.0))

    def test_extreme_preferences_have_known_optima(self):
        definition = TreeDefinition()
        for objective, leaf in enumerate((0, 1, 2)):
            weights = tuple(float(index == objective) for index in range(3))
            self.assertEqual(oracle_leaf(definition, weights), leaf)

    def test_balanced_preference_prefers_compromise(self):
        self.assertEqual(oracle_leaf(TreeDefinition(), (1 / 3, 1 / 3, 1 / 3)), 6)

    def test_regret_matches_manual_calculation(self):
        result = evaluate(TreeDefinition(), lambda node, weights: 0, (0.0, 1.0, 0.0))
        self.assertEqual(result["utility"], 0.0)
        self.assertEqual(result["oracle_utility"], 1.0)
        self.assertEqual(result["utility_regret"], 1.0)

    def test_preference_grid_covers_corners_without_future_objectives(self):
        grid = preference_grid(3, (0, 1), resolution=4)
        self.assertEqual(len(grid), 5)
        self.assertIn((1.0, 0.0, 0.0), grid)
        self.assertIn((0.0, 1.0, 0.0), grid)
        self.assertTrue(all(weights[2] == 0.0 and sum(weights) == 1.0 for weights in grid))
        self.assertEqual(len(preference_grid(3, (0, 1, 2), resolution=4)), 15)

    def test_invalid_preferences_are_rejected(self):
        for weights in ((0.5, 0.5), (1.0, -1.0, 1.0), (0.0, 0.0, 0.0), (float("nan"), 0.0, 1.0)):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                utility((1.0, 2.0, 3.0), weights)

    def test_invalid_tree_definitions_are_rejected(self):
        for rewards in (((1.0, 2.0, 3.0),), ((1.0,), (2.0,)), ((1.0, 2.0, float("nan")),) * 2):
            with self.subTest(rewards=rewards), self.assertRaises(ValueError):
                TreeDefinition(leaf_rewards=rewards)

    def test_smoke_is_reproducible_and_declares_no_training(self):
        first = run(7)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(run(7), sort_keys=True))
        self.assertEqual(first["purpose"], "contract_smoke_no_training")
        self.assertEqual(len(first["stages"]), 3)
        self.assertEqual(first["stages"][1]["transitions"][-1]["observed_mask"], [False, True, True])
        self.assertEqual(len(first["stages"][0]["evaluation"]), 5)
        self.assertEqual(len(first["stages"][2]["evaluation"]), 15)
        self.assertTrue(all(row["utility_regret"] >= -1e-12
                            for stage in first["stages"] for row in stage["evaluation"]))


if __name__ == "__main__":
    unittest.main()
