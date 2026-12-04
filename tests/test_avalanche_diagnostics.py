from copy import deepcopy
from dataclasses import replace
import json
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cmorl.avalanche_diagnostics import (
    MAX_SAMPLES, MAX_UPDATES, POLICY_BATCH_SIZE, _dataset, _fitting_panel,
    evaluate_policy, run_fitting_probe,
)
from cmorl.core3_probe import ProbeConfig, TreeAgent, evaluate_agent
from cmorl.devices import accelerator_rng_state, isolated_rng
from cmorl.envs import TreeDefinition
from cmorl.evaluation import evaluate, preference_grid
from cmorl.ftn import FTN_OBJECTIVE_IDS, FTN_SCHEDULE


def make_agent(device="cpu", expanded=True):
    with isolated_rng(device, 13):
        agent = TreeAgent(255, ProbeConfig(environment="ftn7", width=4, device=device))
        agent.q_optimizer = torch.optim.Adam(agent.q.parameters(), lr=0.003, amsgrad=True)
        agent.start_stage(FTN_SCHEDULE[0])
        # Real Adam moments and parameter step counters, before head expansion.
        sum(parameter.square().sum() for parameter in agent.q.parameters()).backward()
        agent.q_optimizer.step()
        if expanded:
            agent.start_stage(FTN_SCHEDULE[1])
        agent.q_optimizer.param_groups[-1]["lr"] = 0.007
        agent.q_optimizer.zero_grad(set_to_none=True)
        weights = torch.full((2, len(agent.q.heads)), 1 / len(agent.q.heads), device=device)
        outputs = agent.q(agent.states([0, 63]), agent.actions([0, 1]), weights)
        # Leave gradients and cached activations on the live model to detect
        # accidental zero_grad, forward, or other writes by the diagnostic.
        outputs.square().sum().backward()
        agent.q.eval()
        return agent


def synthetic_definition():
    return TreeDefinition(FTN_OBJECTIVE_IDS, tuple(
        tuple(leaf / 127 * (objective + 1) for objective in range(6))
        for leaf in range(128)))


def snapshot(agent):
    models = {}
    for name, model in (("q", agent.q), ("target", agent.target)):
        models[name] = {
            "parameters": model.state_dict(),
            "gradients": [parameter.grad for parameter in model.parameters()],
            "requires_grad": [parameter.requires_grad for parameter in model.parameters()],
            "modes": [module.training for module in model.modules()],
            "activations": model.shared.activations,
            "heads": list(model.objective_ids),
        }
    accelerator_states = {}
    if torch.backends.mps.is_available():
        accelerator_states["mps"] = accelerator_rng_state("mps")
    if torch.cuda.is_initialized():
        accelerator_states["cuda"] = torch.cuda.get_rng_state_all()
    return deepcopy({
        "models": models, "optimizer": agent.q_optimizer.state_dict(),
        "optimizer_defaults": agent.q_optimizer.defaults,
        "training_state": agent.training_state(),
        "identities": [id(agent.q), id(agent.q_optimizer)] + [id(p) for p in agent.q.parameters()]
                      + [id(p) for group in agent.q_optimizer.param_groups for p in group["params"]],
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch_cpu": torch.random.get_rng_state(), "accelerators": accelerator_states,
    })


class DiagnosticAssertions(unittest.TestCase):
    def assertNestedEqual(self, expected, actual):
        if isinstance(expected, torch.Tensor):
            self.assertEqual(expected.device, actual.device)
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        elif isinstance(expected, np.ndarray):
            np.testing.assert_array_equal(expected, actual)
        elif isinstance(expected, dict):
            self.assertEqual(set(expected), set(actual))
            for key in expected:
                self.assertNestedEqual(expected[key], actual[key])
        elif isinstance(expected, (tuple, list)):
            self.assertEqual(len(expected), len(actual))
            for left, right in zip(expected, actual):
                self.assertNestedEqual(left, right)
        else:
            self.assertEqual(expected, actual)


class FittingDiagnosticTests(DiagnosticAssertions):
    def test_real_avalanche_exact_budget_scalar_loss_and_deterministic_reruns(self):
        agent = make_agent()
        result = run_fitting_probe(agent, seed=21, samples=7, updates=3)
        self.assertEqual(result, run_fitting_probe(agent, seed=21, samples=7, updates=3))
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["training_engine"], "avalanche.Naive")
        self.assertEqual(result["total_updates"], 9)
        self.assertEqual(result["target_dimension"], 2)
        self.assertEqual(result["target_objective_ids"], list(FTN_OBJECTIVE_IDS[:2]))
        branches = result["branches"]
        preserved = branches["old_weights_original_adam"]
        reset = branches["old_weights_new_adam"]
        fresh = branches["fresh_weights_new_adam"]
        self.assertEqual(preserved["initial_weights_sha256"], reset["initial_weights_sha256"])
        self.assertEqual(preserved["initial_loss"], reset["initial_loss"])
        inputs, targets, _ = _fitting_panel(21, 7, len(agent.q.heads), torch.float32)
        copied_q = deepcopy(agent.q).cpu()
        with torch.no_grad():
            predictions = copied_q(inputs[:, :2], inputs[:, 2:4], inputs[:, 4:])[:, :2]
            scalar_mean = float((predictions - targets).square().sum() / (7 * 2))
        self.assertAlmostEqual(preserved["initial_loss"], scalar_mean, places=7)
        self.assertNotEqual(preserved["initial_weights_sha256"], fresh["initial_weights_sha256"])
        self.assertNotEqual(preserved["final_loss"], reset["final_loss"])
        self.assertEqual(preserved["optimizer_steps"]["initial"]["min"], 0)
        self.assertEqual(preserved["optimizer_steps"]["initial"]["max"], 1)
        for name, branch in branches.items():
            with self.subTest(branch=name):
                self.assertEqual(branch["updates"], 3)
                self.assertEqual(branch["samples_processed"], 21)
                self.assertEqual(len(branch["per_update_loss"]), 3)
                self.assertEqual(len(branch["pre_update_losses"]), 3)
                self.assertEqual(branch["final_loss"], branch["per_update_loss"][-1])
                curve = [branch["initial_loss"]] + branch["per_update_loss"]
                for expected, actual in zip(curve[:-1], branch["pre_update_losses"]):
                    self.assertAlmostEqual(expected, actual, places=6)
                auc = sum((left + right) / 2 for left, right in zip(curve, curve[1:]))
                self.assertEqual(branch["loss_auc"], auc)
                self.assertEqual(branch["time_average_loss"], auc / 3)
                self.assertTrue(branch["optimizer_state_preserved_after_adaptation"])
                self.assertEqual(branch["optimizer_steps"]["initial"],
                                 branch["optimizer_steps"]["after_adaptation"])
                initial = branch["optimizer_steps"]["initial"]["per_parameter"]
                final = branch["optimizer_steps"]["final"]["per_parameter"]
                self.assertEqual(final, {key: value + 3 for key, value in initial.items()})
                if name != "old_weights_original_adam":
                    self.assertEqual(branch["optimizer_steps"]["initial"]["max"], 0)
                self.assertTrue(branch["evaluation_agrees"])
                self.assertAlmostEqual(branch["direct_mse"], branch["avalanche_evaluation_loss"], places=7)
                self.assertEqual(len(branch["avalanche_metrics"]), 1)
                self.assertTrue(next(iter(branch["avalanche_metrics"])).startswith("Loss_Exp/eval_phase/"))

    def test_live_dynamic_heads_optimizer_gradients_activations_and_rng_untouched(self):
        agent = make_agent()
        before = snapshot(agent)
        with patch("torch.manual_seed", side_effect=AssertionError("global seed")), \
             patch("torch.cuda.manual_seed_all", side_effect=AssertionError("unused CUDA")), \
             patch("torch.mps.manual_seed", side_effect=AssertionError("unused MPS")):
            run_fitting_probe(agent, samples=5, updates=2)
        self.assertNestedEqual(before, snapshot(agent))

    def test_teacher_and_panel_stable_across_weights_and_expanded_input(self):
        agent = make_agent(expanded=False)
        first = run_fitting_probe(agent, seed=4, samples=9, updates=1)
        with isolated_rng("cpu", 5):
            agent.start_stage(FTN_SCHEDULE[-1])
        with torch.no_grad():
            for parameter in agent.q.parameters():
                parameter.add_(0.1)
        second = run_fitting_probe(agent, seed=4, samples=9, updates=1)
        self.assertEqual(first["panel"], second["panel"])
        self.assertEqual(first["target_objective_ids"], second["target_objective_ids"])
        self.assertEqual((first["preference_sequence_length"], second["preference_sequence_length"]), (2, 6))
        self.assertEqual((first["input_length"], second["input_length"]), (6, 10))
        self.assertTrue(any("confound_cross_phase_age" in item for item in second["limitations"]))
        x2, y2, metadata2 = _fitting_panel(4, 9, 2, torch.float32)
        x6, y6, metadata6 = _fitting_panel(4, 9, 6, torch.float32)
        torch.testing.assert_close(x2, x6[:, :6], rtol=0, atol=0)
        torch.testing.assert_close(y2, y6, rtol=0, atol=0)
        self.assertEqual(metadata2, metadata6)
        self.assertEqual(int(torch.count_nonzero(x6[:, 6:])), 0)
        self.assertEqual(y6.shape, (9, 2))
        self.assertNotEqual(metadata2["teacher_sha256"],
                            _fitting_panel(5, 9, 2, torch.float32)[2]["teacher_sha256"])

    def test_fitting_uses_no_environment_or_privileged_rewards(self):
        agent = make_agent()
        fail = AssertionError("Fitting must not access rewards, replay, or online methods")
        with patch("cmorl.ftn.load_ftn_definition", side_effect=fail), \
             patch("cmorl.envs.MaskedTree", side_effect=fail), \
             patch("cmorl.evaluation.evaluate", side_effect=fail), \
             patch.object(agent, "update", side_effect=fail), \
             patch.object(agent, "observe", side_effect=fail), \
             patch.object(agent, "act", side_effect=fail), \
             patch.object(agent, "states", side_effect=fail), \
             patch.object(agent.reward_table, "predict", side_effect=fail):
            result = run_fitting_probe(agent, samples=3, updates=1)
        self.assertFalse(result["panel"]["privileged_rewards"])
        x, y, _ = _fitting_panel(0, 3, 3, torch.float32)
        dataset = _dataset(x, y)
        self.assertEqual(list(dataset.targets_task_labels), [0, 0, 0])
        self.assertEqual(int(dataset[0][-1]), 0)
        self.assertEqual(dataset[0][1].shape, (2,))

    def test_optimizer_reset_is_detected_and_failure_preserves_live_state(self):
        from avalanche.training.supervised import Naive

        agent = make_agent()
        before = snapshot(agent)
        original = Naive.make_optimizer

        def resetting(strategy, **kwargs):
            original(strategy, **kwargs)
            strategy.optimizer.state.clear()
            # Also verify exception unwinding restores process RNGs.
            random.random()
            np.random.rand()
            torch.rand(2)

        with patch.object(Naive, "make_optimizer", resetting):
            with self.assertRaisesRegex(RuntimeError, "adaptation changed"):
                run_fitting_probe(agent, samples=3, updates=1)
        self.assertNestedEqual(before, snapshot(agent))

    def test_bounded_budgets_and_wrong_agent_rejected(self):
        agent = make_agent()
        for kwargs in ({"samples": 0}, {"samples": MAX_SAMPLES + 1}, {"samples": True},
                       {"updates": 0}, {"updates": MAX_UPDATES + 1}, {"updates": 1.5},
                       {"seed": -1}, {"seed": True}, {"seed": 2 ** 63}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_fitting_probe(agent, **kwargs)
        wrong = TreeAgent(15, ProbeConfig(width=4))
        with self.assertRaises(TypeError):
            run_fitting_probe(wrong, samples=2, updates=1)
        agent.q_optimizer = torch.optim.SGD(agent.q.parameters(), lr=0.01)
        with self.assertRaises(TypeError):
            run_fitting_probe(agent, samples=2, updates=1)

    @unittest.skipUnless(torch.backends.mps.is_available(), "Apple GPU unavailable")
    def test_cpu_branches_leave_accelerator_agent_and_both_rng_streams_unchanged(self):
        agent = make_agent(device="mps")
        before = snapshot(agent)
        result = run_fitting_probe(agent, samples=3, updates=1)
        self.assertEqual(result["device"], "cpu")
        policy_result = evaluate_policy(agent, synthetic_definition(), {
            "first_two": [(0.5, 0.5, 0, 0, 0, 0)]})
        self.assertEqual(policy_result["device"], "cpu")
        self.assertTrue(all(parameter.device.type == "mps" for parameter in agent.q.parameters()))
        self.assertNestedEqual(before, snapshot(agent))


class PolicyEvaluationTests(DiagnosticAssertions):
    def test_sample_weighted_regret_real_metrics_no_training_and_isolation(self):
        from avalanche.training.supervised import Naive

        agent = make_agent()
        with torch.no_grad():
            for parameter in agent.q.parameters():
                parameter.zero_()
            agent.q.heads[0].bias.copy_(torch.tensor([2.0, 0.0]))
            agent.q.heads[1].bias.copy_(torch.tensor([0.0, 2.0]))
        first, second = (1.0, 0, 0, 0, 0, 0), (0, 1.0, 0, 0, 0, 0)
        groups = {"unequal": [first] * POLICY_BATCH_SIZE + [second],
                  "single": [second], "empty": []}
        before = snapshot(agent)
        with patch.object(Naive, "train", side_effect=AssertionError("evaluation cannot train")), \
             patch.object(torch.optim.SGD, "step", side_effect=AssertionError("no optimizer step")), \
             patch.object(torch.optim.Adam, "step", side_effect=AssertionError("no optimizer step")):
            result = evaluate_policy(agent, synthetic_definition(), groups)
        self.assertNestedEqual(before, snapshot(agent))
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["gradient_updates"], 0)
        self.assertEqual(result["evaluation_engine"], "avalanche.Naive.eval")
        row = result["groups"]["unequal"]
        count = POLICY_BATCH_SIZE + 1
        self.assertEqual(row["count"], count)
        self.assertAlmostEqual(row["mean_regret"], POLICY_BATCH_SIZE / count, places=12)
        self.assertAlmostEqual(row["mean_utility"], 2 / count, places=12)
        self.assertEqual(len(row["avalanche_metrics"]), 3)
        self.assertTrue(any(name.startswith("Regret_Exp/eval_phase/test_stream/")
                            for name in result["metrics"]))
        loss = next(value for name, value in row["avalanche_metrics"].items()
                    if name.startswith("Loss_Exp/"))
        self.assertAlmostEqual(loss, POLICY_BATCH_SIZE / count, places=12)
        self.assertEqual(result["groups"]["empty"], {
            "count": 0, "mean_regret": None, "mean_utility": None, "avalanche_metrics": {}})
        self.assertEqual(result, evaluate_policy(agent, synthetic_definition(), groups))

    def test_agrees_with_project_evaluate_agent_after_head_expansion_and_discount(self):
        agent = make_agent()
        agent.config = replace(agent.config, evaluation_gamma=0.9)
        definition = synthetic_definition()
        encountered = FTN_SCHEDULE[:2]
        groups = {"all_seen": list(preference_grid(6, tuple(range(3))))}
        for stage in encountered:
            indices = tuple(FTN_OBJECTIVE_IDS.index(name) for name in stage.active_ids)
            groups[stage.name] = list(preference_grid(6, indices))
        reference = evaluate_agent(agent, definition, encountered)
        result = evaluate_policy(agent, definition, groups)
        for name, row in result["groups"].items():
            self.assertEqual(row["count"], len(groups[name]))
            self.assertAlmostEqual(row["mean_regret"], reference[name]["mean_regret"], places=10)
            self.assertAlmostEqual(row["mean_utility"], reference[name]["mean_utility"], places=10)
            # Independently cross-check the primitive evaluator too.
            primitive = [evaluate(definition, lambda node, w: agent.act(node, w[:3]), weights, 0.9)
                         for weights in groups[name]]
            self.assertAlmostEqual(row["mean_regret"],
                                   sum(item["utility_regret"] for item in primitive) / len(primitive), places=10)

    def test_rejects_future_weights_and_wrong_schema_without_live_changes(self):
        agent = make_agent()
        definition = synthetic_definition()
        before = snapshot(agent)
        with self.assertRaisesRegex(ValueError, "Future objectives"):
            evaluate_policy(agent, definition, {"future": [(0, 0, 0, 1.0, 0, 0)]})
        with self.assertRaises(ValueError):
            evaluate_policy(agent, definition, {"bad": [(0.5, 0.5)]})
        with self.assertRaises(ValueError):
            evaluate_policy(agent, TreeDefinition(), {"bad": []})
        self.assertNestedEqual(before, snapshot(agent))


if __name__ == "__main__":
    unittest.main()
