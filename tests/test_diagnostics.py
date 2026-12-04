from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from cmorl.contracts import ObservedReward
from cmorl.core3_probe import ProbeConfig, TreeAgent, resolved_configuration, restore_agent, run
from cmorl.diagnostics import (DiagnosticsConfig, FTNDiagnostics, action_is_certified_stable,
                               gradient_diagnostics, pair_integral)
from cmorl.envs import TreeDefinition
from cmorl.experiment_config import RecordingConfig, read_config
from cmorl.ftn import FTN_OBJECTIVE_IDS, FTN_SCHEDULE
from cmorl.plasticity import RecyclingConfig
from cmorl.replay import Transition
from cmorl.tracking import RunTracker


def definition():
    return TreeDefinition(FTN_OBJECTIVE_IDS, tuple(
        tuple(float((leaf * (index + 1) + index) % 17) / 17 for index in range(6))
        for leaf in range(128)))


def agent():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(13)
        model = TreeAgent(255, ProbeConfig(environment="ftn7", width=8))
        model.start_stage(FTN_SCHEDULE[0])
    return model


def small_diagnostics(**kwargs):
    return DiagnosticsConfig(enabled=True, pair_resolution=2, simplex_samples=3,
                             probe_samples=7, fitting_updates=0, avalanche=False, **kwargs)


class MathematicalDiagnosticsTests(unittest.TestCase):
    def test_quadrature_endpoints_and_nested_convergence(self):
        coarse = pair_integral([(i / 4) ** 2 for i in range(5)], 4)
        fine = pair_integral([(i / 8) ** 2 for i in range(9)], 8)
        self.assertAlmostEqual(coarse, 0.34375)
        self.assertLess(abs(fine - 1 / 3), abs(coarse - 1 / 3))
        with self.assertRaises(ValueError):
            pair_integral([1, 2], 2)

    def test_action_perturbation_certificate(self):
        self.assertTrue(action_is_certified_stable([1, 3], [1.4, 2.7]))
        self.assertFalse(action_is_certified_stable([1, 1.01], [1.01, 1]))
        self.assertFalse(action_is_certified_stable([1, 1], [1, 1]))

    def test_fixed_q_targets_include_correct_remaining_discount(self):
        model = agent()
        with torch.no_grad():
            for parameter in model.q.parameters():
                parameter.zero_()
        environment = definition()
        observer = FTNDiagnostics(small_diagnostics(), environment, 0.5)
        weights = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        observer.fixed_panel = [(0, 0, weights), (63, 1, weights), (126, 1, weights)]
        exact = [max(row[0] for row in environment.leaf_rewards[:64]) * 0.5 ** 6,
                 environment.leaf_rewards[1][0], environment.leaf_rewards[127][0]]
        actual = observer.fixed_probe(model)
        self.assertAlmostEqual(actual["diagnostics/fixed_probe/optimal_q_mse"], sum(v * v for v in exact) / 3)

    def test_soft_policy_is_exact_expectation_for_uniform_action_scores(self):
        model = agent()
        with torch.no_grad():
            for parameter in model.q.parameters():
                parameter.zero_()
        environment = definition()
        observer = FTNDiagnostics(small_diagnostics(), environment, 1.0)
        weights = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        actual = observer.soft_anchor(model, [weights])
        self.assertAlmostEqual(actual["diagnostics/soft_anchor/mean_utility"],
                               sum(row[0] for row in environment.leaf_rewards) / 128, places=6)

    def test_missing_true_zero_is_distinct_from_recorded_zero(self):
        model = agent()
        environment = definition()
        observer = FTNDiagnostics(small_diagnostics(), environment, 1.0)
        before = observer.reward_audit(model)
        self.assertEqual(before["diagnostics/reward/protein/missing_terminal_count"], 128)
        for leaf, reward in enumerate(environment.leaf_rewards):
            terminal = 127 + leaf
            values = reward[:2] + (None,) * 4
            model.observe(Transition((terminal - 1) // 2, (terminal - 1) % 2,
                                     ObservedReward(FTN_OBJECTIVE_IDS, values), terminal, True))
        after = observer.reward_audit(model)
        self.assertEqual(after["diagnostics/reward/protein/terminal_coverage"], 1)
        self.assertEqual(after["diagnostics/reward/protein/missing_terminal_count"], 0)
        self.assertEqual(after["diagnostics/reward/protein/all_terminal_mse"], 0)
        self.assertNotIn("diagnostics/reward/protein/missing_terminal_mse", after)


class IsolationAndRecordingTests(unittest.TestCase):
    def test_observer_preserves_rng_parameters_gradients_and_activations(self):
        model = agent()
        model.q(model.states([0]), model.actions([0]), torch.tensor([[0.5, 0.5]])).sum().backward()
        values = [p.detach().clone() for p in model.q.parameters()]
        gradients = [None if p.grad is None else p.grad.clone() for p in model.q.parameters()]
        activations = model.q.shared.activations
        rng = torch.random.get_rng_state()
        observer = FTNDiagnostics(small_diagnostics(), definition(), model.config.gamma)
        record = observer.evaluate(model, 0)
        self.assertEqual(len(record["panels"]["pair_0_1"]), 5)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertIs(model.q.shared.activations, activations)
        for parameter, previous, gradient in zip(model.q.parameters(), values, gradients):
            self.assertTrue(torch.equal(parameter, previous))
            self.assertTrue(gradient is None and parameter.grad is None or torch.equal(parameter.grad, gradient))
        self.assertGreater(gradient_diagnostics(model.q)["diagnostics/gradient_l2"], 0)
        again = observer.evaluate(model, 0)
        self.assertEqual(again["scalars"]["diagnostics/pair_0_1/changed_leaf_fraction"], 0)
        model.start_stage(FTN_SCHEDULE[1])
        self.assertTrue(observer.evaluate(model, 1)["boundary"])

    def test_diagnostics_do_not_change_any_method_training(self):
        environment = definition()
        for method in ("none", "redo", "cbp"):
            config = ProbeConfig(environment="ftn7", width=8, steps_per_stage=14,
                                 batch_size=4, warmup=4, eval_interval=14,
                                 recycling=RecyclingConfig(method=method, period=3, maturity=1,
                                                           replacement_rate=0.1))
            with patch("cmorl.core3_probe.prepare_environment", return_value=(environment, FTN_SCHEDULE, {"source": "fixture"})):
                baseline = run(config)
                measured = run(replace(config, diagnostics=small_diagnostics(gradient_interval=3)))
            for left, right in zip(baseline["results"], measured["results"]):
                self.assertEqual(left["curve"], right["curve"])
                self.assertEqual(left["updates"], right["updates"])
                for key in ("q_loss", "observed_reward_mse", "dynamics_mse"):
                    self.assertEqual(left["last_training_losses"][key], right["last_training_losses"][key])
            self.assertEqual(baseline["recycling"], measured["recycling"])

    def test_real_avalanche_end_to_end_does_not_change_online_training(self):
        environment = definition()
        config = ProbeConfig(environment="ftn7", width=4, steps_per_stage=14,
                             batch_size=4, warmup=4, eval_interval=14,
                             recycling=RecyclingConfig(method="cbp", maturity=1, replacement_rate=0.1))
        diagnostics = replace(small_diagnostics(), avalanche=True, fitting_samples=4, fitting_updates=2)
        with patch("cmorl.core3_probe.prepare_environment", return_value=(environment, FTN_SCHEDULE, {"source": "fixture"})):
            baseline = run(config)
            measured = run(replace(config, diagnostics=diagnostics))
        self.assertEqual(baseline["recycling"], measured["recycling"])
        for left, right in zip(baseline["results"], measured["results"]):
            self.assertEqual(left["curve"], right["curve"])
        self.assertEqual(len(measured["diagnostics"]["fitting_results"]), 5)
        self.assertLess(measured["diagnostics"]["last_scalars"]["diagnostics/avalanche/max_regret_difference"], 1e-5)
        for result in measured["diagnostics"]["fitting_results"]:
            self.assertEqual(result["result"]["total_updates"], 6)

    def test_checkpoint_configuration_roundtrip_and_legacy_default(self):
        model = agent()
        model.config = replace(model.config, diagnostics=small_diagnostics())
        state = model.training_state()
        self.assertEqual(restore_agent(state).config.diagnostics, model.config.diagnostics)
        state["config"].pop("diagnostics")
        self.assertFalse(restore_agent(state).config.diagnostics.enabled)

    def test_config_validation_and_privileged_records_stay_in_evaluation(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "input.toml"
            path.write_text('[training]\nenvironment="ftn7"\n[diagnostics]\nenabled=true\navalanche=false\nfitting_updates=0\n')
            config, _ = read_config(path)
            self.assertTrue(config.diagnostics.enabled)
            path.write_text('[diagnostics]\nprobe_sampels=4\n')
            with self.assertRaisesRegex(ValueError, "probe_sampels"):
                read_config(path)
            with self.assertRaises(ValueError):
                ProbeConfig(diagnostics=DiagnosticsConfig(enabled=True))
            config = ProbeConfig(environment="ftn7", diagnostics=small_diagnostics())
            environment = definition()
            resolved = {**resolved_configuration(config, environment, FTN_SCHEDULE, {}),
                        "recording": asdict(RecordingConfig(tensorboard=False))}
            directory = Path(folder) / "run"
            model = agent()
            with RunTracker(directory, resolved, tensorboard=False) as tracker:
                tracker.diagnostic(FTNDiagnostics(config.diagnostics, environment, config.gamma).evaluate(model, 0))
            record = json.loads((directory / "evaluation/diagnostics.jsonl").read_text())
            self.assertEqual(record["purpose"], "privileged_diagnostics_not_training_data")
            self.assertNotIn("oracle", (directory / "train/events.jsonl").read_text())
            self.assertFalse((directory / "sources").exists())


if __name__ == "__main__":
    unittest.main()
