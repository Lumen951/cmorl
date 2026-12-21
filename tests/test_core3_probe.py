from copy import deepcopy
from dataclasses import replace
import json
import random
import unittest

import torch

from cmorl.core3_probe import ProbeConfig, TreeAgent, evaluate_agent, run
from cmorl.envs import DEFAULT_SCHEDULE, TreeDefinition
from cmorl.contracts import ObservedReward
from cmorl.networks import VectorQ, bellman_target, completed_reward
from cmorl.plasticity import NeuronRecycler, RecyclingConfig, recycle_units
from cmorl.replay import StageReplay, Transition


class OnlineBoundaryTests(unittest.TestCase):
    def test_completion_masks_gradients_and_terminal_bootstrap(self):
        prediction = torch.tensor([[9.0, 8.0]], requires_grad=True)
        visible = torch.tensor([[0.0, float("nan")]])
        completed = completed_reward(prediction, visible, torch.tensor([[True, False]]))
        self.assertEqual(completed.tolist(), [[0.0, 8.0]])
        completed.sum().backward()
        self.assertEqual(prediction.grad.tolist(), [[0.0, 1.0]])
        target = bellman_target(torch.tensor([[1.0], [2.0]]), torch.tensor([[100.0], [4.0]]),
                                torch.tensor([True, False]), 0.5)
        self.assertEqual(target.tolist(), [[1.0], [4.0]])

    def test_replay_capacity_stage_clear_and_privileged_label_rejection(self):
        replay = StageReplay(2)
        replay.start_stage(DEFAULT_SCHEDULE[0])
        transition = Transition(0, 0, ObservedReward(("food", "safety", "efficiency"),
                                                   (0.0, 0.0, None)), 1, False)
        for _ in range(3):
            replay.append(transition)
        self.assertEqual(len(replay), 2)
        with self.assertRaises(ValueError):
            replay.append(replace(transition, reward=ObservedReward(
                ("food", "safety", "efficiency"), (0.0, 0.0, 1.0))))
        replay.start_stage(DEFAULT_SCHEDULE[1])
        self.assertEqual(len(replay), 0)
        with self.assertRaises(ValueError):
            replay.append(transition)

    def test_expansion_optimizer_freezing_and_evaluation_rng_isolation(self):
        torch.manual_seed(2)
        agent = TreeAgent(15, ProbeConfig(batch_size=2, warmup=2))
        agent.start_stage(DEFAULT_SCHEDULE[0])
        agent.start_stage(DEFAULT_SCHEDULE[1])
        optimizer_ids = {id(p) for group in agent.q_optimizer.param_groups for p in group["params"]}
        self.assertTrue(all(id(p) in optimizer_ids for p in agent.q.heads[-1].parameters()))
        self.assertEqual(len(agent.target.heads), 3)
        for source, target in zip(agent.q.parameters(), agent.target.parameters()):
            self.assertTrue(torch.equal(source, target))
            self.assertFalse(target.requires_grad)
        for objective, head in zip(agent.reward.objective_ids, agent.reward.heads):
            self.assertEqual(head.weight.requires_grad, objective in DEFAULT_SCHEDULE[1].active_ids)
        for action in (0, 1):
            agent.replay.append(Transition(3, action, ObservedReward(
                ("food", "safety", "efficiency"), (None, 1.0, 1.0)), 7 + action, True))
        old_head = agent.reward.heads[0].weight.detach().clone()
        old_shared = agent.reward.shared.layers[0].weight.detach().clone()
        agent.update()
        self.assertTrue(torch.equal(old_head, agent.reward.heads[0].weight))
        self.assertTrue(torch.equal(old_shared, agent.reward.shared.layers[0].weight))
        agent.reward.set_active(DEFAULT_SCHEDULE[1].active_ids, freeze_shared=False)
        agent.update()
        self.assertFalse(torch.equal(old_shared, agent.reward.shared.layers[0].weight))
        torch_rng = torch.random.get_rng_state().clone()
        rng_states = [rng.getstate() for rng in (agent.action_rng, agent.preference_rng, agent.batch_rng)]
        parameters = [p.detach().clone() for p in agent.q.parameters()]
        evaluate_agent(agent, TreeDefinition(), DEFAULT_SCHEDULE[:2])
        self.assertTrue(torch.equal(torch_rng, torch.random.get_rng_state()))
        self.assertEqual(rng_states, [rng.getstate() for rng in
                                     (agent.action_rng, agent.preference_rng, agent.batch_rng)])
        self.assertTrue(all(torch.equal(before, after) for before, after in zip(parameters, agent.q.parameters())))


class RecyclingTests(unittest.TestCase):
    def test_adjacent_resets_cover_all_heads_and_preserve_unselected_state(self):
        torch.manual_seed(3)
        model = VectorQ(3, 4)
        model.add_objectives(("a", "b", "c"))
        optimizer = torch.optim.Adam(model.parameters(), amsgrad=True)
        # Seed real Adam states on every parameter without depending on activation sparsity.
        sum(p.square().sum() for p in model.parameters()).backward()
        optimizer.step()
        target = deepcopy(model).requires_grad_(False)
        with torch.no_grad():
            for p in target.parameters():
                p.add_(0.3)
        untouched_target = target.heads[0].weight[:, 1:].clone()
        untouched_online = model.shared.layers[0].weight[1:].clone()
        moment_before = optimizer.state[model.shared.layers[0].weight]["exp_avg"][1:].clone()
        step_before = optimizer.state[model.shared.layers[0].weight]["step"].clone()
        recycle_units(model, target, optimizer, {0: torch.tensor([0]), 1: torch.tensor([0])},
                      torch.Generator().manual_seed(8))
        self.assertTrue(torch.equal(untouched_online, model.shared.layers[0].weight[1:]))
        self.assertTrue(torch.equal(untouched_target, target.heads[0].weight[:, 1:]))
        self.assertTrue(torch.equal(moment_before,
                                   optimizer.state[model.shared.layers[0].weight]["exp_avg"][1:]))
        self.assertTrue(torch.equal(step_before, optimizer.state[model.shared.layers[0].weight]["step"]))
        for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            self.assertEqual(optimizer.state[model.shared.layers[0].weight][name][0].abs().sum(), 0)
        # Adjacent incoming reinitialization must not restore the prior layer's zeroed column.
        self.assertEqual(model.shared.layers[1].weight[:, 0].abs().sum(), 0)
        for head, target_head in zip(model.heads, target.heads):
            self.assertEqual(head.weight[:, 0].abs().sum(), 0)
            self.assertEqual(target_head.weight[:, 0].abs().sum(), 0)
            self.assertEqual(optimizer.state[head.weight]["exp_avg"][:, 0].abs().sum(), 0)
        self.assertTrue(torch.equal(model.shared.layers[1].weight[0], target.shared.layers[1].weight[0]))

    def test_cbp_maturity_budget_and_selected_age_reset(self):
        model = VectorQ(3, 4)
        model.add_objectives(("a",))
        target = deepcopy(model)
        optimizer = torch.optim.Adam(model.parameters())
        recycler = NeuronRecycler(model, RecyclingConfig(method="cbp", maturity=2,
                                                          replacement_rate=0.25), 1)
        model.shared.activations = (torch.ones(2, 4), torch.ones(2, 4))
        self.assertIsNone(recycler.step(model, target, optimizer, 1))
        self.assertIsNone(recycler.step(model, target, optimizer, 2))
        event = recycler.step(model, target, optimizer, 3)
        self.assertIsNotNone(event)
        self.assertEqual(recycler.replaced, [1, 1])
        for layer, indices in event["layers"].items():
            self.assertEqual(len(indices), 1)
            self.assertEqual(recycler.ages[int(layer)][indices[0]], 0)
            self.assertEqual(recycler.utilities[int(layer)][indices[0]], 0)

    def test_cbp_age_correction_changes_young_unit_ranking(self):
        models = []
        for age_correction in (False, True):
            model = VectorQ(3, 4)
            model.add_objectives(("a",))
            target = deepcopy(model)
            optimizer = torch.optim.Adam(model.parameters())
            recycler = NeuronRecycler(
                model,
                RecyclingConfig(method="cbp", maturity=0, replacement_rate=0.25,
                                decay=0.99, age_correction=age_correction),
                1,
            )
            recycler.ages[0] = torch.tensor([1, 99, 500, 500])
            recycler.utilities[0] = torch.tensor([0.10, 0.15, 0.50, 0.50])
            recycler.ages[1] = torch.full((4,), 500)
            recycler.utilities[1] = torch.full((4,), 0.50)
            model.shared.activations = (torch.zeros(1, 4), torch.zeros(1, 4))
            event = recycler.step(model, target, optimizer, 1)
            models.append(event["layers"]["0"])
        self.assertEqual(models[0], [0])
        self.assertEqual(models[1], [1])

    def test_redo_period_and_relative_activity(self):
        model = VectorQ(3, 4)
        model.add_objectives(("a",))
        target = deepcopy(model)
        optimizer = torch.optim.Adam(model.parameters())
        recycler = NeuronRecycler(model, RecyclingConfig(method="redo", period=2, threshold=0.1), 1)
        model.shared.activations = (torch.tensor([[0.0, 1.0, 1.0, 1.0]]), torch.ones(1, 4))
        self.assertIsNone(recycler.step(model, target, optimizer, 1))
        self.assertEqual(recycler.step(model, target, optimizer, 2)["layers"], {"0": [0]})

    def test_cbp_outgoing_gate_excludes_unrecovered_units(self):
        model = VectorQ(3, 4)
        model.add_objectives(("a",))
        with torch.no_grad():
            for consumer in (model.shared.layers[1], model.heads[0]):
                consumer.weight.zero_()
                consumer.weight[:, 1] = 1.0
        target = deepcopy(model)
        optimizer = torch.optim.Adam(model.parameters())
        recycler = NeuronRecycler(model, RecyclingConfig(
            method="cbp", maturity=0, replacement_rate=1.0, decay=0.5,
            outgoing_maturity=True, outgoing_fraction=0.5), 1)
        recycler.ages = [torch.ones(4, dtype=torch.long) for _ in range(2)]
        model.shared.activations = (torch.ones(1, 4), torch.ones(1, 4))
        event = recycler.step(model, target, optimizer, 1)
        self.assertEqual(event["layers"], {"0": [1], "1": [1]})
        self.assertEqual(recycler.gate_excluded, [3, 3])

    def test_cbp_adam_gate_uses_incoming_weight_second_moments(self):
        model = VectorQ(3, 4)
        model.add_objectives(("a",))
        target = deepcopy(model)
        optimizer = torch.optim.Adam(model.parameters())
        for layer in model.shared.layers:
            moments = torch.zeros_like(layer.weight)
            moments[1] = 1.0
            optimizer.state[layer.weight] = {"step": torch.tensor(1.0),
                "exp_avg": torch.zeros_like(layer.weight), "exp_avg_sq": moments}
        recycler = NeuronRecycler(model, RecyclingConfig(
            method="cbp", maturity=0, replacement_rate=1.0, decay=0.5,
            adam_maturity=True, adam_fraction=0.5), 1)
        recycler.ages = [torch.ones(4, dtype=torch.long) for _ in range(2)]
        model.shared.activations = (torch.ones(1, 4), torch.ones(1, 4))
        event = recycler.step(model, target, optimizer, 1)
        self.assertEqual(event["layers"], {"0": [1], "1": [1]})
        self.assertEqual(recycler.gate_excluded, [3, 3])

    def test_cbp_retain_moments_keeps_selected_optimizer_state(self):
        model = VectorQ(3, 4)
        model.add_objectives(("a",))
        target = deepcopy(model)
        optimizer = torch.optim.Adam(model.parameters())
        for parameter in model.parameters():
            optimizer.state[parameter] = {"step": torch.tensor(1.0),
                "exp_avg": torch.ones_like(parameter), "exp_avg_sq": torch.full_like(parameter, 2.0)}
        recycler = NeuronRecycler(model, RecyclingConfig(
            method="cbp", maturity=0, replacement_rate=1.0, decay=0.5,
            retain_moments=True), 1)
        recycler.ages = [torch.ones(4, dtype=torch.long) for _ in range(2)]
        model.shared.activations = (torch.ones(1, 4), torch.ones(1, 4))
        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        event = recycler.step(model, target, optimizer, 1)
        self.assertEqual(set(event["layers"]), {"0", "1"})
        for layer in model.shared.layers:
            state = optimizer.state[layer.weight]
            self.assertTrue(torch.equal(state["exp_avg"], torch.ones_like(layer.weight)))
            self.assertTrue(torch.equal(state["exp_avg_sq"], torch.full_like(layer.weight, 2.0)))
            self.assertEqual(state["step"].item(), 1.0)
        self.assertFalse(torch.equal(model.shared.layers[0].weight, before["shared.layers.0.weight"]))

    def test_cbp_recovery_histogram_and_candidate_counters(self):
        model = VectorQ(3, 4)
        model.add_objectives(("a",))
        with torch.no_grad():
            for consumer in (model.shared.layers[1], model.heads[0]):
                consumer.weight.zero_()
                consumer.weight[:, 1] = 1.0
        target = deepcopy(model)
        optimizer = torch.optim.Adam(model.parameters())
        for layer in model.shared.layers:
            optimizer.state[layer.weight] = {
                "step": torch.tensor(1.0), "exp_avg": torch.zeros_like(layer.weight),
                "exp_avg_sq": torch.ones_like(layer.weight),
            }
        recycler = NeuronRecycler(model, RecyclingConfig(
            method="cbp", maturity=0, replacement_rate=0.0, decay=0.5,
            outgoing_maturity=True, outgoing_fraction=0.5,
            adam_maturity=True, adam_fraction=0.5), 1)
        model.shared.activations = (torch.ones(1, 4), torch.ones(1, 4))
        self.assertIsNone(recycler.step(model, target, optimizer, 1))
        self.assertEqual(recycler.age_eligible_counts, [4, 4])
        self.assertEqual(recycler.candidate_pool_counts, [1, 1])
        self.assertEqual(recycler.gate_excluded, [3, 3])
        histogram = recycler.describe()["recovery_age_histogram"]
        for layer in range(2):
            self.assertEqual(sum(histogram["categories"]["outgoing_nonzero"][layer]), 1)
            self.assertEqual(sum(histogram["categories"]["outgoing_threshold"][layer]), 1)
            self.assertEqual(sum(histogram["categories"]["outgoing_median"][layer]), 1)
            self.assertEqual(sum(histogram["categories"]["adam_median"][layer]), 4)
        restored = NeuronRecycler(model, RecyclingConfig(
            method="cbp", maturity=0, replacement_rate=0.0), 1)
        restored.load_state_dict(recycler.state_dict())
        self.assertEqual(restored.describe()["recovery_age_histogram"],
                         recycler.describe()["recovery_age_histogram"])


class EndToEndDiagnosticTests(unittest.TestCase):
    def test_three_methods_run_and_reproduce_without_research_claims(self):
        config = ProbeConfig(steps_per_stage=30, eval_interval=15, batch_size=4,
                             warmup=4, width=8, replay_capacity=30)
        for method in ("none", "redo", "cbp"):
            with self.subTest(method=method):
                trial = replace(config, recycling=RecyclingConfig(
                    method=method, period=5, threshold=0.1, replacement_rate=0.1, maturity=2))
                first, second = run(trial), run(trial)
                first.pop("wall_seconds")
                second.pop("wall_seconds")
                self.assertEqual(first, second)
                json.dumps(first, allow_nan=False)
                self.assertEqual(first["environment_steps"], 90)
                self.assertEqual(first["gradient_updates"], 81)
                self.assertEqual(first["purpose"], "diagnostic_tree_core3_style")
                self.assertEqual(len(first["results"]), 3)
                self.assertEqual(len(first["results"][0]["curve"]), 3)
                self.assertEqual(first["results"][0]["known_ids"], ["food", "safety"])
                self.assertIsNone(first["results"][0]["curve"][0]["evaluation"]["cross_stage"]["mean_regret"])
                if method == "cbp":
                    self.assertGreater(sum(first["recycling"]["replaced_per_layer"]), 0)

    def test_invalid_budgets_are_rejected(self):
        with self.assertRaises(ValueError):
            run(ProbeConfig(steps_per_stage=31))
        with self.assertRaises(ValueError):
            ProbeConfig(batch_size=100, replay_capacity=10)
        with self.assertRaises(ValueError):
            RecyclingConfig(replacement_rate=float("nan"))
        with self.assertRaises(ValueError):
            RecyclingConfig(age_correction="yes")
        with self.assertRaises(ValueError):
            RecyclingConfig(outgoing_maturity="yes")
        with self.assertRaises(ValueError):
            RecyclingConfig(adam_fraction=-1.0)
        with self.assertRaises(ValueError):
            RecyclingConfig(retain_moments=1)


if __name__ == "__main__":
    unittest.main()
