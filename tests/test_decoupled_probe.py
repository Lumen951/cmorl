from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch

from cmorl.decoupled_probe import _selection_generator, _selection_record, apply_operation
from cmorl.networks import VectorQ
from cmorl.plasticity import NeuronRecycler, RecyclingConfig, select_from_plan


def small_model():
    torch.manual_seed(4)
    model = VectorQ(3, 4)
    model.add_objectives(("a",))
    return model


def seeded_optimizer(model):
    optimizer = torch.optim.Adam(model.parameters(), amsgrad=True)
    sum(parameter.square().sum() for parameter in model.parameters()).backward()
    optimizer.step()
    optimizer.zero_grad()
    return optimizer


class DecoupledPlanningTests(unittest.TestCase):
    def test_budget_follows_declared_age_pool_and_gate_only_filters_candidates(self):
        model = small_model()
        with torch.no_grad():
            for consumer in (model.shared.layers[1], model.heads[0]):
                consumer.weight.zero_()
                consumer.weight[:, 1] = 1.0
        model.shared.activations = (torch.ones(1, 4), torch.ones(1, 4))
        optimizer = seeded_optimizer(deepcopy(model))
        base = NeuronRecycler(model, RecyclingConfig(
            method="cbp", decoupled=True, maturity=1, replacement_rate=0.5), 11)
        gated = NeuronRecycler(model, RecyclingConfig(
            method="cbp", decoupled=True, maturity=1, replacement_rate=0.5,
            outgoing_maturity=True, outgoing_fraction=0.5), 11)
        for recycler in (base, gated):
            recycler.ages = [torch.ones(4, dtype=torch.long) for _ in range(2)]
            recycler.utilities = [torch.zeros(4) for _ in range(2)]
        rng_before = base.generator.get_state().clone()
        base_plan = base.plan_step(model, optimizer)[0]
        gated_plan = gated.plan_step(model, optimizer)[0]
        self.assertTrue(torch.equal(rng_before, base.generator.get_state()))
        self.assertEqual(base_plan["pool_count"], 4)
        self.assertEqual(gated_plan["pool_count"], 4)
        self.assertEqual(base_plan["planned_count"], 2)
        self.assertEqual(gated_plan["planned_count"], 2)
        self.assertEqual(base_plan["candidate_count"], 4)
        self.assertEqual(gated_plan["candidate_count"], 1)
        self.assertEqual(gated_plan["gate_excluded_count"], 3)
        self.assertEqual(base_plan["budget_before"], 0.0)
        self.assertEqual(gated_plan["budget_before"], 0.0)
        self.assertEqual(base_plan["budget_after"], 0.0)
        self.assertEqual(gated_plan["budget_after"], 0.0)
        self.assertEqual(gated_plan["shortfall"], 1)
        event = gated._step_decoupled(model, deepcopy(model), optimizer, 1)
        self.assertEqual(event["accounting"]["0"]["planned_count"], 2)
        self.assertEqual(event["accounting"]["0"]["executed_count"], 1)
        self.assertEqual(event["accounting"]["0"]["shortfall"], 1)
        self.assertEqual(gated.budgets[0], 0.0)

    def test_random_selection_is_reproducible_and_does_not_consume_model_rng(self):
        plan = dict(candidate_indices=torch.arange(10, dtype=torch.long),
                    candidate_scores=torch.zeros(10))
        first = select_from_plan(plan, 4, "random", torch.Generator().manual_seed(123))
        second = select_from_plan(plan, 4, "random", torch.Generator().manual_seed(123))
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(len(first), 4)
        self.assertEqual(select_from_plan(plan, 4, "utility").tolist(), [0, 1, 2, 3])
        self.assertNotEqual(_selection_generator(1, 4, 2)[0], _selection_generator(2, 4, 2)[0])
        self.assertNotEqual(_selection_generator(1, 4, 2)[0], _selection_generator(1, 5, 2)[0])
        self.assertNotEqual(_selection_generator(1, 4, 2)[0], _selection_generator(1, 4, 3)[0])

    def test_state_dict_restores_budget_accounting_and_selection_rng(self):
        model = small_model()
        optimizer = torch.optim.Adam(model.parameters())
        config = RecyclingConfig(method="cbp", decoupled=True, maturity=0,
                                 replacement_rate=0.5, selection_policy="random")
        recycler = NeuronRecycler(model, config, 5)
        recycler.ages = [torch.ones(4, dtype=torch.long) for _ in range(2)]
        recycler.utilities = [torch.zeros(4) for _ in range(2)]
        recycler.budgets[0] = 0.25
        model.shared.activations = (torch.ones(1, 4), torch.ones(1, 4))
        plan = recycler.plan_step(model, optimizer)[0]
        state = recycler.state_dict()
        restored = NeuronRecycler(deepcopy(model), config, 5)
        restored.load_state_dict(state)
        self.assertEqual(restored.planned_counts, recycler.planned_counts)
        self.assertEqual(restored.executed_counts, recycler.executed_counts)
        self.assertEqual(restored.budgets, recycler.budgets)
        self.assertTrue(torch.equal(restored.selection_generator.get_state(),
                                    recycler.selection_generator.get_state()))
        p1 = dict(candidate_indices=plan["candidate_indices"],
                  candidate_scores=plan["candidate_scores"])
        self.assertTrue(torch.equal(
            select_from_plan(p1, 2, "random", recycler.selection_generator),
            select_from_plan(p1, 2, "random", restored.selection_generator)))

    def test_selection_record_reports_stable_tie_count_and_rule(self):
        plan = dict(candidate_indices=torch.arange(5, dtype=torch.long),
                    candidate_scores=torch.tensor([1.0, 2.0, 2.0, 2.0, 0.0]))
        record = _selection_record(plan, 2, "utility", torch.tensor([1, 2]))
        self.assertEqual(record["selection_rule"], "stable_index_ascending")
        self.assertEqual(record["boundary_score_tie_count"], 1)
        # Selecting the first of three tied best scores leaves two boundary ties.
        record = _selection_record(plan, 3, "utility", torch.tensor([1, 2, 3]))
        self.assertEqual(record["boundary_score_tie_count"], 3)
        random_record = _selection_record(plan, 2, "random", torch.tensor([0, 4]))
        self.assertIsNone(random_record["boundary_score_tie_count"])


class DecoupledOperationTests(unittest.TestCase):
    def setUp(self):
        self.model = small_model()
        self.optimizer = seeded_optimizer(self.model)
        self.indices = torch.tensor([0, 2], dtype=torch.long)
        self.proposal = (torch.full((4, 13), 7.0), torch.full((4,), 8.0))

    def fresh(self):
        model = deepcopy(self.model)
        optimizer = torch.optim.Adam(model.parameters(), amsgrad=True)
        optimizer.load_state_dict(deepcopy(self.optimizer.state_dict()))
        return model, optimizer

    def state_snapshot(self, model, optimizer):
        parameters = [p.detach().clone() for p in model.parameters()]
        moments = {id(p): {name: value.detach().clone()
                           for name, value in optimizer.state.get(p, {}).items()
                           if torch.is_tensor(value)}
                   for p in model.parameters()}
        return parameters, moments

    def q_output(self, model):
        with torch.no_grad():
            return model(torch.ones(3, 3), torch.zeros(3, 2), torch.ones(3, 1))

    def test_none_and_state_only_share_output_and_state_only_preserves_parameters(self):
        base, _ = self.fresh()
        none_model, _ = self.fresh()
        state_model, state_opt = self.fresh()
        before_weight = base.shared.layers[0].weight.detach().clone()
        apply_operation(SimpleNamespace(q=none_model), 0, self.indices, "none", self.proposal)
        apply_operation(SimpleNamespace(q=state_model, q_optimizer=state_opt), 0,
                        self.indices, "state_only", self.proposal)
        self.assertTrue(torch.equal(self.q_output(base), self.q_output(none_model)))
        self.assertTrue(torch.equal(self.q_output(none_model), self.q_output(state_model)))
        self.assertTrue(torch.equal(before_weight, state_model.shared.layers[0].weight))
        original_params = dict(self.model.named_parameters())
        state_params = dict(state_model.named_parameters())
        for name, parameter, dimension in (
                ("shared.layers.0.weight", state_model.shared.layers[0].weight, 0),
                ("shared.layers.0.bias", state_model.shared.layers[0].bias, 0),
                ("shared.layers.1.weight", state_model.shared.layers[1].weight, 1)):
            state = state_opt.state[parameter]
            step = self.optimizer.state[original_params[name]]['step'].clone()
            self.assertTrue(torch.equal(step, state['step']))
            for name in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
                self.assertEqual(state[name].index_select(dimension,
                                                          self.indices).abs().sum(), 0)
        original = self.optimizer.state[self.model.shared.layers[0].weight]['exp_avg']
        restored = state_opt.state[state_model.shared.layers[0].weight]['exp_avg']
        self.assertTrue(torch.equal(original[1], restored[1]))

    def test_parameter_operations_share_output_and_leave_moments_untouched(self):
        base, _ = self.fresh()
        param_model, param_opt = self.fresh()
        both_model, both_opt = self.fresh()
        apply_operation(SimpleNamespace(q=param_model, q_optimizer=param_opt), 0,
                        self.indices, "parameters_only", self.proposal)
        apply_operation(SimpleNamespace(q=both_model, q_optimizer=both_opt), 0,
                        self.indices, "both", self.proposal)
        self.assertFalse(torch.equal(self.q_output(base), self.q_output(param_model)))
        self.assertTrue(torch.equal(self.q_output(param_model), self.q_output(both_model)))
        self.assertTrue(torch.equal(param_model.shared.layers[0].weight[0],
                                    torch.full((13,), 7.0)))
        self.assertTrue(torch.equal(param_model.shared.layers[0].bias[2], torch.tensor(8.0)))
        self.assertEqual(param_model.shared.layers[1].weight[:, [0, 2]].abs().sum(), 0)
        original_w0 = self.optimizer.state[self.model.shared.layers[0].weight]['exp_avg']
        kept_w0 = param_opt.state[param_model.shared.layers[0].weight]['exp_avg']
        cleared_w0 = both_opt.state[both_model.shared.layers[0].weight]['exp_avg']
        self.assertTrue(torch.equal(original_w0[[0, 2]], kept_w0[[0, 2]]))
        self.assertEqual(cleared_w0[[0, 2]].abs().sum(), 0)
        original_w1 = self.optimizer.state[self.model.shared.layers[1].weight]['exp_avg']
        kept_w1 = param_opt.state[param_model.shared.layers[1].weight]['exp_avg']
        cleared_w1 = both_opt.state[both_model.shared.layers[1].weight]['exp_avg']
        self.assertTrue(torch.equal(original_w1[:, [0, 2]], kept_w1[:, [0, 2]]))
        self.assertEqual(cleared_w1[:, [0, 2]].abs().sum(), 0)
        # Unselected parameter rows remain unchanged under parameter-only refresh.
        self.assertTrue(torch.equal(param_model.shared.layers[0].weight[1],
                                    base.shared.layers[0].weight[1]))


if __name__ == '__main__':
    unittest.main()
