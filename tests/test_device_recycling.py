from copy import deepcopy
from math import sqrt
import unittest

import torch
from torch import nn

from cmorl.networks import FTNVectorQ, RewardModel, VectorQ
from cmorl.plasticity import NeuronRecycler, RecyclingConfig, recycle_units


MPS_AVAILABLE = torch.backends.mps.is_available()


def network_factories():
    return (lambda: VectorQ(3, 4), lambda: FTNVectorQ(4), lambda: RewardModel(3, 4))


class DynamicHeadDeviceTests(unittest.TestCase):
    def check_heads(self, device, dtype):
        for factory in network_factories():
            model = factory()
            model.add_objectives(("a",))
            model.to(device=device, dtype=dtype)
            old_head = model.heads[0]
            rng_state = torch.random.get_rng_state()
            expected = nn.Linear(4, 2 if isinstance(model, FTNVectorQ) else 1, device="cpu")
            expected_rng = torch.random.get_rng_state()
            torch.random.set_rng_state(rng_state)
            added = model.add_objectives(("a", "b"))
            self.assertIs(model.heads[0], old_head)
            self.assertEqual([id(p) for p in added], [id(p) for p in model.heads[1].parameters()])
            self.assertTrue(torch.equal(torch.random.get_rng_state(), expected_rng))
            for actual, reference in zip(model.heads[1].parameters(), expected.parameters()):
                self.assertEqual(actual.device.type, device)
                self.assertEqual(actual.dtype, dtype)
                self.assertTrue(torch.equal(actual.cpu(), reference.to(dtype=dtype)))

    def test_cpu_head_expansion_preserves_rng_and_matches_trunk_dtype(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                self.check_heads("cpu", dtype)

    @unittest.skipUnless(MPS_AVAILABLE, "MPS is unavailable")
    def test_mps_head_expansion_uses_cpu_initialization(self):
        self.check_heads("mps", torch.float32)

    def check_ftn_backward(self, device):
        model = FTNVectorQ(4).to(device)
        model.add_objectives(("a", "b"))
        model.add_objectives(("a", "b", "c"))
        # Positive hidden values ensure the gradient also exercises the shared trunk.
        with torch.no_grad():
            for layer in model.shared.layers:
                layer.weight.fill_(0.1)
                layer.bias.fill_(0.2)
            for head in model.heads:
                head.weight.fill_(0.1)
        state = torch.tensor([[0.0, 0.0], [1.0, 0.0]], device=device)
        action = torch.tensor([[1.0, 0.0], [0.0, 1.0]], device=device)
        preference = torch.tensor([[0.2, 0.3, 0.5], [0.5, 0.3, 0.2]], device=device)
        values = model(state, action, preference)
        self.assertEqual(values.shape, (2, 3))
        self.assertEqual(values.device.type, device)
        values.sum().backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertEqual(parameter.grad.device.type, device)
            self.assertTrue(torch.isfinite(parameter.grad).all().item())
        self.assertGreater(model.shared.layers[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.preference_encoder.weight_ih_l0.grad.abs().sum().item(), 0)

    def test_ftn_cpu_forward_backward(self):
        self.check_ftn_backward("cpu")

    @unittest.skipUnless(MPS_AVAILABLE, "MPS is unavailable")
    def test_ftn_mps_forward_backward(self):
        self.check_ftn_backward("mps")


class RecyclingDeviceTests(unittest.TestCase):
    def check_recycling_slices(self, device):
        torch.manual_seed(3)
        model = FTNVectorQ(4).to(device)
        model.add_objectives(("a", "b"))
        optimizer = torch.optim.Adam(model.parameters(), amsgrad=True)
        # Populate actual optimizer states independently of forward activation sparsity.
        sum(parameter.square().sum() for parameter in model.parameters()).backward()
        optimizer.step()
        target = deepcopy(model).requires_grad_(False)
        with torch.no_grad():
            for parameter in target.parameters():
                parameter.add_(0.3)
        parameters = dict(model.named_parameters())
        before = {name: parameter.detach().cpu().clone() for name, parameter in parameters.items()}
        target_before = {name: p.detach().cpu().clone() for name, p in target.named_parameters()}
        moments_before = {
            name: {key: value.cpu().clone() for key, value in optimizer.state[p].items()}
            for name, p in parameters.items()
        }
        expected = deepcopy(before)
        changed = {name: torch.zeros_like(p, dtype=torch.bool) for name, p in before.items()}
        selections = {0: torch.tensor([1]), 1: torch.tensor([2]), 3: torch.tensor([0])}
        expected_generator = torch.Generator(device="cpu").manual_seed(8)
        # Reference the original CPU draw order, including adjacent incoming resets.
        for layer, indices in selections.items():
            weight, bias = f"shared.layers.{layer}.weight", f"shared.layers.{layer}.bias"
            bound = 1 / sqrt(expected[weight].shape[1])
            expected[weight][indices] = torch.empty(len(indices), expected[weight].shape[1]).uniform_(
                -bound, bound, generator=expected_generator
            )
            expected[bias][indices] = torch.empty(len(indices)).uniform_(
                -bound, bound, generator=expected_generator
            )
            changed[weight][indices] = True
            changed[bias][indices] = True
        for layer, indices in selections.items():
            consumers = ([f"shared.layers.{layer + 1}.weight"] if layer < 3 else
                         [f"heads.{index}.weight" for index in range(2)])
            for name in consumers:
                expected[name][:, indices] = 0
                changed[name][:, indices] = True
        generator = torch.Generator(device="cpu").manual_seed(8)
        global_rng = torch.random.get_rng_state()
        recycle_units(model, target, optimizer, selections, generator)
        self.assertTrue(torch.equal(global_rng, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(generator.get_state(), expected_generator.get_state()))
        target_parameters = dict(target.named_parameters())
        for name, parameter in parameters.items():
            with self.subTest(device=device, parameter=name):
                self.assertTrue(torch.equal(parameter.cpu(), expected[name]))
                expected_target = target_before[name]
                expected_target[changed[name]] = expected[name][changed[name]]
                self.assertTrue(torch.equal(target_parameters[name].cpu(), expected_target))
                for key, value in optimizer.state[parameter].items():
                    expected_moment = moments_before[name][key]
                    if key != "step":
                        expected_moment[changed[name]] = 0
                    self.assertTrue(torch.equal(value.cpu(), expected_moment), key)

    def test_cpu_replacement_draw_order_and_all_slices_are_unchanged(self):
        self.check_recycling_slices("cpu")

    @unittest.skipUnless(MPS_AVAILABLE, "MPS is unavailable")
    def test_mps_replacement_target_and_adam_slices(self):
        self.check_recycling_slices("mps")

    def check_selection_and_restore(self, device):
        for method in ("redo", "cbp"):
            with self.subTest(device=device, method=method):
                model = VectorQ(3, 4).to(device)
                model.add_objectives(("a", "b"))
                with torch.no_grad():
                    for parameter in model.parameters():
                        parameter.fill_(0.5)
                target = deepcopy(model)
                optimizer = torch.optim.Adam(model.parameters())
                config = RecyclingConfig(method=method, period=1, threshold=0.1,
                                         maturity=0, replacement_rate=0.25, decay=0.5)
                recycler = NeuronRecycler(model, config, 7)
                model.shared.activations = tuple(
                    torch.tensor([[0.0, 1.0, 1.0, 1.0]], device=device)
                    for _ in model.shared.layers
                )
                event = recycler.step(model, target, optimizer, 1)
                self.assertEqual(event["layers"], {"0": [0], "1": [0]})
                self.assertEqual(recycler.replaced, [1, 1])
                for age, utility in zip(recycler.ages, recycler.utilities):
                    self.assertEqual(age.device.type, "cpu")
                    self.assertEqual(utility.device.type, "cpu")
                    self.assertEqual(age[0].item(), 0)
                    self.assertEqual(utility[0].item(), 0)
                torch.testing.assert_close(torch.tensor(recycler.last_scores),
                                           torch.tensor([[0.0, 4 / 3, 4 / 3, 4 / 3]] * 2))
                state = deepcopy(recycler.state_dict())
                # Simulate a checkpoint loaded with map_location set to the model device.
                state["ages"] = [value.to(device) for value in state["ages"]]
                state["utilities"] = [value.to(device) for value in state["utilities"]]
                state["rng_state"] = state["rng_state"].to(device)
                restored = NeuronRecycler(model, config, 999)
                restored.load_state_dict(state)
                for original, loaded in zip(recycler.ages + recycler.utilities,
                                            restored.ages + restored.utilities):
                    self.assertEqual(loaded.device.type, "cpu")
                    self.assertTrue(torch.equal(original, loaded))
                self.assertEqual(restored.budgets, recycler.budgets)
                self.assertEqual(restored.replaced, recycler.replaced)
                self.assertEqual(restored.last_scores, recycler.last_scores)
                self.assertEqual(restored.generator.device.type, "cpu")
                self.assertTrue(torch.equal(restored.generator.get_state(), recycler.generator.get_state()))
                state["ages"][0].fill_(99)
                self.assertEqual(restored.ages[0][0].item(), 0)
                model_copy, target_copy = deepcopy(model), deepcopy(target)
                expected_next = recycler.step(model, target, optimizer, 2)
                # Loaded state must remain usable for further CPU selections and draws.
                self.assertEqual(restored.step(model_copy, target_copy,
                                               torch.optim.Adam(model_copy.parameters()), 2), expected_next)
                self.assertTrue(torch.equal(restored.generator.get_state(), recycler.generator.get_state()))

    def test_cpu_selection_statistics_and_checkpoint_restore(self):
        self.check_selection_and_restore("cpu")

    @unittest.skipUnless(MPS_AVAILABLE, "MPS is unavailable")
    def test_mps_selection_statistics_and_checkpoint_restore(self):
        self.check_selection_and_restore("mps")


if __name__ == "__main__":
    unittest.main()
