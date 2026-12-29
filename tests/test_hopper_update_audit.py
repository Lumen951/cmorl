"""Unit checks for per-request gradient shares and single-update counterfactuals."""
import math
import unittest

import numpy as np
from copy import deepcopy

import torch

from cmorl import hopper_update_audit as audit
from cmorl.hopper_policy import PreferenceActor
from cmorl.hopper_trainer import VectorCritic
from cmorl.mo_hopper_v2 import task_preference


def build(seed=7, hidden=16):
    torch.manual_seed(seed)
    policy = PreferenceActor(hidden_dim=hidden, layers=2)
    critic = VectorCritic(obs_dim=11, action_dim=3, preference_dim=5,
                          num_objectives=5, hidden_dim=hidden, layers=2)
    return policy, critic


def twin(policy):
    copy = PreferenceActor(hidden_dim=policy.meta["hidden_dim"], layers=policy.meta["layers"])
    copy.load_state_dict(policy.state_dict())
    return copy


def sample(size=24, seed=11):
    generator = torch.Generator().manual_seed(seed)
    obs = torch.randn(size, 11, generator=generator)
    names = [audit.REQUESTS[index % len(audit.REQUESTS)] for index in range(size)]
    preference = torch.stack([torch.as_tensor(task_preference(name)) for name in names])
    return obs, preference


class GradientTests(unittest.TestCase):
    def test_request_masks_split_every_row(self):
        _, preference = sample()
        masks = audit.request_masks(preference)
        self.assertEqual([int(masks[name].sum()) for name in audit.REQUESTS], [8, 8, 8])
        with self.assertRaises(ValueError):
            audit.request_masks(torch.zeros(4, 5))
        with self.assertRaises(ValueError):
            audit.request_masks(torch.as_tensor(task_preference("J")).expand(3, -1).clone())

    def test_shares_rebuild_the_trainer_gradient(self):
        policy, critic = build()
        obs, preference = sample()
        shares, total = audit.loss_gradients(policy, critic, obs, preference)
        value = (critic(obs, policy(obs, preference), preference) * preference).sum(dim=-1)
        (-value.mean()).backward()
        expected = [parameter.grad.detach().clone() for parameter in policy.parameters()]
        self.assertLess(max(float((a - b).abs().max()) for a, b in zip(total, expected)), 1e-6)
        self.assertTrue(all(audit.norm(shares[name]) > 0 for name in audit.REQUESTS))
        self.assertLess(audit.norm(shares["A"]), audit.norm(total))

    def test_task_loss_is_the_negative_scalar_value(self):
        policy, critic = build()
        obs, _ = sample(6)
        loss = audit.task_loss(critic, policy, obs, "B")
        with torch.no_grad():
            preference = torch.as_tensor(task_preference("B")).expand(obs.shape[0], -1)
            expected = -(critic(obs, policy(obs, preference), preference) * preference)
            expected = expected.sum(dim=-1).mean()
        self.assertAlmostEqual(float(loss), float(expected), places=6)

    def test_average_balances_the_requests(self):
        parts = [[torch.tensor([2.0])], [torch.tensor([4.0])], [torch.tensor([6.0])]]
        self.assertEqual(float(audit.average(parts)[0]), 4.0)
        with self.assertRaises(ValueError):
            audit.average([])

    def test_cosine_handles_alignment_orthogonality_and_zero(self):
        aligned = audit.cosine([torch.tensor([1.0, 2.0])], [torch.tensor([2.0, 4.0])])
        self.assertAlmostEqual(aligned, 1.0, places=6)
        orthogonal = audit.cosine([torch.tensor([1.0, 0.0])], [torch.tensor([0.0, 3.0])])
        self.assertAlmostEqual(orthogonal, 0.0, places=6)
        self.assertTrue(math.isnan(audit.cosine([torch.zeros(2)], [torch.tensor([1.0, 1.0])])))
        with self.assertRaises(ValueError):
            audit.inner([torch.zeros(2)], [torch.zeros(3)])

    def test_projection_keeps_or_removes_only_the_conflict(self):
        reference = [torch.tensor([1.0, 0.0])]
        kept, ratio = audit.projected(reference, [torch.tensor([1.0, 1.0])])
        self.assertEqual(ratio, 1.0)
        self.assertTrue(torch.equal(kept[0], torch.tensor([1.0, 1.0])))
        kept, ratio = audit.projected([torch.tensor([1.0, 1.0])], [torch.tensor([1.0, -1.0])])
        self.assertEqual(ratio, 1.0)
        moved, ratio = audit.projected(reference, [torch.tensor([-1.0, 1.0])])
        self.assertAlmostEqual(float(moved[0][0]), 0.0, places=6)
        self.assertAlmostEqual(float(moved[0][1]), 1.0, places=6)
        self.assertAlmostEqual(ratio, 2 ** -0.5, places=6)
        kept, ratio = audit.projected([torch.zeros(2)], [torch.tensor([1.0, 1.0])])
        self.assertEqual(ratio, 1.0)


class UpdateTests(unittest.TestCase):
    def stepped(self):
        policy, critic = build()
        obs, preference = sample()
        optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
        _, total = audit.loss_gradients(policy, critic, obs, preference)
        for parameter, gradient in zip(policy.parameters(), total):
            parameter.grad = gradient.clone()
        optimizer.step()
        return policy, critic, obs, preference, deepcopy(optimizer.state_dict()), total

    def test_adam_step_replays_a_saved_state_and_keeps_momentum(self):
        policy, _, _, _, state, total = self.stepped()
        first, second = twin(policy), twin(policy)
        audit.adam_step(first, total, deepcopy(state))
        audit.adam_step(second, total, deepcopy(state))
        for left, right in zip(first.parameters(), second.parameters()):
            self.assertTrue(torch.equal(left, right))
        moved = max(float((left - right).abs().max())
                    for left, right in zip(first.parameters(), policy.parameters()))
        self.assertGreater(moved, 0.0)
        idle = twin(policy)
        audit.adam_step(idle, [torch.zeros_like(value) for value in policy.parameters()],
                        deepcopy(state))
        drift = max(float((left - right).abs().max())
                    for left, right in zip(idle.parameters(), policy.parameters()))
        self.assertGreater(drift, 0.0)

    def test_counterfactual_drops_one_request(self):
        policy, critic, obs, preference, state, _ = self.stepped()
        base = twin(policy)
        original, dropped = twin(base), twin(base)
        audit.counterfactual(original, critic, obs, preference, deepcopy(state))
        audit.counterfactual(dropped, critic, obs, preference, deepcopy(state), drop="A")
        self.assertFalse(torch.equal(next(original.parameters()).detach(),
                                     next(dropped.parameters()).detach()))
        with self.assertRaises(ValueError):
            audit.counterfactual(twin(base), critic, obs, preference, deepcopy(state), drop="J")

    def test_rescaled_matches_the_requested_length(self):
        before = [torch.zeros(4)]
        after = [torch.ones(4)]
        self.assertAlmostEqual(audit.norm([after[0] - before[0]]), 2.0, places=6)
        moved, factor = audit.rescaled(before, after, 1.0)
        self.assertAlmostEqual(audit.norm(moved), 1.0, places=6)
        self.assertAlmostEqual(factor, 0.5, places=6)
        self.assertEqual(audit.rescaled(before, after, 0.0), (None, 0.0))
        self.assertEqual(audit.rescaled(before, before, 1.0), (None, 0.0))

    def test_displacement_reports_layers(self):
        policy, _ = build(hidden=8)
        names = [name for name, _ in policy.named_parameters()]
        before = [torch.zeros_like(value) for value in policy.parameters()]
        after = [torch.zeros_like(value) for value in policy.parameters()]
        after[0] = torch.ones_like(after[0])
        result = audit.displacement(before, after, names)
        self.assertEqual(names[0], "net.0.weight")
        self.assertAlmostEqual(result["hidden1"], float(after[0].numel()) ** 0.5, places=6)
        self.assertEqual((result["hidden2"], result["output"]), (0.0, 0.0))
        self.assertEqual(result["all"], result["hidden1"])

    def test_assign_restores_parameters(self):
        policy, _ = build()
        before = [parameter.detach().clone() for parameter in policy.parameters()]
        with torch.no_grad():
            for parameter in policy.parameters():
                parameter.add_(1.0)
        audit.assign(policy, before)
        for parameter, value in zip(policy.parameters(), before):
            self.assertTrue(torch.equal(parameter.detach(), value))


class MemoryAndBranchTests(unittest.TestCase):
    def test_reservoir_keeps_identity_for_each_slot(self):
        reservoir = audit.Reservoir(size=4, obs_dim=2, seed=3)
        for value in range(10):
            reservoir.add([float(value), 0.0], transfer_id=100 + value)
        self.assertEqual(reservoir.available, 4)
        self.assertEqual(len(set(reservoir.ids.tolist())), 4)
        self.assertTrue(all(value >= 100 for value in reservoir.ids.tolist()))

    def test_state_memory_parts_are_disjoint_and_exclude_ids(self):
        memory = audit.StateMemory(("A", "B", "C"), obs_dim=2, per_task=8, seed=5,
                                   reference_fraction=0.5)
        for index in range(8):
            memory.add("A", [float(index), 1.0], transfer_id=100 + index)
        self.assertEqual(memory.counts()["A"], {"reference": 4, "verify": 4, "seen": 8})
        rng = np.random.default_rng(7)
        ref_ids = set(memory.slots["A"].ids[:4].tolist())
        verify_ids = set(memory.slots["A"].ids[4:].tolist())
        self.assertFalse(ref_ids & verify_ids)
        for _ in range(20):
            reference = memory.sample("A", 2, rng)
            verification = memory.sample_verify("A", 2, rng)
            self.assertTrue(set(reference[:, 0].long().tolist()) <= {x - 100 for x in ref_ids})
            self.assertTrue(set(verification[:, 0].long().tolist()) <= {x - 100 for x in verify_ids})
        excluded = set(memory.slots["A"].ids[:4].tolist()) | {memory.slots["A"].ids[4]}
        kept = memory.sample_verify("A", 10, rng, exclude_ids=excluded)
        self.assertLessEqual(kept.shape[0], 3)
        with self.assertRaises(ValueError):
            memory.sample_verify("A", 1, rng, exclude_ids=set(memory.slots["A"].ids.tolist()))
        with self.assertRaises(ValueError):
            memory.add("J", [0.0, 0.0])

    def test_branches_cover_eight_candidates_and_preserve_state(self):
        policy, critic = build()
        obs, preference = sample()
        optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
        shares, total = audit.loss_gradients(policy, critic, obs, preference)
        for parameter, gradient in zip(policy.parameters(), total):
            parameter.grad = gradient.clone()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        before = [parameter.detach().clone() for parameter in policy.parameters()]
        state = deepcopy(optimizer.state_dict())
        original_state = deepcopy(state)
        scratch = twin(policy)
        moved = twin(policy)
        audit.assign(moved, before)
        audit.adam_step(moved, total, deepcopy(state))
        after = [parameter.detach().clone() for parameter in moved.parameters()]
        candidates, factors = audit.branches(
            scratch, before, after, shares, total, state
        )
        self.assertEqual(set(candidates), set(audit.COUNTERFACTUALS))
        self.assertEqual(len(candidates), 8)
        for left, right in zip(candidates["skip"], before):
            self.assertTrue(torch.equal(left, right))
        for left, right in zip(candidates["original"], after):
            self.assertTrue(torch.equal(left, right))
        length = audit.norm([a - b for a, b in zip(after, before)])
        for task in audit.REQUESTS:
            self.assertFalse(torch.equal(candidates[f"drop_{task}"][0],
                                         candidates["original"][0]))
            matched = candidates[f"drop_{task}_matched"]
            self.assertIsNotNone(matched)
            self.assertAlmostEqual(
                audit.norm([a - b for a, b in zip(matched, before)]), length, places=5
            )
            self.assertGreater(factors[f"drop_{task}_matched"], 0.0)
        for key, value in original_state["state"].items():
            for name, tensor in value.items():
                if isinstance(tensor, torch.Tensor):
                    self.assertTrue(torch.equal(tensor, state["state"][key][name]))

    def test_positions_are_strict_and_sorted(self):
        self.assertEqual(audit.positions([20, 10, 10], steps=30, audit_from=9), [10, 20])
        with self.assertRaises(ValueError):
            audit.positions([], steps=30, audit_from=9)
        with self.assertRaises(ValueError):
            audit.positions([5], steps=30, audit_from=9)
        with self.assertRaises(ValueError):
            audit.positions([31], steps=30, audit_from=9)
