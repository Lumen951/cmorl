"""Check intervention identity, training-data boundary, and native fitting budget."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import unittest

import torch
from torch.nn import functional as F

from cmorl.avalanche_diagnostics import _diagnostic_rng, _digest
from cmorl.core3_probe import ProbeConfig, TreeAgent
from cmorl.ftn import FTN_SCHEDULE
from cmorl.plasticity import RecyclingConfig
from cmorl.refresh_probe import (
    branches_for_layer, classify, diagnose, fit_branch, select,
)


def fixture():
    with _diagnostic_rng(117):
        agent = TreeAgent(255, replace(ProbeConfig(), environment='ftn7', width=8,
            recycling=RecyclingConfig(method='cbp', replacement_rate=.5, maturity=0)))
        agent.start_stage(FTN_SCHEDULE[0])
        sum(p.square().sum() for p in agent.q.parameters()).backward()
        agent.q_optimizer.step()
        agent.q_optimizer.zero_grad(set_to_none=True)
        states = agent.states([i % 15 for i in range(512)])
        actions = agent.actions([i % 2 for i in range(512)])
        weights = torch.full((512, 2), .5)
        with torch.no_grad():
            targets = agent.q(states, actions, weights) + .1
        return agent, (states, actions, weights, targets)


class RefreshProbeTests(unittest.TestCase):
    def test_proxy_labels_and_ambiguous_zero_signal(self):
        self.assertEqual(classify(.01, .01, None, gradient_available=True), ('low_signal', 'both'))
        self.assertEqual(classify(1., 1., .1, gradient_available=True), ('active_suppressed', 'state_only'))
        self.assertEqual(classify(.01, 0., None, gradient_available=False), ('ambiguous', 'none'))
        self.assertEqual(classify(1., 1., 1., gradient_available=True), ('ambiguous', 'none'))

    def test_diagnosis_does_not_read_heldout_targets_or_modify_weights(self):
        agent, panel = fixture()
        original = _digest((agent.q.state_dict(), agent.q_optimizer.state_dict()))
        a = diagnose(agent, panel)
        poison = panel[3].clone()
        poison[256:] = float('nan')
        b = diagnose(agent, (*panel[:3], poison))
        self.assertEqual(a, b)
        self.assertEqual(original, _digest((agent.q.state_dict(), agent.q_optimizer.state_dict())))
        self.assertEqual(len(a), 32)
        self.assertTrue(all(row['preconditioning_ratio'] is None or row['preconditioning_ratio'] >= 0 for row in a))

    def test_actions_share_initialization_state_support_and_random_counts(self):
        agent, panel = fixture()
        selected = select(agent, panel)
        layer = 1
        ids = selected[layer]
        diagnostic = [dict(layer=layer, index=i, routed_action=('both', 'state_only', 'none', 'both')[j % 4])
                      for j, i in enumerate(ids)]
        before = _digest((agent.q.state_dict(), agent.q_optimizer.state_dict(), agent.target.state_dict()))
        branches, actions = branches_for_layer(agent, layer, ids, diagnostic, 93)
        self.assertEqual(Counter(actions['routed'].values()), Counter(actions['random_routed'].values()))
        for arm in ('none', 'state_only'):
            self.assertEqual(_digest(agent.q.state_dict()), _digest(branches[arm].q.state_dict()))
        self.assertEqual(_digest(branches['parameters_only'].q.state_dict()), _digest(branches['both'].q.state_dict()))
        for arm in ('none', 'parameters_only'):
            self.assertEqual(_digest(agent.q_optimizer.state_dict()), _digest(branches[arm].q_optimizer.state_dict()))
        self.assertEqual(_digest(branches['state_only'].q_optimizer.state_dict()), _digest(branches['both'].q_optimizer.state_dict()))
        original_states = agent.q_optimizer.state_dict()['state']
        for branch in branches.values():
            self.assertEqual(_digest(agent.target.state_dict()), _digest(branch.target.state_dict()))
            for key, state in branch.q_optimizer.state_dict()['state'].items():
                self.assertTrue(torch.equal(original_states[key]['step'], state['step']))
        # Routed actions use the same row proposal as the uniform both branch,
        # while non-reset candidate rows preserve the original parameters.
        for i, action in actions['routed'].items():
            expected = branches['both'] if action == 'both' else agent
            self.assertTrue(torch.equal(branches['routed'].q.shared.layers[layer].weight[i],
                                        expected.q.shared.layers[layer].weight[i]))
        # Full state-only must not touch unselected rows or consumer columns.
        incoming = agent.q.shared.layers[layer]
        untouched = [i for i in range(incoming.out_features) if i not in ids]
        old = agent.q_optimizer.state[incoming.weight]['exp_avg_sq']
        new = branches['state_only'].q_optimizer.state[branches['state_only'].q.shared.layers[layer].weight]['exp_avg_sq']
        self.assertTrue(torch.equal(old[untouched], new[untouched]))
        self.assertEqual(float(new[ids].abs().sum()), 0.)
        self.assertEqual(before, _digest((agent.q.state_dict(), agent.q_optimizer.state_dict(), agent.target.state_dict())))

    def test_avalanche_matches_two_direct_adam_steps_and_holdout_loss(self):
        agent, panel = fixture()
        baseline = deepcopy(agent)
        inputs = torch.cat(panel[:3], dim=1)
        with torch.no_grad():
            reference = agent.q(*[x[:64] for x in panel[:3]]).clone()
        with _diagnostic_rng(901):
            trace, metrics = fit_branch(agent, panel, 2, (inputs[:64], reference))
        for _ in range(2):
            baseline.q_optimizer.zero_grad(set_to_none=True)
            F.mse_loss(baseline.q(*[x[:256] for x in panel[:3]]), panel[3][:256]).backward()
            baseline.q_optimizer.step()
        self.assertEqual(len(trace), 3)
        self.assertEqual(trace[0]['old_preference_output_mse'], 0.)
        for p, q in zip(agent.q.parameters(), baseline.q.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
        with torch.no_grad():
            expected = float(F.mse_loss(baseline.q(*[x[256:] for x in panel[:3]]), panel[3][256:]))
        self.assertEqual(trace[-1]['heldout_mse'], expected)
        self.assertTrue(any(k.startswith('Loss_Exp/') for k in metrics))


if __name__ == '__main__':
    unittest.main()
