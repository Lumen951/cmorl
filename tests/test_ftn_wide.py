import unittest

import torch

from cmorl.avalanche_diagnostics import _fitting_panel
from scripts.analyze_ftn_wide import summarize
from scripts.probe_ftn_adam import CONTROLS, PERMUTATIONS, first_step, intervention, second_step
from test_avalanche_diagnostics import DiagnosticAssertions, make_agent, snapshot


def standard_agent(steps):
    agent = make_agent()
    opt = agent.q_optimizer = torch.optim.Adam(agent.q.parameters(), lr=0.003)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        sum(p.square().sum() for p in agent.q.parameters()).backward()
        opt.step()
    return agent


class AdamControls(DiagnosticAssertions):
    def test_transfer_masks_and_permutations_are_isolated(self):
        agent, donor = standard_agent(1), standard_agent(3)
        before, other = snapshot(agent), snapshot(donor)
        recipient_params = dict(agent.q.named_parameters())
        donor_params = dict(donor.q.named_parameters())
        for name in (*CONTROLS, *PERMUTATIONS):
            q, opt = intervention(agent, donor, name)
            changed = False
            for key, p in q.named_parameters():
                head = key.startswith('heads.')
                self.assertEqual(p.requires_grad, head or name != 'frozen')
                if head:
                    self.assertEqual(int(torch.count_nonzero(p)), 0)
                if head or name in ('fresh', 'frozen'):
                    self.assertNotIn(p, opt.state)
                    continue
                state = opt.state[p]
                native = agent.q_optimizer.state[recipient_params[key]]
                self.assertEqual(int(state['step']), 1)
                if name == 'keep':
                    self.assertTrue(torch.equal(state['exp_avg'], native['exp_avg']))
                else:
                    self.assertEqual(int(torch.count_nonzero(state['exp_avg'])), 0)
                v = state['exp_avg_sq']
                expected = native['exp_avg_sq']
                if name == 'other_v_step':
                    expected = donor.q_optimizer.state[donor_params[key]]['exp_avg_sq']
                if name == 'step_only':
                    self.assertEqual(int(torch.count_nonzero(v)), 0)
                elif name in PERMUTATIONS:
                    self.assertEqual(sorted(v.flatten().tolist()), sorted(expected.flatten().tolist()))
                    changed |= not torch.equal(v, expected)
                else:
                    self.assertTrue(torch.equal(v, expected))
            if name in PERMUTATIONS:
                self.assertTrue(changed)
        self.assertNestedEqual(before, snapshot(agent))
        self.assertNestedEqual(other, snapshot(donor))

    def test_second_step_receives_the_same_gradient(self):
        agent, donor = standard_agent(1), standard_agent(3)
        x, y, _ = _fitting_panel(41, 16, 2, torch.float32)
        records = [second_step(agent, donor, name, x, y)
                   for name in ('fresh', 'step_only', 'other_v_step', 'v_step', *PERMUTATIONS)]
        self.assertEqual(len({r['start'] for r in records}), 1)
        self.assertEqual(len({r['first'] for r in records}), 1)
        self.assertTrue(all(r['linear_decrease'] >= 0 for r in records))
        with self.assertRaises(ValueError):
            second_step(agent, donor, 'keep', x, y)

    def test_only_retained_momentum_moves_backbone_on_first_step(self):
        agent, donor = standard_agent(1), standard_agent(3)
        x, y, _ = _fitting_panel(41, 16, 2, torch.float32)
        heads = set()
        for name in (*CONTROLS, *PERMUTATIONS):
            drift, head = first_step(agent, donor, name, x, y)
            self.assertEqual(drift > 0, name == 'keep')
            heads.add(head)
        self.assertEqual(len(heads), 1)


class WideIntegration(unittest.TestCase):
    def test_windows_integrate_linear_curve_without_double_counting(self):
        branch = dict(initial_loss=0, per_update_loss=list(range(1, 1001)), time_average_loss=500)
        result = summarize(branch)
        self.assertEqual(result['late'], 750)
        for a, b in ((0, 20), (20, 100), (100, 500), (500, 1000)):
            self.assertAlmostEqual(result[f'area_{a}_{b}'], (b*b - a*a)/2000)
        with self.assertRaises(ValueError):
            summarize(dict(branch, time_average_loss=501))
        with self.assertRaises(ValueError):
            summarize(dict(branch, initial_loss=float('nan')))
