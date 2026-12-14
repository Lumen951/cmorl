from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import runpy
from math import exp, log
import unittest
from unittest.mock import patch

import torch

from cmorl.avalanche_diagnostics import run_fitting_probe
from cmorl.core3_probe import ProbeConfig, resolved_configuration, run
from cmorl.tracking import RunTracker
from cmorl.diagnostics import DiagnosticsConfig, effective_rank, representation_metrics
from cmorl.experiment_config import read_config
from cmorl.ftn import FTN_SCHEDULE
from cmorl.plasticity import RecyclingConfig
from test_avalanche_diagnostics import DiagnosticAssertions, make_agent, snapshot, synthetic_definition


class BoundaryTests(DiagnosticAssertions):
    def test_singular_value_entropy_and_centering(self):
        self.assertEqual(effective_rank(torch.ones(5, 3)), 0)
        self.assertEqual(effective_rank(torch.tensor([[1.], [3.]])), 1)
        x = torch.tensor([[2., 0.], [-2., 0.], [0., 1.], [0., -1.]])
        expected = exp(-(2 * log(2 / 3) + log(1 / 3)) / 3)
        self.assertAlmostEqual(effective_rank(x + 100), expected)
        self.assertAlmostEqual(effective_rank(3 * x), expected)

    def test_dormancy_and_norm_reference(self):
        shared = make_agent().q.shared
        shared.activations = (torch.tensor([[0., 0.02, 0.08, 3.90]]),) * 4
        metrics = representation_metrics(shared)
        self.assertEqual(metrics['layer_1/dormant_le_0'], 0.25)
        self.assertEqual(metrics['layer_1/dormant_le_0.025'], 0.5)
        self.assertEqual(metrics['layer_1/dormant_le_0.1'], 0.75)
        self.assertAlmostEqual(metrics['layer_1/weight_l2'],
                               float(shared.layers[1].weight.detach().square().sum()) ** 0.5)
        shared.activations = (torch.zeros(8, 4),) * 4
        self.assertEqual(representation_metrics(shared)['layer_0/dormant_le_0.025'], 1)

    def test_config_and_bounds(self):
        config, recording = read_config('configs/ftn7-boundary-plasticity.toml')
        self.assertTrue(recording.checkpoints)
        self.assertTrue(config.diagnostics.boundary_plasticity)
        replace(config.diagnostics, fitting_updates=2000)
        for changes in ({'fitting_updates': 2001}, {'fitting_updates': 0},
                        {'avalanche': False}, {'enabled': False}, {'boundary_plasticity': 1}):
            with self.assertRaises(ValueError):
                replace(config.diagnostics, **changes)
        self.assertFalse(DiagnosticsConfig().boundary_plasticity)

    def test_fixed_pair_isolated_and_cache_guarded(self):
        agent = make_agent()
        before = snapshot(agent)
        options = dict(samples=12, updates=3, boundary_plasticity=True, fresh_cache={})
        first = run_fitting_probe(agent, **options)
        self.assertNestedEqual(before, snapshot(agent))
        self.assertEqual(first['preference_sequence_length'], 2)
        self.assertEqual(len(first['online_objective_ids']), 3)
        steps = first['branches']['old_weights_original_adam']['optimizer_steps']['initial']
        self.assertEqual(steps['min'], 1)
        self.assertEqual(first['branches']['zero_heads_new_adam']['optimizer_steps']['initial']['max'], 0)
        second = run_fitting_probe(agent, **options)
        self.assertEqual(first['branches'], second['branches'])
        self.assertEqual(second['total_updates'], 9)
        self.assertEqual(run_fitting_probe(agent, seed=1, **options)['total_updates'], 12)
        agent.q_optimizer.param_groups[0]['lr'] *= 2
        self.assertEqual(run_fitting_probe(agent, **options)['total_updates'], 12)

    def test_refit_reproduces_curves_and_audit_rejects_changed_files(self):
        root = Path(__file__).resolve().parents[1]
        refit = runpy.run_path(str(root / 'scripts/refit_boundaries.py'))['refit']
        collect = runpy.run_path(str(root / 'scripts/summarize_boundaries.py'))['collect']
        config, recording = read_config(root / 'configs/ftn7-boundary-plasticity.toml')
        options = replace(config.diagnostics, fitting_samples=8, fitting_updates=2, pair_resolution=1)
        config = replace(config, width=4, steps_per_stage=7, warmup=2, batch_size=2, diagnostics=options)
        env = synthetic_definition()
        resolved = resolved_configuration(config, env, FTN_SCHEDULE, {})
        resolved['recording'] = asdict(recording)
        with TemporaryDirectory() as folder:
            source, check = Path(folder) / 'source', Path(folder) / 'check'
            with RunTracker(source, resolved, tensorboard=False) as tracker, patch(
                    'cmorl.core3_probe.prepare_environment', return_value=(env, FTN_SCHEDULE, {})):
                tracker.summary(run(config, tracker=tracker))
            refit(source, check, options.seed, [1, 5])
            rows, pairs = collect([source])
            self.assertEqual(len(rows), 24)
            self.assertEqual(pairs, collect([check])[1])
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                collect([source, check])
            with (source / 'checkpoints/stage-00.pt').open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'changed checkpoint'):
                refit(source, Path(folder) / 'invalid', 7, [1, 5])
            with self.assertRaisesRegex(ValueError, 'Changed file'):
                collect([source])

    def test_six_measurements_preserve_online_run(self):
        config = ProbeConfig(environment='ftn7', width=4, steps_per_stage=14, batch_size=4,
                             warmup=4, eval_interval=14, recycling=RecyclingConfig(method='redo', period=2))
        options = DiagnosticsConfig(enabled=True, boundary_plasticity=True, fitting_updates=4,
                                    fitting_samples=8, pair_resolution=1, simplex_samples=2)
        with patch('cmorl.core3_probe.prepare_environment', return_value=(synthetic_definition(), FTN_SCHEDULE, {})):
            reference = run(config)
            measured = run(replace(config, diagnostics=options))
        self.assertEqual(reference['results'], measured['results'])
        self.assertEqual(reference['recycling_events'], measured['recycling_events'])
        diag = measured['diagnostics']
        self.assertEqual(diag['fitting_updates_executed'], 19 * 4)
        records = diag['fitting_results']
        self.assertEqual([r['environment_step'] for r in records], list(range(0, 71, 14)))
        self.assertEqual(len({r['result']['panel']['panel_sha256'] for r in records}), 1)
        key = 'fitting/zero_heads_new_adam/'
        self.assertEqual(len({r['scalars'][key + 'initial_loss'] for r in records}), 1)
        for record in records:
            branch = record['result']['branches']['zero_heads_new_adam']
            a, b, c = branch['per_update_loss'][-3:]
            self.assertAlmostEqual(record['scalars'][key + 'second_half_loss'], (a + 2*b + c) / 4)
            self.assertEqual(record['result']['preference_sequence_length'], 2)
            self.assertEqual(len(record['result']['representation']), 20)


if __name__ == '__main__':
    unittest.main()
