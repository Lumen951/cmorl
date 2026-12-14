from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from cmorl.avalanche_diagnostics import _FittingQ, _digest, _fitting_panel, run_fitting_probe
from cmorl.boundary_checkpoint import load_stage, read_source
from cmorl.core3_probe import ProbeConfig, TreeAgent, resolved_configuration
from cmorl.devices import isolated_rng
from cmorl.diagnostics import DiagnosticsConfig
from cmorl.envs import MaskedTree
from cmorl.experiment_config import RecordingConfig
from cmorl.ftn import FTN_SCHEDULE
from cmorl.ftn_attribution import BRANCHES, fit_ablation, prepare_branch
from cmorl.ftn_extension import ARMS, extension, old_regret, run
from cmorl.tracking import RunTracker
from test_avalanche_diagnostics import DiagnosticAssertions, make_agent, snapshot, synthetic_definition


class Interventions(DiagnosticAssertions):
    def test_exact_adam_mask_and_readout_pairing(self):
        agent = make_agent()
        before = snapshot(agent)
        for name, (init, keep_body, keep_head, frozen) in BRANCHES.items():
            q, opt = prepare_branch(agent, name)
            self.assertEqual(len(q.heads), 2)
            for key, p in q.named_parameters():
                is_head = key.startswith('heads.')
                self.assertEqual(p in opt.state, keep_head if is_head else keep_body)
                self.assertEqual(p.requires_grad, is_head or not frozen)
                if is_head and init == 'zero':
                    self.assertEqual(int(torch.count_nonzero(p)), 0)
        q1, _ = prepare_branch(agent, 'random_full')
        with torch.no_grad():
            for parameter in agent.q.heads.parameters():
                parameter.add_(1)
        q2, _ = prepare_branch(agent, 'random_frozen')
        self.assertEqual(_digest(q1.heads.state_dict()), _digest(q2.heads.state_dict()))
        self.assertNestedEqual(before['optimizer'], snapshot(agent)['optimizer'])

    def test_offsets_keep_jacobian_and_require_panel_order(self):
        agent = make_agent()
        q, _ = prepare_branch(agent, 'original')
        x, _, _ = _fitting_panel(41, 16, 2, torch.float32)
        raw, residual = _FittingQ(q), _FittingQ(q, x)
        self.assertEqual(int(torch.count_nonzero(residual(x))), 0)
        raw(x).sum().backward()
        expected = [p.grad.clone() for p in q.parameters()]
        q.zero_grad(set_to_none=True)
        residual(x).sum().backward()
        for p, g in zip(q.parameters(), expected):
            self.assertTrue(torch.equal(p.grad, g))
        with self.assertRaises(ValueError):
            residual(x[:8])
        _, branches = fit_ablation(agent, 41, 16, 2, residual=True)
        self.assertEqual(len({b['initial_loss'] for b in branches.values()}), 1)

    def test_reproduce_original_and_preserve_live_state(self):
        agent = make_agent()
        before = snapshot(agent)
        reference = run_fitting_probe(agent, seed=5, samples=9, updates=3, boundary_plasticity=True)
        panel, fits = fit_ablation(agent, 5, 9, 3)
        self.assertEqual(reference['panel'], panel)
        for new, old in [('original', 'old_weights_original_adam'), ('reset_all_adam', 'old_weights_new_adam'),
                         ('zero_reset_all', 'zero_heads_new_adam')]:
            self.assertEqual(fits[new]['per_update_loss'], reference['branches'][old]['per_update_loss'])
        self.assertNestedEqual(before, snapshot(agent))
        self.assertEqual(fits['random_full']['initial_loss'], fits['random_frozen']['initial_loss'])
        self.assertEqual(fits['zero_keep_backbone_adam']['initial_loss'], fits['zero_reset_all']['initial_loss'])
        self.assertEqual(len({fits[k]['initial_loss'] for k, v in BRANCHES.items() if v[0] == 'old'}), 1)


class ContinuationTests(unittest.TestCase):
    def test_generation_matches_marginals_and_preserves_masks(self):
        full = synthetic_definition()
        self.assertRaises(ValueError, extension, full, 'other')
        for arm in ARMS:
            definition, stages = extension(full, arm)
            self.assertEqual(extension(full, arm), (definition, stages))
            self.assertEqual(len(stages), 6)
            self.assertEqual([len(s.known_ids) for s in stages], list(range(7, 13)) if arm == 'expand' else [6]*6)
            self.assertEqual(len({s.active_ids for s in stages}), 1 if arm == 'fixed' else 6)
            for stage in stages:
                env = MaskedTree(definition, stage)
                env.reset()
                for _ in range(7):
                    step = env.step(0)
                    self.assertEqual({k for k, v in zip(step.reward.objective_ids, step.reward.values) if v is not None},
                                     set(stage.active_ids))
        columns = list(zip(*definition.leaf_rewards))
        self.assertEqual(len(set(columns[5:])), 7)
        for col in columns[6:]:
            self.assertEqual(sorted(col), sorted(columns[5]))

    def test_short_continuation_counts_and_checkpoint(self):
        full = synthetic_definition()
        config = ProbeConfig(environment='ftn7', width=4, warmup=4, batch_size=4, steps_per_stage=7,
                             diagnostics=DiagnosticsConfig(enabled=True, boundary_plasticity=True,
                                                           fitting_samples=5, fitting_updates=2))
        resolved = resolved_configuration(config, full, FTN_SCHEDULE, {})
        resolved['recording'] = asdict(RecordingConfig(checkpoints=True, tensorboard=False))
        with TemporaryDirectory() as directory, isolated_rng('cpu', 0):
            source = Path(directory) / 'source'
            agent = TreeAgent(255, config)
            for stage in FTN_SCHEDULE:
                agent.start_stage(stage)
            with RunTracker(source, resolved, tensorboard=False) as tracker:
                tracker.checkpoint(agent.training_state(), 4)
            with patch('cmorl.ftn_extension.load_ftn_definition', return_value=full):
                output = Path(directory) / 'extended'
                records = run(source, output, 'fixture', 'expand', steps=7)
                self.assertEqual(len(records), 4)
                data = json.loads((output / 'manifest.json').read_text())
                self.assertEqual(data['additional_steps'], 42)
                self.assertEqual(data['additional_updates'], 24)
                manifest, config = read_source(output)
                restored, _ = load_stage(output, 10, manifest, config)
                self.assertEqual(restored.stage_count, 11)
                self.assertEqual(len(restored.q.heads), 12)
                self.assertGreaterEqual(old_regret(restored, full), 0)
                with self.assertRaises(ValueError):
                    run(source, output, 'fixture', 'cycle', steps=10)
