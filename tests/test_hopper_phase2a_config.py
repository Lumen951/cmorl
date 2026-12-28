"""Check the isolated Hopper-v5 input without importing its optional packages."""
from pathlib import Path
from runpy import run_path
import sys
import unittest
from unittest.mock import patch

resolve = run_path(str(Path(__file__).resolve().parents[1] / 'baselines/hopper-v5/train.py'))['resolve']


class Phase2AConfigTests(unittest.TestCase):
    def test_common_and_panels(self):
        for algo in ('sac', 'td3'):
            cfg = resolve(algo)
            kw = cfg['kwargs']
            self.assertEqual((cfg['env_id'], cfg['check_at'], cfg['total_steps']),
                             ('Hopper-v5', 100_000, 1_000_000))
            self.assertEqual((kw['seed'], kw['learning_starts'], kw['batch_size']), (201, 10000, 256))
            self.assertEqual((kw['train_freq'], kw['gradient_steps']), (1, 1))
            self.assertEqual(cfg['dev'], list(range(12000, 12050)))
            self.assertEqual(cfg['check'], list(range(12100, 12132)))
            self.assertNotIn('source', kw)
            self.assertNotIn('normal_noise_std', kw)

    def test_farama_sac(self):
        cfg = resolve('sac')
        self.assertEqual(cfg['n_envs'], 5)
        self.assertEqual(cfg['eval_interval'] // cfg['n_envs'], 1000)
        self.assertEqual(cfg['kwargs']['policy_kwargs']['net_arch'], [256, 256])
        self.assertEqual(cfg['kwargs']['learning_rate'], 3e-4)
        self.assertEqual(cfg['kwargs']['ent_coef'], 'auto')
        self.assertFalse(cfg['kwargs']['use_sde'])
        self.assertIsNone(cfg['noise_std'])

    def test_zoo_td3(self):
        cfg = resolve('td3')
        self.assertEqual((cfg['n_envs'], cfg['noise_std']), (1, .1))
        self.assertEqual(cfg['kwargs']['policy_kwargs']['net_arch'], [400, 300])
        self.assertEqual(cfg['kwargs']['learning_rate'], 1e-3)
        self.assertEqual(cfg['kwargs']['policy_delay'], 2)

    def test_smoke_does_not_change_development_budget(self):
        self.assertEqual(resolve('sac', smoke=True)['total_steps'], 60)
        self.assertEqual(resolve('sac')['total_steps'], 1_000_000)


class Phase2AAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(__file__).resolve().parents[1] / 'baselines/hopper-v5'
        with patch.object(sys, 'path', [str(folder), *sys.path]), patch.dict(sys.modules):
            cls.audit = run_path(str(folder / 'analyze.py'))

    def test_strict_health_boundaries(self):
        flags = self.audit['terminal_flags']
        self.assertEqual(flags(1.0, .199, [0.0]), 'time_limit')
        self.assertEqual(flags(.7, 0., [0.0]), 'height')
        self.assertEqual(flags(1.0, -.2, [0.0]), 'angle')
        self.assertEqual(flags(.6, .2, [100.0]), 'height+angle+state')

    def test_drops_do_not_count_warmup_and_keep_unfinished_runs(self):
        panels = [dict(step=5000*i, score=n*10, full_forward=n)
                  for i, n in enumerate([0, 49, 50, 41, 0, 50, 50, 49], 1)]
        first, last = self.audit['fluctuations'](panels)
        self.assertEqual(first, {'start': 20000, 'min_full': 0, 'entry_loss': 90,
                                 'return_step': 30000, 'recovery_steps': 10000})
        self.assertIsNone(last['return_step'])
        self.assertIsNone(last['recovery_steps'])
        self.assertEqual(last['min_full'], 49)
        self.assertEqual(self.audit['fluctuations'](panels[:2]), [])
