from copy import deepcopy
import io
from math import isfinite
import unittest
from unittest.mock import patch

import torch

from cmorl.contracts import ObservedReward
from cmorl.core3_probe import ProbeConfig, TreeAgent, restore_agent, run
from cmorl.devices import (accelerator_rng_state, device_metadata, isolated_rng,
                           resolve_device)
from cmorl.ftn import FTN_SCHEDULE
from cmorl.plasticity import RecyclingConfig
from cmorl.replay import Transition


class DeviceSelectionTests(unittest.TestCase):
    def test_explicit_unavailable_device_fails_and_auto_is_resolved(self):
        with patch("torch.cuda.is_available", return_value=False), \
             patch("torch.backends.mps.is_available", return_value=False):
            self.assertEqual(str(resolve_device("auto")), "cpu")
            for device in ("mps", "cuda", "typo"):
                with self.assertRaises(ValueError):
                    resolve_device(device)
        with self.assertRaises(ValueError):
            ProbeConfig(device="gpu")
        self.assertEqual(device_metadata("cpu")["device"], "cpu")

    def test_cpu_rng_is_restored_even_after_failure(self):
        before = torch.random.get_rng_state().clone()
        with self.assertRaisesRegex(RuntimeError, "test"):
            with isolated_rng("cpu", 3):
                torch.rand(4)
                raise RuntimeError("test")
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))


@unittest.skipUnless(torch.backends.mps.is_available(), "Apple GPU unavailable")
class MPSIntegrationTests(unittest.TestCase):
    def test_small_online_run_uses_gpu_and_restores_rng(self):
        config = ProbeConfig(device="mps", steps_per_stage=6, eval_interval=3,
                             width=4, batch_size=2, warmup=2)
        cpu_before = torch.random.get_rng_state().clone()
        gpu_before = accelerator_rng_state("mps").clone()
        result = run(config)
        self.assertEqual(result["device"], "mps")
        self.assertEqual(result["gradient_updates"], 15)
        self.assertTrue(torch.equal(cpu_before, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(gpu_before, accelerator_rng_state("mps")))

    def test_ftn_gpu_update_checkpoint_and_cpu_rebuild(self):
        with isolated_rng("mps", 7):
            config = ProbeConfig(environment="ftn7", device="mps", width=8,
                                 batch_size=4, warmup=4,
                                 recycling=RecyclingConfig(method="cbp", maturity=1,
                                                           replacement_rate=0.25))
            agent = TreeAgent(255, config)
            for stage in FTN_SCHEDULE[:2]:
                agent.start_stage(stage)
                for index in range(4):
                    reward = ObservedReward(FTN_SCHEDULE[-1].known_ids,
                        tuple(float(index) if name in stage.active_ids else None
                              for name in FTN_SCHEDULE[-1].known_ids))
                    agent.observe(Transition(63, index % 2, reward, 127 + index % 2, True))
                values, _ = agent.update()
                self.assertTrue(all(isfinite(value) for value in values.values()))
            for model in (agent.q, agent.target):
                self.assertTrue(all(p.device.type == "mps" for p in model.parameters()))
            self.assertTrue(all(p.grad is not None for p in agent.q.heads[-1].parameters()))
            buffer = io.BytesIO()
            torch.save(agent.training_state(), buffer)
            buffer.seek(0)
            state = torch.load(buffer, map_location="cpu", weights_only=True)
            restored = restore_agent(state)
            expected, _ = agent.update()
            actual, _ = restored.update()
            self.assertAlmostEqual(expected["q_loss"], actual["q_loss"], places=4)
            for left, right in zip(agent.q.parameters(), restored.q.parameters()):
                torch.testing.assert_close(left, right, rtol=1e-4, atol=1e-5)
            cpu_agent = restore_agent(deepcopy(state), device="cpu")
            self.assertTrue(all(p.device.type == "cpu" for p in cpu_agent.q.parameters()))
            self.assertTrue(isfinite(cpu_agent.update()[0]["q_loss"]))


if __name__ == "__main__":
    unittest.main()
