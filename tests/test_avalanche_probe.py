import math
import unittest

import torch

from cmorl.avalanche_probe import build_benchmark, masked_reward_mse, run


class AvalancheProbeTests(unittest.TestCase):
    def test_streams_preserve_masks_without_stage_task_labels(self):
        benchmark = build_benchmark()
        self.assertEqual(len(benchmark.train_stream), 3)
        expected_masks = ([1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0])
        for index, experience in enumerate(benchmark.train_stream):
            self.assertEqual(len(experience.dataset), 14)
            for x, target, task_id in experience.dataset:
                self.assertEqual(tuple(x.shape), (9,))
                self.assertEqual(target[3:].tolist(), expected_masks[index])
                self.assertEqual(task_id, 0)
            self.assertEqual(len(benchmark.test_stream[index].dataset), 14)

    def test_unobserved_components_do_not_affect_loss_or_gradient(self):
        prediction = torch.tensor([[2.0, 3.0, 1e6]], requires_grad=True)
        target = torch.tensor([[1.0, 1.0, -1e9, 1.0, 1.0, 0.0]])
        loss = masked_reward_mse(prediction, target)
        self.assertEqual(loss.item(), 2.5)
        loss.backward()
        self.assertEqual(prediction.grad.tolist(), [[1.0, 2.0, 0.0]])
        target[0, 2] = float("nan")
        self.assertEqual(masked_reward_mse(prediction, target).item(), 2.5)

    def test_empty_observation_mask_is_rejected(self):
        with self.assertRaises(ValueError):
            masked_reward_mse(torch.zeros(1, 3), torch.zeros(1, 6))

    def test_naive_trains_and_evaluates_only_encountered_experiences(self):
        result = run(seed=3, epochs=1)
        self.assertEqual(result["purpose"], "avalanche_masked_reward_regression_no_rl")
        self.assertEqual(len(result["results"]), 3)
        for index, row in enumerate(result["results"]):
            losses = {key: value for key, value in row["metrics"].items()
                      if key.startswith("Loss_Exp/")}
            self.assertEqual(len(losses), index + 1)
            for evaluated in range(index + 1):
                self.assertTrue(any(key.endswith("Exp{:03d}".format(evaluated)) for key in losses))
            self.assertTrue(all(math.isfinite(value) and value >= 0 for value in losses.values()))


if __name__ == "__main__":
    unittest.main()
