"""Verify that the factorial changes exactly its intended parameter/state factors."""
from copy import deepcopy
from dataclasses import replace
import unittest
import json
from pathlib import Path
import tempfile

from scripts.analyze_ftn_recycling_events import event_statistics
from scripts.plot_ftn_recycling import task_retention_summary

import torch

from cmorl.core3_probe import ProbeConfig, TreeAgent
from cmorl.envs import DEFAULT_SCHEDULE
from cmorl.plasticity import RecyclingConfig
from cmorl.recycling_probe import prepare_factorial


class RecyclingFactorialTests(unittest.TestCase):
    def test_factors_share_parameters_and_state_but_retain_counters(self):
        torch.manual_seed(7)
        agent = TreeAgent(15, replace(ProbeConfig(), width=8,
                          recycling=RecyclingConfig(method="cbp", replacement_rate=.5, maturity=0)))
        agent.start_stage(DEFAULT_SCHEDULE[0])
        sum(p.square().sum() for p in agent.q.parameters()).backward()
        agent.q_optimizer.step()
        original = deepcopy(agent.q.state_dict())
        original_state = deepcopy(agent.q_optimizer.state_dict())
        panel = (agent.states([0, 1, 2, 3]), agent.actions([0, 1, 1, 0]),
                 torch.full((4, 2), .5), torch.zeros(4, 2))
        branches, event = prepare_factorial(agent, panel)
        self.assertTrue(event["layers"])
        for a, b in (("none", "state_only"), ("parameters_only", "both")):
            for p, q in zip(branches[a].q.parameters(), branches[b].q.parameters()):
                self.assertTrue(torch.equal(p, q))
        for label in ("none", "state_only"):
            self.assertTrue(all(torch.equal(original[k], v) for k, v in branches[label].q.state_dict().items()))
        changed_moments = False
        for label, branch in branches.items():
            states = branch.q_optimizer.state_dict()["state"]
            for index, state in states.items():
                self.assertTrue(torch.equal(original_state["state"][index]["step"], state["step"]))
                if label in ("none", "parameters_only"):
                    for key, value in state.items():
                        self.assertTrue(torch.equal(original_state["state"][index][key], value))
                elif not torch.equal(original_state["state"][index]["exp_avg_sq"], state["exp_avg_sq"]):
                    changed_moments = True
        self.assertTrue(changed_moments)
        for p, q in zip(branches["state_only"].q_optimizer.state_dict()["state"].values(),
                        branches["both"].q_optimizer.state_dict()["state"].values()):
            self.assertTrue(all(torch.equal(p[k], q[k]) for k in p))
        self.assertTrue(all(torch.equal(original[k], v) for k, v in agent.q.state_dict().items()))
        # Resetting moments alone is output-preserving before the next update.
        with torch.no_grad():
            self.assertTrue(torch.equal(branches["none"].q(*panel[:3]), branches["state_only"].q(*panel[:3])))
            self.assertFalse(torch.equal(branches["none"].q(*panel[:3]), branches["both"].q(*panel[:3])))


class EventStatisticsTests(unittest.TestCase):
    def test_repeat_intervals_are_per_index_and_span_stage_boundaries(self):
        records = []
        for stage, update, indices in ((0, 10, [0, 1]), (0, 31, [0]), (1, 52, [0, 2])):
            records.append({"type": "neuron_recycling", "stage_index": stage, "update": update,
                            "layers": {"0": indices}, "mean_abs_q_change": 0., "max_abs_q_change": 0.})
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "events.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in records))
            layers, q_rows = event_statistics(path)
        self.assertEqual(layers[0]["replacements"], 3)
        self.assertEqual(layers[0]["interval_median"], 21)
        self.assertEqual(layers[1]["n_repeat_intervals"], 1)
        self.assertEqual(layers[1]["interval_median"], 21)
        self.assertEqual(layers[1]["unique_indices"], 2)
        self.assertEqual(layers[1]["fraction_selected_again_next_layer_event"], .5)
        self.assertEqual(q_rows[1]["fraction_exact_zero_q_change"], 1.)


class TaskRetentionTests(unittest.TestCase):
    def test_old_task_keeps_its_metric_and_future_tasks_are_absent(self):
        policies = {}
        for method in ("none", "redo", "cbp"):
            for seed in (1, 2, 3):
                for stage in range(1, 6):
                    for step in (0, 100002):
                        policies[(method, seed, stage, step)] = {
                            f"phase-{task}/mean_regret": stage * 100 + task + seed / 10
                            for task in range(1, stage + 1)}
        rows = task_retention_summary(policies)
        self.assertEqual(len(rows), 90)
        self.assertTrue(all(r["stage"] >= r["task"] for r in rows))
        old = next(r for r in rows if r["method"] == "cbp" and r["task"] == 3
                   and r["stage"] == 5 and r["stage_step"] == 100002)
        self.assertAlmostEqual(old["mean_regret"], 503.2)
        self.assertEqual(old["n_seeds"], 3)
        self.assertAlmostEqual(old["min_seed"], 503.1)
        self.assertAlmostEqual(old["max_seed"], 503.3)


if __name__ == "__main__":
    unittest.main()
