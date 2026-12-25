"""Tests for the read-only Phase 2 comparison script."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.analyze_hopper_phase2 import main, parse_policy, trapezoid


class Phase2AnalysisTests(unittest.TestCase):
    def test_parse_policy_and_trapezoid(self):
        self.assertEqual(parse_policy("H2-50k"), ("H2", 50000))
        self.assertEqual(parse_policy("H3-0k"), ("H3", 0))
        self.assertEqual(parse_policy("A3M-10k"), ("A3M", 10000))
        with self.assertRaises(ValueError):
            parse_policy("bad")
        with self.assertRaises(ValueError):
            parse_policy("X-10x")
        self.assertAlmostEqual(trapezoid([(0, 0), (10, 10), (20, 0)]), 5.0)

    def test_branch_summary_and_paired_final(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            panel = root / "panel.csv"
            fields = [
                "policy", "preference", "reset_seed", "length", "mean_height",
                "mean_effort", "weighted_return", "forward", "jump", "backward",
                "energy", "low",
            ]
            with panel.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                preferences = (
                    "energy_jump", "forward_energy_w50", "forward_energy_w70",
                    "energy_low", "low_forward",
                )
                for branch, jump0, jump1 in (("H2", -500.0, 100.0), ("H3", -500.0, -100.0)):
                    for step, jump in ((0, jump0), (50000, jump1)):
                        for preference in preferences:
                            for seed in (9300, 9301):
                                writer.writerow({
                                    "policy": f"{branch}-{step // 1000}k",
                                    "preference": preference,
                                    "reset_seed": seed,
                                    "length": 500.0,
                                    "mean_height": 1.2,
                                    "mean_effort": 0.01,
                                    "weighted_return": jump / 2.0,
                                    "forward": 500.0, "jump": jump,
                                    "backward": 0.0, "energy": 2400.0, "low": 300.0,
                                })
            out = root / "analysis"
            main_argv = ["--panel", str(panel), "--out", str(out)]
            import sys
            old = sys.argv
            sys.argv = ["analyze_hopper_phase2.py", *main_argv]
            try:
                main()
            finally:
                sys.argv = old
            with (out / "branch-summary.csv").open() as handle:
                summary = list(csv.DictReader(handle))
            h2 = next(row for row in summary if row["branch"] == "H2")
            h3 = next(row for row in summary if row["branch"] == "H3")
            self.assertAlmostEqual(float(h2["delta_jump"]), 600.0)
            self.assertEqual(h2["gate_step"], "50000")
            self.assertEqual(h2["gate_reached"], "True")
            self.assertEqual(h3["gate_reached"], "False")
            with (out / "paired-final.csv").open() as handle:
                paired = list(csv.DictReader(handle))
            row = next(row for row in paired if row["metric"] == "jump")
            self.assertEqual(row["seeds"], "2")
            self.assertEqual(row["candidate_gt_baseline_count"], "0")


if __name__ == "__main__":
    unittest.main()
