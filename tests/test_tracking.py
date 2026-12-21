from copy import deepcopy
import csv
from dataclasses import asdict
import io
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from cmorl.analysis import collect_runs
from cmorl.contracts import ObservedReward
from cmorl.core3_probe import ProbeConfig, TreeAgent, prepare_environment, resolved_configuration, restore_agent, run
from cmorl.envs import DEFAULT_SCHEDULE
from cmorl.experiment_config import RecordingConfig, read_config
from cmorl.ftn import FTN_SCHEDULE
from cmorl.plasticity import RecyclingConfig
from cmorl.replay import Transition
from cmorl.reward_memory import TableRewardMemory
from cmorl.tracking import RunTracker, config_digest


def resolved(config, recording=None):
    definition, schedule, source = prepare_environment(config)
    return {**resolved_configuration(config, definition, schedule, source),
            "recording": asdict(recording or RecordingConfig())}


class ConfigurationTests(unittest.TestCase):
    def test_toml_presets_and_unknown_keys(self):
        root = Path(__file__).resolve().parents[1]
        config, recording = read_config(root / "configs/diagnostic.toml")
        self.assertEqual(config, ProbeConfig())
        self.assertTrue(recording.tensorboard)
        ftn, _ = read_config(root / "configs/ftn7-pilot.toml")
        self.assertEqual(ftn.environment, "ftn7")
        self.assertEqual(ftn.steps_per_stage % 7, 0)
        calibration, recording = read_config(root / "configs/ftn7-calibration.toml")
        self.assertEqual(calibration.environment, "ftn7")
        self.assertEqual(calibration.steps_per_stage, 14000)
        self.assertEqual(calibration.steps_per_stage % 7, 0)
        self.assertFalse(recording.checkpoints)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bad.toml"
            path.write_text("[training]\nwidht = 4\n")
            with self.assertRaisesRegex(ValueError, "widht"):
                read_config(path)
            path.write_text("[recording]\nsnapshot_sources = true\n")
            with self.assertRaisesRegex(ValueError, "snapshot_sources"):
                read_config(path)


class TrackingTests(unittest.TestCase):
    def test_git_provenance_handles_unborn_clean_and_dirty_checkout(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            module = root / "src/cmorl/tracking.py"
            module.parent.mkdir(parents=True)
            module.write_text("# test source\n")
            subprocess.run(["git", "init", "-b", "main", str(root)], check=True, capture_output=True)
            tracker = RunTracker.__new__(RunTracker)
            tracker.manifest = {}
            with patch("cmorl.tracking.__file__", str(module)):
                tracker._record_code()
                self.assertIsNone(tracker.manifest["code"]["commit"])
                self.assertTrue(tracker.manifest["code"]["dirty"])
                subprocess.run(["git", "-C", str(root), "add", "src"], check=True)
                subprocess.run(["git", "-C", str(root), "-c", "user.name=Test",
                                "-c", "user.email=test@example.invalid", "commit", "-m", "fixture"],
                               check=True, capture_output=True)
                tracker._record_code()
                revision = tracker.manifest["code"]["commit"]
                self.assertEqual(len(revision), 40)
                self.assertFalse(tracker.manifest["code"]["dirty"])
                module.write_text("# changed source\n")
                tracker._record_code()
                self.assertEqual(tracker.manifest["code"]["commit"], revision)
                self.assertTrue(tracker.manifest["code"]["dirty"])

    def test_streamed_csv_tensorboard_checkpoint_and_numeric_equivalence(self):
        config = ProbeConfig(steps_per_stage=30, eval_interval=15, batch_size=4,
                             warmup=4, width=8, recycling=RecyclingConfig(method="cbp", maturity=2,
                                                                         replacement_rate=0.1))
        baseline = run(config)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trial"
            full_recording = RecordingConfig(checkpoints=True,
                                             weight_histograms=True, detailed_evaluation=True)
            with RunTracker(path, resolved(config, full_recording), log_interval=5) as tracker:
                tracked = run(config, tracker=tracker)
                tracker.summary(tracked)
            for result in (baseline, tracked):
                result.pop("wall_seconds")
                result.pop("code_version")
            self.assertEqual(baseline, tracked)
            manifest = json.loads((path / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "completed")
            with (path / "config.resolved.toml").open("rb") as handle:
                loaded = tomllib.load(handle)
            self.assertEqual(config_digest(loaded), manifest["config_sha256"])
            with (path / "train/scalars.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            losses = [row for row in rows if row["metric"] == "q_loss"]
            self.assertEqual(len(losses), 81)
            self.assertEqual([int(row["update"]) for row in losses], list(range(1, 82)))
            events = EventAccumulator(str(path / "tensorboard")).Reload()
            self.assertIn("train/q_loss", events.Tags()["scalars"])
            self.assertIn("evaluation/A/mean_regret", events.Tags()["scalars"])
            first = events.Scalars("train/q_loss")[0]
            csv_point = next(row for row in losses if int(row["update"]) == 5)
            self.assertEqual(first.step, int(csv_point["environment_step"]))
            self.assertAlmostEqual(first.value, float(csv_point["value"]), places=6)
            checkpoint = torch.load(path / "checkpoints/stage-01.pt", weights_only=True)
            restored = restore_agent(checkpoint)
            self.assertEqual(restored.stage, DEFAULT_SCHEDULE[1])
            self.assertEqual(len(restored.q.heads), 3)
            self.assertEqual(restored.update_count, 54)
            self.assertFalse(restored.reward.shared.layers[0].weight.requires_grad)
            self.assertTrue(all("leaf_rewards" not in row for row in checkpoint["replay"]))
            self.assertFalse((path / "sources").exists())
            with self.assertRaises(FileExistsError):
                RunTracker(path, resolved(config))

    def test_light_defaults_do_not_duplicate_sources_weights_or_preferences(self):
        config = ProbeConfig(steps_per_stage=6, eval_interval=3, batch_size=2, warmup=2, width=4)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "light"
            with RunTracker(path, resolved(config), tensorboard=False) as tracker:
                result = run(config, tracker=tracker)
                tracker.summary(result)
            for absent in ("sources", "checkpoints", "evaluation/records.jsonl"):
                self.assertFalse((path / absent).exists())
            self.assertTrue((path / "train/scalars.csv").is_file())
            manifest = json.loads((path / "manifest.json").read_text())
            self.assertNotIn("source_snapshot_saved", manifest)
            self.assertTrue(manifest["source_files"])
            summary = json.loads((path / "summary.json").read_text())
            self.assertNotIn("config", summary)
            self.assertNotIn("curve", summary["results"][0])
            self.assertNotIn("preferences", summary["results"][0]["final_evaluation"]["all_seen"])

    def test_cli_style_streaming_can_drop_in_memory_events(self):
        config = ProbeConfig(steps_per_stage=12, eval_interval=6, batch_size=4,
                             warmup=4, width=8, recycling=RecyclingConfig(
                                 method="cbp", maturity=0, replacement_rate=0.5))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "streamed"
            recorded = RecordingConfig(tensorboard=False)
            with RunTracker(path, resolved(config, recorded), tensorboard=False) as tracker:
                result = run(config, tracker=tracker, retain_events=False)
                tracker.summary(result)
            self.assertEqual(result["recycling_events"], [])
            events = [json.loads(line) for line in
                      (path / "train/events.jsonl").read_text().splitlines()]
            self.assertGreaterEqual(sum(event.get("type") == "neuron_recycling" for event in events), 1)
            full = run(config)
            self.assertGreaterEqual(len(full["recycling_events"]), 1)

    def test_failures_and_interruptions_leave_records(self):
        with TemporaryDirectory() as folder:
            for name, exception, status in (("failed", RuntimeError("test failure"), "failed"),
                                            ("stopped", KeyboardInterrupt(), "interrupted")):
                path = Path(folder) / name
                with self.assertRaises(type(exception)):
                    with RunTracker(path, resolved(ProbeConfig()), tensorboard=False) as tracker:
                        tracker.scalars("train", {"q_loss": 1.25})
                        raise exception
                self.assertEqual(json.loads((path / "manifest.json").read_text())["status"], status)
                self.assertIn("1.25", (path / "train/scalars.csv").read_text())


class StateAndTableTests(unittest.TestCase):
    def test_reward_table_preserves_old_labels_and_missing_is_not_zero(self):
        table = TableRewardMemory()
        first = Transition(63, 0, ObservedReward(("protein", "carbs", "fats"), (2.0, 0.0, None)), 127, True)
        second = Transition(63, 0, ObservedReward(("protein", "carbs", "fats"), (None, 1.0, 3.0)), 127, True)
        table.observe(first)
        table.observe(second)
        self.assertEqual(table.predict([second], ("protein", "carbs", "fats")).tolist(), [[2.0, 1.0, 3.0]])

    def test_training_state_restores_identical_next_updates_for_both_agents(self):
        for environment, schedule, node, next_node in (("diagnostic_tree", DEFAULT_SCHEDULE, 3, 7),
                                                       ("ftn7", FTN_SCHEDULE, 63, 127)):
            with self.subTest(environment=environment):
                torch.manual_seed(2)
                config = ProbeConfig(environment=environment, batch_size=4, warmup=4, width=8,
                                     recycling=RecyclingConfig(method="cbp", maturity=1, replacement_rate=0.1))
                agent = TreeAgent(15 if environment == "diagnostic_tree" else 255, config)
                for stage in schedule[:2]:
                    agent.start_stage(stage)
                    schema = schedule[-1].known_ids
                    for index in range(4):
                        reward = ObservedReward(schema, tuple(float(index) if name in stage.active_ids else None
                                                            for name in schema))
                        agent.observe(Transition(node, index % 2, reward, next_node + index % 2, True))
                    agent.update()
                stream = io.BytesIO()
                torch.save(agent.training_state(), stream)
                stream.seek(0)
                restored = restore_agent(torch.load(stream, weights_only=True))
                for _ in range(3):
                    expected = agent.update()
                    actual = restored.update()
                    self.assertEqual(expected, actual)
                    self.assertTrue(all(torch.equal(left, right) for left, right in
                                        zip(agent.q.parameters(), restored.q.parameters())))


class AnalysisBoundaryTests(unittest.TestCase):
    def test_duplicate_seeds_and_different_settings_do_not_become_replicates(self):
        with TemporaryDirectory() as folder:
            config = ProbeConfig(steps_per_stage=6, eval_interval=3, batch_size=2, warmup=2, width=4)
            result = run(config)
            path = Path(folder) / "trial.json"
            path.write_text(json.dumps(result))
            rows, points = collect_runs([path], "evaluation", "all_seen/mean_regret")
            self.assertTrue(rows)
            self.assertTrue(all(point["n_seeds"] == 1 for point in points))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                collect_runs([path, path], "evaluation", "all_seen/mean_regret")
            with self.assertRaisesRegex(ValueError, "per-update"):
                collect_runs([path], "train", "q_loss")
            modified = deepcopy(result)
            modified["config"]["gamma"] = 0.9
            other = Path(folder) / "other.json"
            other.write_text(json.dumps(modified))
            with self.assertRaisesRegex(ValueError, "different environment"):
                collect_runs([path, other], "evaluation", "all_seen/mean_regret")


if __name__ == "__main__":
    unittest.main()
