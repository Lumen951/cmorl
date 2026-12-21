"""Boundary tests for the SPEC-022/023 multi-task age retention probe."""

from copy import deepcopy
import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import torch

from cmorl.age_retention_probe import (
    AgeRetentionOptions,
    OLD_OBJECTIVE_IDS,
    RetentionAgent,
    RetentionAgentConfig,
    RetentionStage,
    SCHEMA_IDS,
    _optimizer_state_digest,
    agent_parameter_digests,
    assert_optimizer_bound,
    clone_agent,
    completion_audit,
    cycle_stages,
    evaluate_policy,
    evaluation_grid,
    exact_pure_q,
    library_digest,
    library_summary,
    masked_library,
    network_digest,
    new_objective_stage,
    path_library,
    pure_objective_q_mse,
    run_experiment,
)
from cmorl.devices import isolated_rng
from cmorl.envs import TreeDefinition
from cmorl.evaluation import evaluate
from cmorl.ftn import load_ftn_definition
from cmorl.networks import FixedSlotFTNVectorQ

ASSET = "runs/assets/core3-ftn-17473bc2-20261203/fruit_data.py"


class FixedSlotNetworkTests(unittest.TestCase):
    def test_all_six_slots_exist_from_initialization(self):
        model = FixedSlotFTNVectorQ(8, SCHEMA_IDS)
        self.assertEqual(tuple(model.objective_ids), SCHEMA_IDS)
        self.assertEqual(len(model.heads), 6)
        before = sum(parameter.numel() for parameter in model.parameters())
        with self.assertRaises(ValueError):
            model.add_objectives(("protein",))
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), before)
        state = torch.zeros((3, 2))
        action = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        preferences = torch.full((3, 6), 1.0 / 6.0)
        output = model(state, action, preferences)
        self.assertEqual(tuple(output.shape), (3, 6))
        with self.assertRaises(ValueError):
            model(state, action, preferences[:, :2])


class StageAndDataBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.definition = load_ftn_definition(ASSET)
        cls.full_library = path_library(cls.definition, SCHEMA_IDS)

    def test_cycle_stages_separate_schema_encountered_and_active(self):
        stages = cycle_stages(1)
        self.assertEqual(len(stages), 4)
        self.assertEqual([stage.active_ids for stage in stages],
                         [("protein", "carbs"), ("carbs", "fats"),
                          ("fats", "vitamins"), ("vitamins", "protein")])
        self.assertEqual([stage.encountered_ids for stage in stages],
                         [("protein", "carbs"), ("protein", "carbs", "fats"),
                          ("protein", "carbs", "fats", "vitamins"),
                          ("protein", "carbs", "fats", "vitamins")])
        for stage in stages:
            self.assertEqual(stage.schema_ids, SCHEMA_IDS)
        # Every old objective is active exactly twice per cycle.
        counts = {name: sum(name in stage.active_ids for stage in stages)
                  for name in OLD_OBJECTIVE_IDS}
        self.assertEqual(counts, {name: 2 for name in OLD_OBJECTIVE_IDS})
        self.assertEqual(stages[-1].name, "cycle-1-stage-4")

    def test_unseen_slot_is_not_encountered_and_encountered_order_follows_schema(self):
        water = new_objective_stage("water")
        self.assertEqual(water.encountered_ids,
                         ("protein", "carbs", "fats", "vitamins", "water"))
        self.assertEqual(water.active_ids, ("vitamins", "water"))
        self.assertNotIn("minerals", water.encountered_ids)
        minerals = new_objective_stage("minerals")
        self.assertEqual(minerals.encountered_ids,
                         ("protein", "carbs", "fats", "vitamins", "minerals"))
        self.assertEqual(minerals.active_ids, ("vitamins", "minerals"))
        self.assertNotIn("water", minerals.encountered_ids)
        with self.assertRaises(ValueError):
            RetentionStage("bad", 1, 1, SCHEMA_IDS, ("water", "protein"), ("protein",))
        with self.assertRaises(ValueError):
            new_objective_stage("protein")

    def test_fixed_library_covers_all_paths_and_masks_only_active_labels(self):
        summary = library_summary(self.full_library)
        self.assertEqual(summary, {"transitions": 896, "unique_state_actions": 254,
                                   "unique_states": 127, "unique_nodes": 255,
                                   "terminal_transitions": 128, "leaves": 128})
        masked = masked_library(self.definition, self.full_library, ("protein", "carbs"))
        self.assertEqual(len(masked), 896)
        self.assertEqual([(row.state, row.action, row.next_state, row.terminated)
                          for row in masked],
                         [(row.state, row.action, row.next_state, row.terminated)
                          for row in self.full_library])
        for row in masked:
            lookup = dict(zip(row.reward.objective_ids, row.reward.values))
            self.assertIsNotNone(lookup["protein"])
            self.assertIsNotNone(lookup["carbs"])
            for name in ("fats", "vitamins", "minerals", "water"):
                self.assertIsNone(lookup[name])
        repeat = masked_library(self.definition, path_library(self.definition, SCHEMA_IDS),
                                ("protein", "carbs"))
        self.assertEqual(library_digest(repeat), library_digest(masked))

    def test_hidden_reward_values_do_not_change_history_state(self):
        rows = [list(row) for row in self.definition.leaf_rewards]
        for row in rows:
            row[4] = row[4] * -3.0 + 17.0
            row[5] = row[5] * 7.0 - 2.0
        altered = TreeDefinition(SCHEMA_IDS, tuple(tuple(row) for row in rows))

        def training_trace(definition):
            with isolated_rng(torch.device("cpu"), 17):
                agent = RetentionAgent(RetentionAgentConfig(
                    seed=17, width=8, batch_size=4, replay_capacity=1024,
                    learning_rate=0.001))
                library = path_library(definition, SCHEMA_IDS)
                for stage in cycle_stages(1):
                    agent.set_stage(stage)
                    agent.sync_target()
                    agent.observe_library(masked_library(definition, library,
                                                         stage.active_ids))
                    for _ in range(2):
                        agent.update()
                return agent

        original = training_trace(self.definition)
        changed = training_trace(altered)
        self.assertEqual(network_digest(original.q), network_digest(changed.q))
        self.assertEqual(network_digest(original.target), network_digest(changed.target))
        self.assertEqual(_optimizer_state_digest(original.q_optimizer),
                         _optimizer_state_digest(changed.q_optimizer))
        self.assertEqual(original.reward_table.state_dict(), changed.reward_table.state_dict())
        self.assertEqual(library_digest(original.replay.items),
                         library_digest(changed.replay.items))
        self.assertEqual(repr(original.batch_rng.getstate()),
                         repr(changed.batch_rng.getstate()))
        self.assertEqual(repr(original.preference_rng.getstate()),
                         repr(changed.preference_rng.getstate()))
        table_objectives = {name for entry in original.reward_table.values.values()
                            for name in entry}
        self.assertEqual(table_objectives, set(OLD_OBJECTIVE_IDS))


class AgentAndBranchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.definition = load_ftn_definition(ASSET)
        cls.full_library = path_library(cls.definition, SCHEMA_IDS)

    def _history_agent(self):
        with isolated_rng(torch.device("cpu"), 23):
            agent = RetentionAgent(RetentionAgentConfig(
                seed=23, width=8, batch_size=4, replay_capacity=1024,
                learning_rate=0.001))
            for stage in cycle_stages(1):
                agent.set_stage(stage)
                agent.sync_target()
                agent.observe_library(masked_library(
                    self.definition, self.full_library, stage.active_ids))
                for _ in range(2):
                    agent.update()
            return agent

    def test_completion_audit_reports_exact_equality_and_unseen_absence(self):
        snapshot = self._history_agent()
        stage = new_objective_stage("water")
        parent = clone_agent(snapshot)
        parent.set_stage(stage)
        parent.sync_target()
        switch_library = masked_library(self.definition, self.full_library,
                                        stage.active_ids)
        parent.observe_library(switch_library)
        audit = completion_audit(parent.reward_table, switch_library,
                                 stage.encountered_ids, self.full_library)
        self.assertEqual(len(audit), 5)
        for row in audit:
            self.assertTrue(row["exact_equal"], row)
            self.assertEqual(row["mismatches"], 0)
            self.assertEqual(row["max_abs_diff"], 0.0)
            self.assertEqual(row["checked"], 896)
        table_objectives = {name for entry in parent.reward_table.values.values()
                            for name in entry}
        self.assertEqual(table_objectives, set(stage.encountered_ids))
        self.assertNotIn("minerals", table_objectives)

    def test_clone_and_reset_only_change_q_optimizer(self):
        snapshot = self._history_agent()
        snapshot_digests = agent_parameter_digests(snapshot)
        snapshot_table = deepcopy(snapshot.reward_table.state_dict())
        snapshot_replay = library_digest(snapshot.replay.items)
        parent = clone_agent(snapshot)
        retain = clone_agent(parent)
        reset = clone_agent(parent)
        before_reset = agent_parameter_digests(reset)
        reset.reset_q_optimizer()
        assert_optimizer_bound(reset)
        self.assertEqual(len(reset.q_optimizer.state), 0)
        self.assertEqual(network_digest(retain.q), network_digest(reset.q))
        self.assertEqual(network_digest(retain.target), network_digest(reset.target))
        self.assertEqual(retain.reward_table.state_dict(), reset.reward_table.state_dict())
        self.assertEqual(library_digest(retain.replay.items), library_digest(reset.replay.items))
        self.assertEqual(repr(retain.batch_rng.getstate()), repr(reset.batch_rng.getstate()))
        self.assertEqual(repr(retain.preference_rng.getstate()),
                         repr(reset.preference_rng.getstate()))
        self.assertEqual(agent_parameter_digests(retain)["optimizer_state"],
                         snapshot_digests["optimizer_state"])
        self.assertNotEqual(_optimizer_state_digest(reset.q_optimizer),
                            before_reset["optimizer_state"])
        self.assertEqual(snapshot.reward_table.state_dict(), snapshot_table)
        self.assertEqual(library_digest(snapshot.replay.items), snapshot_replay)
        # A branch update never writes back to its parent or the snapshot.
        stage = new_objective_stage("water")
        retain.set_stage(stage)
        retain.sync_target()
        retain.observe_library(masked_library(self.definition, self.full_library,
                                              stage.active_ids))
        retain.update(batch_indices=[0, 1, 2, 3], local_update=1)
        self.assertEqual(network_digest(snapshot.q), snapshot_digests["q"])
        self.assertEqual(network_digest(parent.q), snapshot_digests["q"])
        self.assertEqual(network_digest(retain.q) == snapshot_digests["q"], False)

    def test_evaluation_matches_exact_enumeration_and_does_not_mutate_rng(self):
        snapshot = self._history_agent()
        stage = new_objective_stage("water")
        parent = clone_agent(snapshot)
        parent.set_stage(stage)
        parent.sync_target()
        parent.observe_library(masked_library(self.definition, self.full_library,
                                              stage.active_ids))
        metadata = evaluation_grid(stage.encountered_ids, "water")
        self.assertEqual(sum(1 for row in metadata if row["group"] == "pure_old"), 4)
        self.assertEqual(sum(1 for row in metadata if row["group"] == "pure_new"), 1)
        self.assertEqual(sum(1 for row in metadata if row["group"] == "trained_old_pair"), 4 * 41)
        self.assertEqual(sum(1 for row in metadata if row["group"] == "untrained_old_pair"), 2 * 41)
        self.assertEqual(sum(1 for row in metadata if row["group"] == "new_old_pair"), 4 * 41)
        rng_before = repr(parent.batch_rng.getstate())
        torch_before = torch.random.get_rng_state().clone()
        digest_before = network_digest(parent.q)
        rows = evaluate_policy(parent, self.definition, metadata, 1.0)

        def policy(node, weights):
            preferences = torch.tensor([weights], dtype=torch.float32, device=parent.device)
            values = parent.action_values(parent.q, parent.states([node]), preferences)
            return int((values * preferences.unsqueeze(1)).sum(-1).argmax(-1).item())

        selected = [0, 4, 5, 45, 128, 333, 414 - 1]
        for index in selected:
            row, meta = rows[index], metadata[index]
            reference = evaluate(self.definition, policy, tuple(meta["weights"]), 1.0)
            self.assertEqual(row["leaf"], reference["leaf"])
            self.assertAlmostEqual(row["utility"], reference["utility"], places=5)
            self.assertAlmostEqual(row["oracle_utility"], reference["oracle_utility"], places=5)
            self.assertAlmostEqual(row["regret"], reference["utility_regret"], places=5)
            self.assertEqual(len(row["return"]), 6)
        exact = exact_pure_q(self.definition, 5, 0.99)
        self.assertEqual(tuple(exact.shape), (127, 2))
        nodes = list(range(127))
        for index, node in enumerate(nodes):
            depth = (node + 1).bit_length() - 1
            for action in (0, 1):
                child = 2 * node + 1 + action
                child_depth = (child + 1).bit_length() - 1
                leaves = []
                for leaf in range(128):
                    leaf_node = 127 + leaf
                    if ((leaf_node + 1) >> (7 - child_depth)) - 1 == child:
                        leaves.append(self.definition.leaf_rewards[leaf][5])
                expected = max(leaves) * 0.99 ** (6 - depth)
                self.assertAlmostEqual(float(exact[index, action]), expected, places=6)
        pure_weights = [1.0 if name == "water" else 0.0 for name in SCHEMA_IDS]
        mse = pure_objective_q_mse(parent, exact, 5, pure_weights)
        self.assertTrue(torch.isfinite(torch.tensor(mse)))
        self.assertEqual(repr(parent.batch_rng.getstate()), rng_before)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_before))
        self.assertEqual(network_digest(parent.q), digest_before)


class EndToEndProbeTests(unittest.TestCase):
    def _options(self, output, mode="main"):
        return AgeRetentionOptions(
            asset=ASSET, output=str(output), seed=0, width=8,
            updates_per_stage=2, adaptation_updates=5, snapshot_cycles=(1, 2),
            batch_size=4, replay_capacity=1024, learning_rate=0.001,
            early_steps=(1, 2, 5), eval_interval=10, observation_mode=mode)

    def test_tiny_probe_runs_saves_hashes_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "probe"
            manifest = run_experiment(self._options(output))
            self.assertEqual(manifest["status"], "completed")
            self.assertIn("adaptation-metrics.csv", manifest["artifacts"])
            self.assertIn("adaptation-evaluations.csv.gz", manifest["artifacts"])
            self.assertIn("history-metrics.csv", manifest["artifacts"])
            self.assertIn("summary.json", manifest["artifacts"])
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(sorted(summary["branch_summaries"]), ["16", "8"])
            for age, document in summary["branch_summaries"].items():
                self.assertEqual(int(age), 4 * 2 * int(document["retain"]["cycle"]))
                self.assertTrue(document["_audit"]["completion_exact_equal"])
                self.assertEqual(document["_audit"]["unseen_present_in_table"], [])
                for name in ("retain", "reset_optimizer"):
                    self.assertIn(name, document)
                    self.assertEqual(document[name]["age_update"], int(age))
                    self.assertEqual(len(document[name]["pure_new_regret_curve"]), 4)
                check = summary["branch_initial_checks"][
                    f"{document['retain']['cycle']}:reset_optimizer"]
                self.assertTrue(check["q_equal"])
                self.assertTrue(check["target_equal"])
                self.assertTrue(check["reward_table_equal"])
                self.assertTrue(check["replay_equal"])
                self.assertTrue(check["rng_equal"])
                self.assertFalse(check["optimizer_state_equal"])
            with gzip.open(output / "adaptation-evaluations.csv.gz", "rt") as handle:
                header = next(csv.reader(handle))
            self.assertIn("oracle_utility", header)
            self.assertIn("r_water", header)
            with self.assertRaises(FileExistsError):
                run_experiment(self._options(output))

    def test_main_and_full_reference_are_identical_with_complete_table(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            main_output = base / "main"
            reference_output = base / "reference"
            main_options = AgeRetentionOptions(
                asset=ASSET, output=str(main_output), seed=0, width=8,
                updates_per_stage=1, adaptation_updates=3, snapshot_cycles=(1,),
                batch_size=4, replay_capacity=1024, learning_rate=0.001,
                early_steps=(1, 3), eval_interval=10, observation_mode="main")
            reference_options = AgeRetentionOptions(
                asset=ASSET, output=str(reference_output), seed=0, width=8,
                updates_per_stage=1, adaptation_updates=3, snapshot_cycles=(1,),
                batch_size=4, replay_capacity=1024, learning_rate=0.001,
                early_steps=(1, 3), eval_interval=10,
                observation_mode="full_reference")
            run_experiment(main_options)
            run_experiment(reference_options)
            main = json.loads((main_output / "summary.json").read_text())
            reference = json.loads((reference_output / "summary.json").read_text())
            age = str(4)
            self.assertTrue(main["completion_audits"]["1"]["completion_exact_equal"])
            self.assertTrue(reference["completion_audits"]["1"]["completion_exact_equal"])
            for branch in ("retain", "reset_optimizer"):
                main_branch = main["branch_summaries"][age][branch]
                reference_branch = reference["branch_summaries"][age][branch]
                self.assertEqual(main_branch["pure_new_regret_curve"],
                                 reference_branch["pure_new_regret_curve"])
                self.assertEqual(main_branch["final"], reference_branch["final"])

    def test_history_only_scan_skips_adaptation_and_records_cycle_ends(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "scan"
            options = AgeRetentionOptions(
                asset=ASSET, output=str(output), seed=0, width=8,
                updates_per_stage=1, adaptation_updates=3, snapshot_cycles=(1, 2),
                batch_size=4, replay_capacity=1024, learning_rate=0.001,
                early_steps=(1, 2), eval_interval=10, observation_mode="main",
                history_only=True, evaluate_history_cycles_only=True)
            manifest = run_experiment(options)
            self.assertEqual(manifest["status"], "completed")
            self.assertIn("history-metrics.csv", manifest["artifacts"])
            self.assertIn("history-stages.csv", manifest["artifacts"])
            self.assertIn("optimizer-snapshot.csv", manifest["artifacts"])
            self.assertNotIn("adaptation-metrics.csv", manifest["artifacts"])
            self.assertNotIn("adaptation-evaluations.csv.gz", manifest["artifacts"])
            summary = json.loads((output / "summary.json").read_text())
            self.assertTrue(summary["history_only"])
            self.assertEqual(summary["history_cycles_completed"], 2)
            self.assertEqual(summary["branch_summaries"], {})
            with (output / "history-metrics.csv").open(newline="") as handle:
                metrics = list(csv.DictReader(handle))
            self.assertEqual([(row["cycle"], row["stage_index"]) for row in metrics],
                             [("1", "4"), ("2", "4")])
            with (output / "optimizer-snapshot.csv").open(newline="") as handle:
                optimizer = list(csv.DictReader(handle))
            self.assertEqual(sorted({row["cycle"] for row in optimizer}), ["1", "2"])
            with (output / "history-stages.csv").open(newline="") as handle:
                stages = list(csv.DictReader(handle))
            self.assertEqual(len(stages), 8)
            for row in stages:
                self.assertEqual(row["schema_ids"], "|".join(SCHEMA_IDS))
                self.assertNotIn("water", row["encountered_ids"])
                self.assertNotIn("minerals", row["encountered_ids"])

    def test_extended_snapshot_list_does_not_perturb_history_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            shared = dict(
                asset=ASSET, seed=0, width=8, updates_per_stage=1,
                adaptation_updates=2, batch_size=4, replay_capacity=1024,
                learning_rate=0.001, early_steps=(1, 2), eval_interval=10,
                observation_mode="main", evaluate_history_cycles_only=True)
            first = AgeRetentionOptions(output=str(base / "short"), snapshot_cycles=(1, 2), **shared)
            second = AgeRetentionOptions(output=str(base / "extended"), snapshot_cycles=(2, 3), **shared)
            run_experiment(first)
            run_experiment(second)
            def history_rows(run):
                with (run / "history-metrics.csv").open(newline="") as handle:
                    return {(row["cycle"], row["stage_index"]): row
                            for row in csv.DictReader(handle)}
            short_rows = history_rows(base / "short")
            extended_rows = history_rows(base / "extended")
            self.assertEqual(sorted(extended_rows), [("1", "4"), ("2", "4"), ("3", "4")])
            for key in (("1", "4"), ("2", "4")):
                self.assertEqual(short_rows[key], extended_rows[key])
            def optimizer_rows(run):
                with (run / "optimizer-snapshot.csv").open(newline="") as handle:
                    return {(row["cycle"], row["parameter_index"]): row
                            for row in csv.DictReader(handle)}
            short_optimizer = optimizer_rows(base / "short")
            extended_optimizer = optimizer_rows(base / "extended")
            shared_keys = [key for key in short_optimizer if key in extended_optimizer]
            self.assertEqual(sorted({key[0] for key in shared_keys}), ["2"])
            for key in shared_keys:
                self.assertEqual(short_optimizer[key], extended_optimizer[key])



if __name__ == "__main__":
    unittest.main()
