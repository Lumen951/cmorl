import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cmorl.contracts import validate_schedule
from cmorl.envs import MaskedTree
from cmorl.evaluation import leaf_return
from cmorl.ftn import (
    FTN_OBJECTIVE_IDS,
    FTN_SCHEDULE,
    FTN_SOURCE_COMMIT,
    FTN_SOURCE_METADATA,
    FTN_SOURCE_SHA256,
    FTN_SOURCE_URL,
    MAX_SOURCE_BYTES,
    _parse_ftn_source,
    fetch_ftn_source,
    load_ftn_definition,
    node_coordinate,
)


def synthetic_source(rows=None):
    """Synthetic test values, never presented as the official reward table."""
    if rows is None:
        rows = [[leaf + objective / 10 for objective in range(6)] for leaf in range(128)]
    return ("FRUITS = " + repr({"5": [], "6": [], "7": rows})).encode()


class FTNContractTests(unittest.TestCase):
    def test_schedule_matches_official_phases_and_first_appearance(self):
        self.assertEqual(
            FTN_OBJECTIVE_IDS, ("protein", "carbs", "fats", "vitamins", "minerals", "water")
        )
        validate_schedule(FTN_SCHEDULE, FTN_OBJECTIVE_IDS)
        self.assertEqual(
            [tuple(FTN_OBJECTIVE_IDS.index(name) for name in stage.active_ids)
             for stage in FTN_SCHEDULE],
            [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)],
        )
        self.assertEqual(
            [stage.known_ids for stage in FTN_SCHEDULE],
            [FTN_OBJECTIVE_IDS[:count] for count in range(2, 7)],
        )

    def test_coordinates_cover_every_node_and_official_transitions(self):
        self.assertEqual(node_coordinate(0), (0, 0))
        for depth in range(8):
            for index in range(2 ** depth):
                node = 2 ** depth - 1 + index
                self.assertEqual(node_coordinate(node), (depth, index))
                if depth < 7:
                    for action in (0, 1):
                        self.assertEqual(
                            node_coordinate(2 * node + 1 + action),
                            (depth + 1, 2 * index + action),
                        )
        self.assertEqual(node_coordinate(254), (7, 127))
        for node in (-1, 255, True, 1.0, "1", None):
            with self.subTest(node=node), self.assertRaises(ValueError):
                node_coordinate(node)

    def test_synthetic_environment_masks_every_leaf_and_stops_at_depth_seven(self):
        definition = _parse_ftn_source(synthetic_source())
        self.assertEqual(definition.depth, 7)
        for stage in FTN_SCHEDULE:
            env = MaskedTree(definition, stage)
            for leaf, expected in enumerate(definition.leaf_rewards):
                with self.subTest(stage=stage.name, leaf=leaf):
                    self.assertEqual(node_coordinate(env.reset()), (0, 0))
                    for depth in range(1, 8):
                        step = env.step((leaf >> (7 - depth)) & 1)
                        self.assertEqual(step.terminated, depth == 7)
                        self.assertFalse(step.truncated)
                        self.assertEqual(node_coordinate(step.observation)[0], depth)
                        reward = expected if step.terminated else (0.0,) * 6
                        self.assertEqual(
                            step.reward.values,
                            tuple(value if name in stage.active_ids else None
                                  for name, value in zip(FTN_OBJECTIVE_IDS, reward)),
                        )
                    self.assertEqual(node_coordinate(step.observation), (7, leaf))
                    with self.assertRaises(RuntimeError):
                        env.step(0)
        self.assertEqual(leaf_return(definition, 127), definition.leaf_rewards[127])
        self.assertEqual(
            leaf_return(definition, 127, gamma=0.5),
            tuple(value * 0.5 ** 6 for value in definition.leaf_rewards[127]),
        )

    def test_metadata_pins_source_and_records_license_fact(self):
        self.assertEqual(FTN_SOURCE_COMMIT, "17473bc2b31eebdc7ae1a1c709597c0ad23f3859")
        self.assertEqual(
            FTN_SOURCE_SHA256,
            "82ece1eb4cadb3e631be9ad98d8abf48c91887e1d4336a8043597ac65e99ff44",
        )
        self.assertIn(FTN_SOURCE_COMMIT, FTN_SOURCE_URL)
        self.assertEqual(FTN_SOURCE_METADATA["source_url"], FTN_SOURCE_URL)
        self.assertEqual(FTN_SOURCE_METADATA["source_commit"], FTN_SOURCE_COMMIT)
        self.assertEqual(FTN_SOURCE_METADATA["source_sha256"], FTN_SOURCE_SHA256)
        self.assertEqual(
            FTN_SOURCE_METADATA["license"], "No repository-level license declaration found"
        )


class FTNSourceTests(unittest.TestCase):
    def test_pure_parser_preserves_row_and_objective_order(self):
        definition = _parse_ftn_source(synthetic_source())
        self.assertEqual(definition.objective_ids, FTN_OBJECTIVE_IDS)
        self.assertEqual(len(definition.leaf_rewards), 128)
        self.assertEqual(definition.leaf_rewards[17], tuple(17 + index / 10 for index in range(6)))

    def test_parser_does_not_execute_external_statements(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "executed"
            attack = f"\n__import__('pathlib').Path({str(marker)!r}).write_text('executed')\n"
            source = attack.encode() + synthetic_source() + attack.encode()
            self.assertEqual(_parse_ftn_source(source).depth, 7)
            self.assertFalse(marker.exists())
            with self.assertRaises(ValueError):
                _parse_ftn_source("FRUITS = {'7': " + attack.strip() + "}")
            self.assertFalse(marker.exists())

    def test_rejects_missing_or_ambiguous_table(self):
        for source in (
            "pass", "FRUITS = {}", "FRUITS = []", "FRUITS = {7: []}",
            "FRUITS = {}\nFRUITS = {}", "FRUITS = dict()", "FRUITS = {",
        ):
            with self.subTest(source=source), self.assertRaises(ValueError):
                _parse_ftn_source(source)

    def test_rejects_wrong_dimensions_and_nonfinite_or_nonnumeric_values(self):
        for rows in (
            [], [[0] * 6] * 127, [[0] * 6] * 129, [[0] * 5] * 128,
            [[0] * 7] * 128, [0] * 128, [[None] * 6] * 128,
            [[True] * 6] * 128, [["0"] * 6] * 128, [[10 ** 400] * 6] * 128,
        ):
            with self.subTest(first_row=rows[:1], count=len(rows)), self.assertRaises(ValueError):
                _parse_ftn_source(synthetic_source(rows))
        for literal in ("1e309", "-1e309", "float('nan')"):
            with self.subTest(literal=literal), self.assertRaises(ValueError):
                source = synthetic_source([[0] * 6] * 128).decode().replace("[0,", f"[{literal},", 1)
                _parse_ftn_source(source)

    def test_local_load_rejects_actual_hash_mismatch_before_parsing(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "fruit_data.py"
            source.write_bytes(synthetic_source())
            with patch("cmorl.ftn._parse_ftn_source") as parser:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    load_ftn_definition(source)
                parser.assert_not_called()

    def test_local_load_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "oversized.py"
            source.write_bytes(b" " * (MAX_SOURCE_BYTES + 1))
            with self.assertRaisesRegex(ValueError, "1 MiB"):
                load_ftn_definition(source)

    @patch("cmorl.ftn.urllib.request.urlopen")
    def test_fetch_verifies_bytes_before_creating_destination(self, urlopen):
        payload = b"synthetic downloader fixture, not official FTN data"
        urlopen.return_value = io.BytesIO(payload)
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "fruit_data.py"
            with patch("cmorl.ftn._verified_definition") as verify:
                def check_before_write(source):
                    self.assertEqual(source, payload)
                    self.assertFalse(destination.exists())
                verify.side_effect = check_before_write
                self.assertEqual(fetch_ftn_source(destination), destination.resolve())
                verify.assert_called_once_with(payload)
            self.assertEqual(destination.read_bytes(), payload)
        urlopen.assert_called_once_with(FTN_SOURCE_URL, timeout=30)

    @patch("cmorl.ftn.urllib.request.urlopen")
    def test_fetch_rejects_mismatch_or_oversize_without_writing(self, urlopen):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "fruit_data.py"
            for payload, message in ((synthetic_source(), "SHA-256"),
                                     (b" " * (MAX_SOURCE_BYTES + 1), "1 MiB")):
                with self.subTest(message=message):
                    urlopen.return_value = io.BytesIO(payload)
                    with self.assertRaisesRegex(ValueError, message):
                        fetch_ftn_source(destination)
                    self.assertFalse(destination.exists())

    @patch("cmorl.ftn.urllib.request.urlopen")
    def test_fetch_refuses_existing_files_and_symlinks_before_network(self, urlopen):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "fruit_data.py"
            destination.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                fetch_ftn_source(destination)
            self.assertEqual(destination.read_bytes(), b"keep")
            destination.unlink()
            destination.symlink_to(Path(directory) / "missing.py")
            with self.assertRaises(FileExistsError):
                fetch_ftn_source(destination)
        urlopen.assert_not_called()

    @patch("cmorl.ftn.urllib.request.urlopen")
    def test_fetch_refuses_project_source_destination(self, urlopen):
        project = Path(__file__).resolve().parents[1]
        with self.assertRaisesRegex(ValueError, "project source"):
            fetch_ftn_source(project / "src" / "cmorl" / "fruit_data.py")
        urlopen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
