"""Pinned official FTN-7 data boundary; use its definition with MaskedTree.

No data is bundled or downloaded on import. Only load_ftn_definition accepts
benchmark data; the private AST parser also permits synthetic tables for tests.
"""

import argparse
import ast
import hashlib
from math import isfinite
from pathlib import Path
import urllib.request

from .contracts import ObjectiveStage, validate_schedule
from .envs import TreeDefinition


FTN_OBJECTIVE_IDS = ("protein", "carbs", "fats", "vitamins", "minerals", "water")
FTN_SCHEDULE = tuple(
    ObjectiveStage(f"phase-{index + 1}", FTN_OBJECTIVE_IDS[:index + 2], FTN_OBJECTIVE_IDS[index:index + 2])
    for index in range(5)
)
FTN_SOURCE_COMMIT = "17473bc2b31eebdc7ae1a1c709597c0ad23f3859"
FTN_SOURCE_URL = (
    f"https://raw.githubusercontent.com/lilh76/CORe3/{FTN_SOURCE_COMMIT}"
    "/src/envs/ftn/ftn/envs/fruit_data/fruit_data.py"
)
FTN_SOURCE_SHA256 = "82ece1eb4cadb3e631be9ad98d8abf48c91887e1d4336a8043597ac65e99ff44"
FTN_SOURCE_METADATA = {
    "source_url": FTN_SOURCE_URL,
    "source_commit": FTN_SOURCE_COMMIT,
    "source_sha256": FTN_SOURCE_SHA256,
    "license": "No repository-level license declaration found",
}
MAX_SOURCE_BYTES = 1024 * 1024


def _parse_ftn_source(source: bytes | str) -> TreeDefinition:
    """Read the literal FRUITS['7'] table without executing source code.

    This helper does not authenticate the source. Public loading and fetching
    always verify the pinned SHA-256 first.
    """
    try:
        module = ast.parse(source)
        values = [
            statement.value
            for statement in module.body
            if isinstance(statement, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "FRUITS"
                    for target in statement.targets)
        ]
        if len(values) != 1:
            raise ValueError("Source must have one literal FRUITS assignment")
        fruits = ast.literal_eval(values[0])
    except (SyntaxError, TypeError, RecursionError) as error:
        raise ValueError("Invalid FTN source syntax or literal") from error
    if not isinstance(fruits, dict) or "7" not in fruits:
        raise ValueError("Source must contain the string key FRUITS['7']")
    rows = fruits["7"]
    if not isinstance(rows, (list, tuple)) or len(rows) != 128:
        raise ValueError("FTN-7 rewards must have exactly 128 rows")
    rewards = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 6:
            raise ValueError("FTN-7 rewards must have exactly six columns")
        if any(type(value) not in (int, float) for value in row):
            raise ValueError("FTN-7 rewards must be finite numeric values")
        try:
            reward = tuple(float(value) for value in row)
        except OverflowError as error:
            raise ValueError("FTN-7 rewards must be finite numeric values") from error
        if not all(map(isfinite, reward)):
            raise ValueError("FTN-7 rewards must be finite numeric values")
        rewards.append(reward)
    return TreeDefinition(FTN_OBJECTIVE_IDS, tuple(rewards))


def _verified_definition(source: bytes) -> TreeDefinition:
    if len(source) > MAX_SOURCE_BYTES:
        raise ValueError("FTN source exceeds the 1 MiB limit")
    if hashlib.sha256(source).hexdigest() != FTN_SOURCE_SHA256:
        raise ValueError("FTN source SHA-256 does not match the pinned official file")
    return _parse_ftn_source(source)


def load_ftn_definition(path: str | Path) -> TreeDefinition:
    """Load an explicitly supplied local official source, with no network access."""
    with Path(path).open("rb") as source:
        return _verified_definition(source.read(MAX_SOURCE_BYTES + 1))


def fetch_ftn_source(destination: str | Path) -> Path:
    """Explicitly fetch pinned data to a new path; never replace an existing file.

    In this checkout downloads belong under runs/ or outside the project, rather
    than among versioned source files. The destination's parent must exist.
    """
    path = Path(destination).expanduser().resolve()
    project = Path(__file__).resolve().parents[2]
    if path.is_relative_to(project) and not path.is_relative_to(project / "runs"):
        raise ValueError("Download FTN data under runs/ or outside the project source")
    # lexists semantics also reject dangling symlinks before requesting any data.
    original = Path(destination).expanduser()
    if original.exists() or original.is_symlink() or path.exists():
        raise FileExistsError(f"Refusing to overwrite FTN destination: {original}")
    with urllib.request.urlopen(FTN_SOURCE_URL, timeout=30) as response:
        source = response.read(MAX_SOURCE_BYTES + 1)
    _verified_definition(source)
    with path.open("xb") as output:
        output.write(source)
    return path


def node_coordinate(node: int) -> tuple[int, int]:
    """Map a heap node to official (depth, index), from (0, 0) to depth 7."""
    if type(node) is not int or not 0 <= node < 255:
        raise ValueError("FTN-7 node must be an integer in [0, 254]")
    depth = (node + 1).bit_length() - 1
    return depth, node - (2 ** depth - 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Explicitly download the pinned official FTN data")
    parser.add_argument("destination", type=Path, help="New path under runs/ or outside the project")
    args = parser.parse_args()
    path = fetch_ftn_source(args.destination)
    print(path)


validate_schedule(FTN_SCHEDULE, FTN_OBJECTIVE_IDS)

if __name__ == "__main__":
    main()
