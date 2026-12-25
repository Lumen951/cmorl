#!/usr/bin/env python3
"""Read-only fixed-panel evaluation for Hopper snapshots (SPEC-026).

Every policy/preference pair is evaluated on independent reset seeds
9300--9319 by default, one greedy episode per initial seed.  All five true
rewards, episode length, termination reason, mean height and action effort are
recorded.  This is an isolated diagnostic: it never writes to a snapshot or
training replay.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from cmorl.hopper_policy import PreferenceActor
from cmorl.mo_hopper import MOHopperEnv, DEFAULT_MODEL, OBJECTIVES, preference_vector

STANDARD_PREFERENCES = (
    ("energy_jump", (3, 1), 0.5),
    ("forward_energy_w50", (0, 3), 0.5),
    ("forward_energy_w70", (0, 3), 0.7),
    ("energy_low", (3, 4), 0.5),
    ("low_forward", (4, 0), 0.5),
)
PROFILE_PAIRS = (("forward_energy", (0, 3)), ("energy_low", (3, 4)), ("low_forward", (4, 0)))
PROFILE_WEIGHTS = tuple(round(value, 1) for value in np.linspace(0.0, 1.0, 11))


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_actor(path: Path) -> PreferenceActor:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = payload.get("config", {})
    actor = PreferenceActor(
        obs_dim=11,
        preference_dim=len(OBJECTIVES),
        action_dim=3,
        hidden_dim=int(config.get("hidden_dim", 256)),
        layers=int(config.get("layers", 2)),
    )
    actor.load_state_dict(payload["models"]["actor"])
    actor.eval()
    return actor


def parse_policy(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("use LABEL=PATH")
    label, path = text.split("=", 1)
    if not label or not path:
        raise argparse.ArgumentTypeError("use LABEL=PATH")
    return label, Path(path)


def parse_seeds(text: str) -> tuple[int, ...]:
    if ":" in text:
        start, stop = text.split(":", 1)
        return tuple(range(int(start), int(stop)))
    return tuple(int(part) for part in text.split(",") if part)


def episode(actor: PreferenceActor, preference: np.ndarray, seed: int) -> dict:
    env = MOHopperEnv(seed=seed)
    try:
        obs = env.reset()
        pref = torch.as_tensor(preference, dtype=torch.float32).unsqueeze(0)
        returns = np.zeros(len(OBJECTIVES), dtype=np.float64)
        heights, efforts = [], []
        length = 0
        terminated = truncated = False
        while True:
            with torch.no_grad():
                action = actor(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0), pref)
                action = action.squeeze(0).numpy()
            obs, reward, terminated, truncated, info = env.step(action)
            returns += reward
            heights.append(float(info["height"]))
            efforts.append(float(action @ action))
            length += 1
            if terminated or truncated:
                break
    finally:
        env.close()
    return {
        "length": length,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "mean_height": mean(heights),
        "mean_effort": mean(efforts),
        "action_squared_sum": float(sum(efforts)),
        "weighted_return": float(returns @ preference),
        **{name: float(returns[index]) for index, name in enumerate(OBJECTIVES)},
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=parse_policy, action="append", required=True,
                        help="LABEL=PATH to a Hopper snapshot; repeat for comparisons")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=parse_seeds, default=tuple(range(9300, 9320)))
    parser.add_argument("--profile", action="store_true",
                        help="also sweep the three old pairs over first weight 0..1 step 0.1")
    args = parser.parse_args()
    if not args.seeds:
        parser.error("at least one seed is required")
    if args.out.exists():
        parser.error("--out must be a new directory")
    torch.set_num_threads(1)
    started = perf_counter()
    args.out.mkdir(parents=True)
    preferences = list(STANDARD_PREFERENCES)
    if args.profile:
        for pair_name, active in PROFILE_PAIRS:
            for weight in PROFILE_WEIGHTS:
                preferences.append((f"{pair_name}_w{int(round(weight * 100)):02d}", active, weight))
    rows = []
    sources = {}
    for label, path in args.policy:
        if path.is_file():
            sources[label] = digest(path)
        else:
            raise SystemExit(f"snapshot not found: {path}")
        actor = load_actor(path)
        for pref_name, active, weight in preferences:
            preference = preference_vector(active, weight=weight)
            for seed in args.seeds:
                row = {
                    "policy": label,
                    "preference": pref_name,
                    "active_0": OBJECTIVES[active[0]],
                    "active_1": OBJECTIVES[active[1]],
                    "weight_first": weight,
                    "reset_seed": seed,
                    "episode": 0,
                    "mean_height": None,
                    "mean_effort": None,
                }
                outcome = episode(actor, preference, seed)
                row.update(outcome)
                rows.append(row)
    summary = []
    groups = {}
    for row in rows:
        groups.setdefault((row["policy"], row["preference"], row["active_0"],
                           row["active_1"], row["weight_first"]), []).append(row)
    for (policy, pref_name, active_0, active_1, weight), group in groups.items():
        summary.append({
            "policy": policy, "preference": pref_name, "active_0": active_0,
            "active_1": active_1, "weight_first": weight, "episodes": len(group),
            "mean_length": mean(row["length"] for row in group),
            "terminated_fraction": mean(float(row["terminated"]) for row in group),
            "truncated_fraction": mean(float(row["truncated"]) for row in group),
            "mean_height": mean(row["mean_height"] for row in group),
            "mean_effort": mean(row["mean_effort"] for row in group),
            "mean_weighted_return": mean(row["weighted_return"] for row in group),
            **{f"mean_{name}": mean(row[name] for row in group) for name in OBJECTIVES},
        })
    write_csv(args.out / "fixed-panel.csv", rows)
    write_csv(args.out / "fixed-panel-summary.csv", summary)
    audit = {
        "policies": {label: str(path) for label, path in args.policy},
        "snapshot_sha256": sources,
        "script": digest(Path(__file__)),
        "xml": digest(DEFAULT_MODEL),
        "seeds": list(args.seeds),
        "preferences": [name for name, _, _ in preferences],
        "profile": bool(args.profile),
        "rows": len(rows),
        "seconds": perf_counter() - started,
    }
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"episodes": len(rows), "seconds": audit["seconds"]}, indent=2))


if __name__ == "__main__":
    main()
