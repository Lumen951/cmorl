#!/usr/bin/env python3
"""Summarize SPEC-027 Phase 2B runs and check the frozen acceptance criteria.

Example::

    uv run --locked python scripts/analyze_hopper_phase2b.py \
        --run A=runs/hopper-phase2b-pilot-a-s203-20261227 \
        --run shared=runs/hopper-phase2b-pilot-shared-s203-20261227 \
        --output runs/hopper-phase2b-pilot-analysis-20261227

The script is read-only for every run directory and writes a new analysis
directory.  Primary checks use the ``final`` snapshot; ``best_dev`` is reported
separately so a post-hoc best checkpoint cannot replace the final policy.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="append", default=[], metavar="NAME=DIR",
        help="named Phase 2B run directory; repeat for A, B, C, J, shared",
    )
    parser.add_argument("--output", type=Path, required=True, help="new analysis directory")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def parse_bool(value) -> bool:
    return str(value).strip().lower() == "true"


def float_or_none(value):
    if value is None or str(value).strip() == "":
        return None
    return float(value)


def retention_checks(manifests: dict, dev_curve: list[dict], checks: dict) -> dict:
    """Apply the same physical gates at three distinct scheduled checkpoints."""
    records = {}
    for row in dev_curve:
        key = (row['run'], int(row['env_step']), row['request'])
        if key in records and records[key] != row:
            raise ValueError(f'conflicting development rows: {key}')
        records[key] = row
    result = {}
    for name, manifest in manifests.items():
        config = manifest['config']
        task = manifest['task']
        end, interval = config['steps'], config['eval_every']
        shared = task == 'shared'
        requests = ('A', 'B', 'C') if shared else (task,)
        points = []
        for step in (end - 2 * interval, end - interval, end):
            rows = {req: records.get((name, step, req)) for req in requests}
            if task == 'C':
                rows['A'] = records.get(('A', step, 'A'))
            point = {'step': step, 'passed': False}
            points.append(point)
            if not all(rows.values()):
                point['missing'] = [req for req, row in rows.items() if not row]
                continue
            passed = all(int(rows[req]['episodes']) == 32 and int(rows[req]['success_count']) >= 26
                         for req in requests)
            if shared or task == 'C':
                gap = float(rows['C']['mean_torso_height_m']) - float(rows['A']['mean_torso_height_m'])
                point['height_gap_C_minus_A_m'] = gap
                passed = passed and gap <= -0.1
            if shared:
                gap = float(rows['B']['mean_speed_mps']) - float(rows['A']['mean_speed_mps'])
                point['speed_gap_B_minus_A_mps'] = gap
                passed = passed and gap >= 0.5
            point['passed'] = passed
        final = checks.get('shared_final', {}) if shared else checks['experts_final'].get(task, {})
        held = all(point['passed'] for point in points)
        result[name] = {'points': points, 'held': held, 'stable': held and bool(final.get('passed'))}
    return result


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise SystemExit(f"analysis output already exists: {args.output}")
    runs: dict[str, Path] = {}
    for item in args.run:
        if "=" not in item:
            raise SystemExit(f"--run must be NAME=DIR, got {item!r}")
        name, folder = item.split("=", 1)
        if name in runs:
            raise SystemExit(f"duplicate run name: {name}")
        path = Path(folder).resolve()
        if not (path / "manifest.json").is_file():
            raise SystemExit(f"missing manifest in {path}")
        runs[name] = path
    if not runs:
        raise SystemExit("at least one --run is required")
    manifests: dict[str, dict] = {}
    episodes: dict[str, list[dict]] = {}
    acceptance_summary: dict[str, list[dict]] = {}
    dev_curve: list[dict] = []
    train_tail: list[dict] = []
    for name, path in runs.items():
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if manifest['status'] != 'completed' or manifest['task'] != name:
            raise SystemExit(f'{name}: expected a completed run named after its task')
        config = manifest['config']
        if manifest['progress']['step'] != config['steps']:
            raise SystemExit(f'{name}: incomplete step budget')
        if manifests:
            reference = next(iter(manifests.values()))['config']
            for key in ('seed', 'reward', 'dev_seeds', 'accept_seeds', 'eval_every'):
                if reference[key] != config[key]:
                    raise SystemExit(f'{name}: mismatched {key}')
        manifests[name] = manifest
        ep_path = path / "evaluation" / "acceptance_episodes.csv"
        summary_path = path / "evaluation" / "acceptance_summary.csv"
        if not ep_path.is_file() or not summary_path.is_file():
            raise SystemExit(f"run {name} has no acceptance artifacts")
        episodes[name] = read_csv(ep_path)
        acceptance_summary[name] = read_csv(summary_path)
        expected_seeds = set(config['accept_seeds'])
        if len(expected_seeds) != 32:
            raise SystemExit(f'{name}: expected 32 acceptance seeds')
        for policy in ('zero', 'best_dev', 'final'):
            for request in config['request_tasks']:
                panel = [r for r in episodes[name] if r['policy'] == policy and r['task'] == request]
                summaries = [r for r in acceptance_summary[name]
                             if r['policy'] == policy and r['request'] == request]
                if (len(panel) != 32 or {int(r['reset_seed']) for r in panel} != expected_seeds
                        or len(summaries) != 1 or int(summaries[0]['episodes']) != 32
                        or int(summaries[0]['success_count']) != sum(parse_bool(r['base_success']) for r in panel)):
                    raise SystemExit(f'{name}: inconsistent acceptance panel {policy}/{request}')
        dev_path = path / "evaluation" / "dev_curve.csv"
        if dev_path.is_file():
            for row in read_csv(dev_path):
                dev_curve.append({"run": name, **row})
        scalar_path = path / "train" / "scalars.csv"
        if scalar_path.is_file():
            rows = read_csv(scalar_path)
            if rows:
                tail = rows[-1]
                train_tail.append(
                    {
                        "run": name,
                        "env_steps": tail.get("env_steps"),
                        "critic_updates": tail.get("critic_updates"),
                        "actor_updates": tail.get("actor_updates"),
                        "critic_loss": tail.get("critic_loss"),
                        "actor_loss": tail.get("actor_loss"),
                        "critic_q_abs": tail.get("critic_q_abs"),
                        "critic_target_abs": tail.get("critic_target_abs"),
                        "critic_td_abs": tail.get("critic_td_abs"),
                        "critic_grad_norm": tail.get("critic_grad_norm"),
                        "actor_grad_norm": tail.get("actor_grad_norm"),
                        "replay_age_mean": tail.get("replay_age_mean"),
                        "actor_param_delta_l2": tail.get("actor_param_delta_l2"),
                        "critic_param_delta_l2": tail.get("critic_param_delta_l2"),
                    }
                )

    def rows_for(name: str, policy: str) -> dict[str, dict[int, dict]]:
        selected: dict[str, dict[int, dict]] = {}
        for row in episodes.get(name, []):
            if row["policy"] != policy:
                continue
            request = row["task"]
            selected.setdefault(request, {})[int(row["reset_seed"])] = row
        return selected

    def summary_row(name: str, policy: str, request: str) -> dict | None:
        for row in acceptance_summary.get(name, []):
            if row["policy"] == policy and row["request"] == request:
                return row
        return None

    check_rows: list[dict] = []
    result: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runs": {},
        "checks": {},
    }
    for name, path in runs.items():
        manifest = manifests[name]
        result["runs"][name] = {
            "path": str(path),
            "status": manifest.get("status"),
            "task": manifest.get("task"),
            "seed": manifest.get("seed"),
            "steps": manifest.get("config", {}).get("steps"),
            "reward_version": manifest.get("config", {}).get("reward_version"),
            "git": manifest.get("git"),
            "progress": manifest.get("progress"),
            "dev_best": manifest.get("dev_best"),
            "manifest_sha256": sha256(path / "manifest.json"),
        }

    policy_names = ("zero", "best_dev", "final")
    for policy in policy_names:
        # C height relative to the A expert under the same policy label.
        a_rows = rows_for("A", policy).get("A", {})
        a_heights = {
            seed: float_or_none(row["mean_torso_height_m"])
            for seed, row in a_rows.items()
            if float_or_none(row["mean_torso_height_m"]) is not None
        }
        a_mean_height = statistics.mean(a_heights.values()) if a_heights else None
        for name in sorted(runs):
            task = str(manifests[name].get("task"))
            request_tasks = ["A", "B", "C"] if task == "shared" else [task]
            for request in request_tasks:
                summary = summary_row(name, policy, request)
                if summary is None:
                    continue
                episode_rows = rows_for(name, policy).get(request, {})
                mean_height = float_or_none(summary.get("mean_torso_height_m"))
                mean_speed = float_or_none(summary.get("mean_speed_mps"))
                speed_error = float_or_none(summary.get("mean_abs_speed_error_mps"))
                success_count = int(summary["success_count"])
                episodes_n = int(summary["episodes"])
                height_gap = None
                if task == "C" and request == "C" and mean_height is not None and a_mean_height is not None:
                    height_gap = mean_height - a_mean_height
                if task == "shared" and request == "C" and mean_height is not None:
                    shared_a = summary_row(name, policy, "A")
                    if shared_a is not None:
                        a_h = float_or_none(shared_a.get("mean_torso_height_m"))
                        if a_h is not None:
                            height_gap = mean_height - a_h
                check_rows.append(
                    {
                        "policy": policy,
                        "run": name,
                        "task": task,
                        "request": request,
                        "episodes": episodes_n,
                        "base_success_count": success_count,
                        "healthy_full_count": int(summary["healthy_full_count"]),
                        "mean_speed_mps": mean_speed,
                        "mean_abs_speed_error_mps": speed_error,
                        "mean_torso_height_m": mean_height,
                        "a_expert_mean_torso_height_m": a_mean_height if task == "C" else None,
                        "height_gap_vs_a_m": height_gap,
                        "mean_distance_m": float_or_none(summary.get("mean_distance_m")),
                        "jump_event_count_total": summary.get("jump_event_count_total"),
                        "mean_weighted_return": float_or_none(summary.get("mean_weighted_return")),
                        "termination_causes": summary.get("termination_causes"),
                        "jump_failure_totals": summary.get("jump_failure_totals"),
                        "low_posture_paired_count": sum(
                            1 for seed, row in episode_rows.items()
                            if seed in a_heights
                            and parse_bool(row["base_success"])
                            and float_or_none(row["mean_torso_height_m"]) is not None
                            and float_or_none(row["mean_torso_height_m"]) <= a_heights[seed] - 0.1
                        ) if task == "C" and request == "C" else None,
                    }
                )

    # Expert checks: use final as primary, best_dev reported alongside.
    for policy in ("final", "best_dev"):
        expert_checks = {}
        for task in ("A", "B", "C", "J"):
            if task not in runs:
                continue
            row = next(
                (item for item in check_rows
                 if item["policy"] == policy and item["run"] == task and item["request"] == task),
                None,
            )
            if row is None:
                continue
            passed = row["base_success_count"] >= 26
            if task == "C":
                gap = row["height_gap_vs_a_m"]
                passed = passed and gap is not None and gap <= -0.1
            expert_checks[task] = {
                "base_success_count": row["base_success_count"],
                "episodes": row["episodes"],
                "success_fraction": row["base_success_count"] / row["episodes"],
                "height_gap_vs_a_m": row["height_gap_vs_a_m"],
                "low_posture_paired_count": row["low_posture_paired_count"],
                "passed": bool(passed),
            }
        result["checks"][f"experts_{policy}"] = expert_checks

    for policy in ("final", "best_dev"):
        for name in sorted(runs):
            if manifests[name].get("task") != "shared":
                continue
            rows = {
                item["request"]: item for item in check_rows
                if item["policy"] == policy and item["run"] == name
            }
            if not {"A", "B", "C"} <= set(rows):
                continue
            a, b, c = rows["A"], rows["B"], rows["C"]
            speed_gap = None
            if a["mean_speed_mps"] is not None and b["mean_speed_mps"] is not None:
                speed_gap = b["mean_speed_mps"] - a["mean_speed_mps"]
            height_gap = c["height_gap_vs_a_m"]
            passed = (
                a["base_success_count"] >= 26
                and b["base_success_count"] >= 26
                and c["base_success_count"] >= 26
                and speed_gap is not None
                and speed_gap >= 0.5
                and height_gap is not None
                and height_gap <= -0.1
            )
            result["checks"][f"shared_{policy}"] = {
                "run": name,
                "A": a["base_success_count"],
                "B": b["base_success_count"],
                "C": c["base_success_count"],
                "speed_gap_B_minus_A_mps": speed_gap,
                "height_gap_C_minus_A_m": height_gap,
                "passed": bool(passed),
            }

    # Paired A/B discrimination counts on the same reset seeds.
    for policy in ("final", "best_dev"):
        for name in sorted(runs):
            if manifests[name].get("task") != "shared":
                continue
            a_r = rows_for(name, policy).get("A", {})
            b_r = rows_for(name, policy).get("B", {})
            c_r = rows_for(name, policy).get("C", {})
            shared_seeds = sorted(set(a_r) & set(b_r) & set(c_r))
            if not shared_seeds:
                continue
            result["checks"][f"shared_paired_{policy}_{name}"] = {
                "seeds": len(shared_seeds),
                "both_A_B_base_success": sum(
                    1 for s in shared_seeds
                    if parse_bool(a_r[s]["base_success"]) and parse_bool(b_r[s]["base_success"])
                ),
                "B_faster_than_A_by_0p5": sum(
                    1 for s in shared_seeds
                    if float_or_none(b_r[s]["mean_speed_mps"]) is not None
                    and float_or_none(a_r[s]["mean_speed_mps"]) is not None
                    and float_or_none(b_r[s]["mean_speed_mps"])
                    - float_or_none(a_r[s]["mean_speed_mps"]) >= 0.5
                ),
                "C_lower_than_A_by_0p1": sum(
                    1 for s in shared_seeds
                    if float_or_none(a_r[s]["mean_torso_height_m"]) is not None
                    and float_or_none(c_r[s]["mean_torso_height_m"]) is not None
                    and float_or_none(a_r[s]["mean_torso_height_m"])
                    - float_or_none(c_r[s]["mean_torso_height_m"]) >= 0.1
                ),
            }

    result['checks']['retention'] = retention_checks(manifests, dev_curve, result['checks'])
    args.output.mkdir(parents=True)
    fields: list[str] = []
    for row in check_rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    for filename, rows in (
        ("acceptance_checks.csv", check_rows),
        ("train_tail.csv", train_tail),
        ("dev_curve.csv", dev_curve),
    ):
        with (args.output / filename).open("w", newline="", encoding="utf-8") as handle:
            if not rows:
                continue
            columns = fields if filename == "acceptance_checks.csv" else list(rows[0].keys())
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    (args.output / "summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["checks"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
