#!/usr/bin/env python3
"""Run one SPEC-027 Phase 2B development training and fixed-panel evaluation.

Example::

    uv run --locked python scripts/hopper_phase2b.py \
        --config configs/hopper-phase2b-expert-a.toml

The output directory must not exist.  The runner writes resolved config,
manifest, training diagnostics, dev curve, periodic/final snapshots, and
isolated acceptance evaluations on seeds 10100--10131.  It never overwrites an
existing run and never feeds evaluation data back to training.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, fields
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import tomllib

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cmorl.hopper_phase2b import (  # noqa: E402
    Phase2BTrainer,
    Phase2BTrainerConfig,
    evaluate_request,
    load_actor_from_snapshot,
    summarize_episodes,
)
from cmorl.mo_hopper import DEFAULT_MODEL  # noqa: E402
from cmorl.mo_hopper_v2 import (  # noqa: E402
    MOHopperV2Env,
    REWARD_VERSION,
    RewardV2Config,
    SHARED_TASKS,
    TASK_OBJECTIVES,
)


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        fieldnames = list(rows[0].keys())
    else:
        with path.open(newline="", encoding="utf-8") as handle:
            fieldnames = next(csv.reader(handle))
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="", extrasaction="ignore")
        if path.stat().st_size == 0:
            writer.writeheader()
        writer.writerows(rows)


def git_info() -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
        )
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def save_snapshot_atomic(trainer: Phase2BTrainer, path: Path) -> None:
    temporary = path.with_name("." + path.name + ".tmp")
    trainer.save_snapshot(temporary)
    temporary.replace(path)


def load_sections(path: Path) -> dict:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="override [run].output; must be new")
    parser.add_argument("--steps", type=int, default=None, help="override budget; for pilots only")
    parser.add_argument("--task", default=None, help="override task (A/B/C/J/shared)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    document = load_sections(args.config)
    unknown_sections = set(document) - {"run", "trainer", "reward"}
    if unknown_sections:
        raise SystemExit(f"unknown config sections: {sorted(unknown_sections)}")
    run_options = dict(document.get("run", {}))
    trainer_options = dict(document.get("trainer", {}))
    reward_options = dict(document.get("reward", {}))
    if args.out is not None:
        run_options["output"] = str(args.out)
    if args.steps is not None:
        run_options["steps"] = args.steps
    if args.task is not None:
        run_options["task"] = args.task
    run_fields = {
        "output", "task", "seed", "steps", "log_every", "eval_every", "snapshot_every",
        "dev_start", "dev_count", "accept_start", "accept_count", "torch_threads",
        "purpose", "notes",
    }
    if set(run_options) - run_fields:
        raise SystemExit(f"unknown [run] fields: {sorted(set(run_options) - run_fields)}")
    output = Path(str(run_options.get("output", ""))).resolve()
    if not str(run_options.get("output", "")) or output.exists():
        raise SystemExit("an output path is required and must not already exist")
    task = str(run_options.get("task", "A"))
    if task not in (*TASK_OBJECTIVES, "shared"):
        raise SystemExit(f"unknown task: {task}")
    seed = int(run_options.get("seed", 202))
    steps = int(run_options.get("steps", 500000))
    log_every = int(run_options.get("log_every", 5000))
    eval_every = int(run_options.get("eval_every", 25000))
    snapshot_every = int(run_options.get("snapshot_every", 250000))
    dev_start = int(run_options.get("dev_start", 10000))
    dev_count = int(run_options.get("dev_count", 32))
    accept_start = int(run_options.get("accept_start", 10100))
    accept_count = int(run_options.get("accept_count", 32))
    torch_threads = int(run_options.get("torch_threads", 1))
    if steps <= 0 or log_every <= 0 or eval_every <= 0 or snapshot_every < 0:
        raise SystemExit("steps, log/eval intervals must be positive")
    if dev_count <= 0 or accept_count <= 0:
        raise SystemExit("panel counts must be positive")
    trainer_fields = {field.name for field in fields(Phase2BTrainerConfig)}
    reward_fields = {field.name for field in fields(RewardV2Config)}
    unknown_trainer = set(trainer_options) - trainer_fields
    unknown_reward = set(reward_options) - reward_fields
    if unknown_trainer or unknown_reward:
        raise SystemExit(
            f"unknown trainer/reward fields: {sorted(unknown_trainer)} / {sorted(unknown_reward)}"
        )
    trainer_options.update(task=task, seed=seed)
    trainer_config = Phase2BTrainerConfig(**trainer_options)
    reward_config = RewardV2Config(**reward_options)
    trainer_config.validate()
    reward_config.validate()
    request_tasks = list(SHARED_TASKS) if task == "shared" else [task]
    dev_seeds = tuple(range(dev_start, dev_start + dev_count))
    accept_seeds = tuple(range(accept_start, accept_start + accept_count))
    if set(dev_seeds) & set(accept_seeds):
        raise SystemExit("dev and acceptance panels overlap")

    torch.set_num_threads(torch_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    output.mkdir(parents=True, exist_ok=False)
    for folder in ("train", "evaluation", "snapshots"):
        (output / folder).mkdir()
    source_paths = [
        ROOT / "scripts" / "hopper_phase2b.py",
        ROOT / "src" / "cmorl" / "hopper_phase2b.py",
        ROOT / "src" / "cmorl" / "mo_hopper_v2.py",
        ROOT / "src" / "cmorl" / "mo_hopper.py",
        ROOT / "src" / "cmorl" / "hopper_policy.py",
        args.config.resolve(),
        ROOT / "pyproject.toml",
        ROOT / "uv.lock",
    ]
    code_hashes = {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): digest(path)
                   for path in source_paths if path.is_file()}
    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    try:
        import mujoco
        versions["mujoco"] = mujoco.__version__
    except ImportError:
        pass
    try:
        import gymnasium
        versions["gymnasium"] = gymnasium.__version__
    except ImportError:
        pass
    resolved = {
        "environment": "mo-hopper-native",
        "task": task,
        "seed": seed,
        "steps": steps,
        "log_every": log_every,
        "eval_every": eval_every,
        "snapshot_every": snapshot_every,
        "dev_seeds": list(dev_seeds),
        "accept_seeds": list(accept_seeds),
        "request_tasks": request_tasks,
        "trainer": trainer_config.to_dict(),
        "reward": asdict(reward_config),
        "reward_version": REWARD_VERSION,
        "torch_threads": torch_threads,
        "purpose": run_options.get("purpose", "spec027_phase2b_development"),
        "notes": str(run_options.get("notes", "")),
        "model_xml": str(DEFAULT_MODEL),
    }
    write_json_atomic(output / "config.resolved.json", resolved)
    manifest = {
        "status": "running",
        "task": task,
        "seed": seed,
        "started_at": utc_now(),
        "git": git_info(),
        "code_sha256": code_hashes,
        "config_sha256": digest(output / "config.resolved.json"),
        "model_xml_sha256": digest(DEFAULT_MODEL),
        "versions": versions,
        "config": resolved,
        "progress": {"step": 0},
        "dev_best": {"step": None, "metric": None},
        "artifacts": {},
    }
    write_json_atomic(output / "manifest.json", manifest)
    manifest_path = output / "manifest.json"
    started = time.monotonic()
    trainer: Phase2BTrainer | None = None
    best_step: int | None = None
    best_metric: tuple | None = None
    last_dev_step: int | None = None
    dev_summary_latest: list[dict] = []

    def progress_update(step: int, **extra) -> None:
        manifest["progress"] = {"step": int(step), **extra}
        manifest["elapsed_s"] = time.monotonic() - started
        write_json_atomic(manifest_path, manifest)

    try:
        trainer = Phase2BTrainer(trainer_config, reward_config)
        manifest["progress"] = {
            "step": 0,
            "critic_updates": 0,
            "actor_updates": 0,
            "replay_size": 0,
        }
        write_json_atomic(manifest_path, manifest)
        train_csv = output / "train" / "scalars.csv"
        dev_curve_csv = output / "evaluation" / "dev_curve.csv"
        dev_episode_csv = output / "evaluation" / "dev_episodes.csv"
        train_fields = [
            "task", "env_steps", "critic_updates", "actor_updates", "episodes",
            "replay_size", "replay_added", "replay_capacity",
            "critic_loss", "actor_loss", "critic_grad_norm", "actor_grad_norm",
            "critic_q_abs", "critic_target_abs", "critic_td_abs", "actor_weighted_q",
            "critic_loss_last", "actor_loss_last", "q_abs_last",
            "actor_param_delta_l2", "critic_param_delta_l2", "replay_age_mean",
            "episode_return", "episode_length", "jump_events_seen", "jump_landings_seen",
            *[f"behavior_fraction_{name}" for name in trainer.tasks],
        ]

        def evaluate_dev(step: int) -> None:
            nonlocal best_step, best_metric, last_dev_step, dev_summary_latest
            assert trainer is not None
            summaries = []
            rows_all = []
            for request in request_tasks:
                rows = evaluate_request(
                    trainer.actor, request, dev_seeds, reward_config,
                    policy_label=f"step_{step}",
                )
                summary = summarize_episodes(rows, request)
                summaries.append(
                    {
                        "env_step": int(step),
                        "request": request,
                        "success_count": summary["success_count"],
                        "episodes": summary["episodes"],
                        "healthy_full_count": summary["healthy_full_count"],
                        "mean_length": summary["mean_length"],
                        "mean_weighted_return": summary["mean_weighted_return"],
                        "mean_abs_speed_error_mps": summary["mean_abs_speed_error_mps"],
                        "mean_speed_mps": summary["mean_speed_mps"],
                        "mean_distance_m": summary["mean_distance_m"],
                        "mean_torso_height_m": summary["mean_torso_height_m"],
                        "min_torso_height_m": summary["min_torso_height_m"],
                        "max_abs_joint_angle_rad": summary["max_abs_joint_angle_rad"],
                        "mean_effort_per_step": summary["mean_effort_per_step"],
                        "mean_cost_per_forward_metre": summary["mean_cost_per_forward_metre"],
                        "jump_event_count_total": summary["jump_event_count_total"],
                        "jump_failure_totals": json.dumps(summary["jump_failure_totals"], sort_keys=True),
                        "termination_causes": json.dumps(summary["termination_causes"], sort_keys=True),
                    }
                )
                for row in rows:
                    rows_all.append({"env_step": int(step), **row})
            append_csv(dev_curve_csv, summaries)
            append_csv(dev_episode_csv, rows_all)
            total_success = sum(int(item["success_count"]) for item in summaries)
            metric = (total_success, float(np.mean([float(item["mean_weighted_return"]) for item in summaries])))
            if best_metric is None or metric > best_metric:
                best_metric = metric
                best_step = int(step)
                save_snapshot_atomic(trainer, output / "snapshots" / "best_dev.pt")
                manifest["dev_best"] = {
                    "step": best_step,
                    "total_success": total_success,
                    "mean_weighted_return": metric[1],
                    "requests": {item["request"]: item["success_count"] for item in summaries},
                }
            last_dev_step = int(step)
            dev_summary_latest = summaries
            manifest["dev_latest"] = {
                "step": int(step),
                "requests": {item["request"]: item["success_count"] for item in summaries},
            }
            progress_update(
                step,
                critic_updates=trainer.stats.critic_updates,
                actor_updates=trainer.stats.actor_updates,
                replay_size=len(trainer.replay),
            )
            text = " ".join(
                f"{item['request']}={item['success_count']}/{item['episodes']}"
                for item in summaries
            )
            print(f"[dev] step={step} {text}", flush=True)

        def on_log(active: Phase2BTrainer, values: dict) -> None:
            row = {"task": task, **values}
            append_csv(train_csv, [row], fieldnames=train_fields)
            step = int(values["env_steps"])
            progress_update(
                step,
                critic_updates=int(values["critic_updates"]),
                actor_updates=int(values["actor_updates"]),
                replay_size=int(values["replay_size"]),
                dev_last_step=last_dev_step,
            )
            def fmt(value):
                return "nan" if value is None else f"{float(value):.4f}"
            elapsed = time.monotonic() - started
            rate = step / elapsed if elapsed > 0 else 0.0
            print(
                f"[train] task={task} step={step} critic={values['critic_updates']} "
                f"actor={values['actor_updates']} replay={values['replay_size']} "
                f"closs={fmt(values['critic_loss'])} aloss={fmt(values['actor_loss'])} "
                f"qabs={fmt(values['critic_q_abs'])} td={fmt(values['critic_td_abs'])} "
                f"rate={rate:.1f} steps/s",
                flush=True,
            )
            if step % eval_every == 0 and step > 0:
                evaluate_dev(step)
            if (
                snapshot_every > 0
                and step % snapshot_every == 0
                and step < steps
            ):
                save_snapshot_atomic(
                    active, output / "snapshots" / f"step_{step:07d}.pt"
                )
                print(f"[snapshot] step={step}", flush=True)

        ended_stats = trainer.learn(steps, log_every=log_every, on_log=on_log)
        if last_dev_step != ended_stats.env_steps:
            evaluate_dev(ended_stats.env_steps)
        save_snapshot_atomic(trainer, output / "snapshots" / "final.pt")
        progress_update(
            ended_stats.env_steps,
            critic_updates=ended_stats.critic_updates,
            actor_updates=ended_stats.actor_updates,
            replay_size=len(trainer.replay),
            dev_last_step=last_dev_step,
        )

        # Isolated acceptance panel: zero action, saved best_dev and saved final.
        acceptance_episodes: list[dict] = []
        acceptance_summary: list[dict] = []
        policies: list[tuple[str, int, object]] = [("zero", 0, None)]
        if best_step is not None and (output / "snapshots" / "best_dev.pt").is_file():
            best_actor, _ = load_actor_from_snapshot(output / "snapshots" / "best_dev.pt")
            policies.append(("best_dev", best_step, best_actor))
        final_actor, final_payload = load_actor_from_snapshot(output / "snapshots" / "final.pt")
        if final_payload["stats"]["env_steps"] != ended_stats.env_steps:
            raise ValueError("final snapshot step does not match trainer stats")
        policies.append(("final", ended_stats.env_steps, final_actor))
        for policy_label, policy_step, actor in policies:
            for request in request_tasks:
                rows = evaluate_request(
                    actor, request, accept_seeds, reward_config, policy_label=policy_label
                )
                summary = summarize_episodes(rows, request)
                acceptance_episodes.extend(rows)
                acceptance_summary.append(
                    {
                        "policy": policy_label,
                        "policy_step": int(policy_step),
                        "request": request,
                        **{key: value for key, value in summary.items() if key != "task"},
                        "jump_failure_totals": json.dumps(summary["jump_failure_totals"], sort_keys=True),
                        "termination_causes": json.dumps(summary["termination_causes"], sort_keys=True),
                    }
                )
        append_csv(output / "evaluation" / "acceptance_episodes.csv", acceptance_episodes)
        append_csv(output / "evaluation" / "acceptance_summary.csv", acceptance_summary)
        accept_text = " ".join(
            f"{item['policy']}/{item['request']}={item['success_count']}/{item['episodes']}"
            for item in acceptance_summary if item["policy"] != "zero"
        )
        print(f"[acceptance] {accept_text}", flush=True)

        elapsed = time.monotonic() - started
        manifest.update(
            status="completed",
            ended_at=utc_now(),
            elapsed_s=elapsed,
            steps_per_second=steps / elapsed if elapsed > 0 else None,
            progress={
                "step": ended_stats.env_steps,
                "critic_updates": ended_stats.critic_updates,
                "actor_updates": ended_stats.actor_updates,
                "reward_updates": 0,
                "episodes": ended_stats.episodes,
                "replay_size": len(trainer.replay),
                "replay_added": trainer.replay.added,
                "dev_last_step": last_dev_step,
            },
            results={
                "dev_latest": dev_summary_latest,
                "dev_best": manifest["dev_best"],
                "acceptance": acceptance_summary,
                "check": {
                    "zero_action_evaluated": True,
                    "final_loaded_from_disk": True,
                    "best_dev_saved": (output / "snapshots" / "best_dev.pt").is_file(),
                    "eval_panel_isolated": True,
                },
            },
            limitations={
                "development_run": True,
                "dirty_at_start": bool(manifest["git"].get("dirty")),
                "single_development_seed": True,
                "reward_completion": "not_used_single_stage_all_active_rewards_visible",
                "low_posture_success": "C low-posture gap checked separately against A expert height",
            },
        )
        artifact_paths = sorted(
            path for path in output.rglob("*")
            if path.is_file() and path.name not in {"manifest.json", "summary.json"}
            and not path.name.endswith(".tmp")
        )
        manifest["artifacts"] = {
            str(path.relative_to(output)): {"sha256": digest(path), "bytes": path.stat().st_size}
            for path in artifact_paths
        }
        write_json_atomic(manifest_path, manifest)
        write_json_atomic(output / "summary.json", manifest)
    except BaseException as error:
        try:
            manifest.update(
                status="failed",
                ended_at=utc_now(),
                elapsed_s=time.monotonic() - started,
                error={"type": type(error).__name__, "message": str(error)},
            )
            if trainer is not None:
                manifest["progress"] = {
                    "step": trainer.stats.env_steps,
                    "critic_updates": trainer.stats.critic_updates,
                    "actor_updates": trainer.stats.actor_updates,
                    "replay_size": len(trainer.replay),
                }
            write_json_atomic(manifest_path, manifest)
        except Exception:
            pass
        raise


if __name__ == "__main__":
    main()
