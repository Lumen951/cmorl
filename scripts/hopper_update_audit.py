#!/usr/bin/env python3
"""Run the approved 1M-step real actor-update diagnostic and fixed-panel probes.

The runner keeps the original shared Phase 2B trainer path, records real actor
updates from 900k to 1M, saves four full training-state positions, replays
their actor updates from disk, and evaluates the eight single-update
counterfactual actors on the fixed 32-seed development panel.  It never
overwrites an existing output directory and never feeds evaluation data back
into training.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, fields
from datetime import datetime, timezone
import hashlib
import json
import math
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
    summarize_episodes,
)
from cmorl.hopper_policy import PreferenceActor  # noqa: E402
from cmorl.hopper_update_audit import COUNTERFACTUALS, REQUESTS, norm  # noqa: E402
from cmorl.hopper_update_audit_trainer import (  # noqa: E402
    AuditedPhase2BTrainer,
    replay_position,
)
from cmorl.mo_hopper import DEFAULT_MODEL  # noqa: E402
from cmorl.mo_hopper_v2 import (  # noqa: E402
    REWARD_VERSION,
    RewardV2Config,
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


def next_actor_step_after(target: int, warmup: int, delay: int) -> int:
    """First critic-update count divisible by delay after ``target``."""
    step = int(target) + 1
    if step <= warmup:
        step = warmup + 1
    remainder = (step - warmup) % delay
    if remainder:
        step += delay - remainder
    return step


def mean_finite(values) -> float | None:
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(finite)) if finite else None


def fraction_true(values) -> float | None:
    kept = [bool(value) for value in values if value is not None]
    return float(np.mean(kept)) if kept else None


def audit_summary(rows: list[dict]) -> dict:
    if not rows:
        return {"updates": 0}
    summary: dict = {
        "updates": len(rows),
        "first_env_step": int(rows[0]["env_step"]),
        "last_env_step": int(rows[-1]["env_step"]),
        "preclip_grad_norm_mean": mean_finite(
            [row.get("reported_grad_norm_preclip") for row in rows]
        ),
        "preclip_exceeds_clip_count": sum(
            1 for row in rows
            if row.get("reported_grad_norm_preclip") is not None
            and float(row["reported_grad_norm_preclip"]) > 100.0
        ),
        "share_grad_norm_mean": mean_finite([row.get("share_grad_norm") for row in rows]),
        "displacement_all_mean": mean_finite([row.get("displacement_all") for row in rows]),
        "cos_AB_mean": mean_finite([row.get("cos_AB") for row in rows]),
        "cos_AC_mean": mean_finite([row.get("cos_AC") for row in rows]),
        "cos_BC_mean": mean_finite([row.get("cos_BC") for row in rows]),
        "conflict_average_count": sum(int(row["conflict_average"]) for row in rows),
        "conflict_average_fraction": fraction_true([row["conflict_average"] for row in rows]),
        "gradient_projection_ratio_average_mean": mean_finite(
            [row.get("gradient_projection_ratio_average") for row in rows]
        ),
        "rdotdelta_average_positive_count": sum(
            1 for row in rows if float(row["rdotdelta_average"]) > 0.0
        ),
    }
    for task in REQUESTS:
        summary[f"share_norm_{task}_mean"] = mean_finite(
            [row.get(f"share_norm_{task}") for row in rows]
        )
        summary[f"cos_total_share_{task}_mean"] = mean_finite(
            [row.get(f"cos_total_{task}") for row in rows]
        )
        summary[f"reference_norm_{task}_mean"] = mean_finite(
            [row.get(f"reference_norm_{task}") for row in rows]
        )
        summary[f"cos_total_reference_{task}_mean"] = mean_finite(
            [row.get(f"cos_total_reference_{task}") for row in rows]
        )
        summary[f"conflict_{task}_count"] = sum(int(row[f"conflict_{task}"]) for row in rows)
        summary[f"conflict_{task}_fraction"] = fraction_true(
            [row[f"conflict_{task}"] for row in rows]
        )
        summary[f"rdotdelta_{task}_positive_count"] = sum(
            1 for row in rows if float(row[f"rdotdelta_{task}"]) > 0.0
        )
        summary[f"verify_delta_{task}_positive_count"] = sum(
            1 for row in rows if float(row[f"verify_delta_{task}"]) > 0.0
        )
        summary[f"reference_delta_{task}_positive_count"] = sum(
            1 for row in rows if float(row[f"reference_delta_{task}"]) > 0.0
        )
        pairs = [
            (float(row[f"rdotdelta_{task}"]), float(row[f"verify_delta_{task}"]))
            for row in rows
        ]
        summary[f"predicted_verify_sign_agreement_{task}"] = fraction_true(
            [(a > 0) == (b > 0) for a, b in pairs if math.isfinite(a) and math.isfinite(b)]
        )
    return summary


def summary_row(env_step: int, request: str, summary: dict) -> dict:
    return {
        "env_step": int(env_step),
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("rb") as handle:
        document = tomllib.load(handle)
    unknown_sections = set(document) - {"run", "trainer", "reward", "audit"}
    if unknown_sections:
        raise SystemExit(f"unknown config sections: {sorted(unknown_sections)}")
    run_options = dict(document.get("run", {}))
    trainer_options = dict(document.get("trainer", {}))
    reward_options = dict(document.get("reward", {}))
    audit_options = dict(document.get("audit", {}))
    run_fields = {
        "output", "task", "seed", "steps", "log_every", "eval_every",
        "dev_start", "dev_count", "torch_threads", "purpose", "notes",
    }
    audit_fields = {
        "from_step", "target_steps", "reference_per_task", "verify_per_task",
        "memory_per_task", "reference_fraction", "memory_seed_offset", "sample_seed_offset",
    }
    if set(run_options) - run_fields:
        raise SystemExit(f"unknown [run] fields: {sorted(set(run_options) - run_fields)}")
    if set(audit_options) - audit_fields:
        raise SystemExit(f"unknown [audit] fields: {sorted(set(audit_options) - audit_fields)}")
    output = Path(str(run_options.get("output", ""))).resolve()
    if not str(run_options.get("output", "")) or output.exists():
        raise SystemExit("an output path is required and must not already exist")
    task = str(run_options.get("task", "shared"))
    if task != "shared":
        raise SystemExit("the update audit requires task=shared")
    seed = int(run_options.get("seed", 202))
    steps = int(run_options.get("steps", 1_000_000))
    log_every = int(run_options.get("log_every", 5000))
    eval_every = int(run_options.get("eval_every", 25000))
    dev_start = int(run_options.get("dev_start", 10000))
    dev_count = int(run_options.get("dev_count", 32))
    torch_threads = int(run_options.get("torch_threads", 1))
    if steps <= 0 or steps > 1_000_000:
        raise SystemExit("the approved diagnostic budget is at most 1,000,000 env steps")
    if log_every <= 0 or eval_every <= 0 or dev_count <= 0:
        raise SystemExit("log/eval intervals and panel count must be positive")
    if eval_every % log_every != 0 or steps % eval_every != 0:
        raise SystemExit("log_every must divide eval_every, and eval_every must divide steps")
    trainer_fields = {field.name for field in fields(Phase2BTrainerConfig)}
    reward_fields = {field.name for field in fields(RewardV2Config)}
    if set(trainer_options) - trainer_fields or set(reward_options) - reward_fields:
        raise SystemExit(
            f"unknown trainer/reward fields: {sorted(set(trainer_options) - trainer_fields)}"
            f" / {sorted(set(reward_options) - reward_fields)}"
        )
    trainer_options.update(task=task, seed=seed)
    trainer_config = Phase2BTrainerConfig(**trainer_options)
    reward_config = RewardV2Config(**reward_options)
    trainer_config.validate()
    reward_config.validate()
    from_step = int(audit_options.get("from_step", 900000))
    targets = [int(value) for value in audit_options.get(
        "target_steps", [900000, 925000, 950000, 975000]
    )]
    if from_step <= 0 or from_step >= steps or not targets:
        raise SystemExit("audit window must lie inside the training budget")
    position_steps = [
        next_actor_step_after(target, trainer_config.warmup_steps, trainer_config.actor_delay)
        for target in targets
    ]
    if len(set(position_steps)) != len(position_steps):
        raise SystemExit("audit position steps are not unique")
    if position_steps[0] <= from_step or position_steps[-1] > steps:
        raise SystemExit("audit positions must lie inside the dense audit window")
    reference_per_task = int(audit_options.get("reference_per_task", 64))
    verify_per_task = int(audit_options.get("verify_per_task", 64))
    memory_per_task = int(audit_options.get("memory_per_task", 1024))
    reference_fraction = float(audit_options.get("reference_fraction", 0.75))
    memory_seed_offset = int(audit_options.get("memory_seed_offset", 5000))
    sample_seed_offset = int(audit_options.get("sample_seed_offset", 6000))
    dev_seeds = tuple(range(dev_start, dev_start + dev_count))
    dev_points = steps // eval_every
    max_eval_episodes = (
        dev_points * len(REQUESTS) * dev_count
        + len(position_steps) * len(COUNTERFACTUALS) * len(REQUESTS) * dev_count
    )
    max_eval_control_steps = max_eval_episodes * 500
    if max_eval_episodes > 6912 or max_eval_control_steps > 3_456_000:
        raise SystemExit("evaluation budget exceeds the approved 6,912 episodes / 3,456,000 steps")

    torch.set_num_threads(torch_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("train", "evaluation", "positions"):
        (output / folder).mkdir()
    source_paths = [
        ROOT / "scripts" / "hopper_update_audit.py",
        ROOT / "scripts" / "hopper_phase2b.py",
        ROOT / "src" / "cmorl" / "hopper_update_audit.py",
        ROOT / "src" / "cmorl" / "hopper_update_audit_trainer.py",
        ROOT / "src" / "cmorl" / "hopper_phase2b.py",
        ROOT / "src" / "cmorl" / "mo_hopper_v2.py",
        ROOT / "src" / "cmorl" / "mo_hopper.py",
        ROOT / "src" / "cmorl" / "hopper_policy.py",
        ROOT / "src" / "cmorl" / "hopper_trainer.py",
        args.config.resolve(),
        ROOT / "pyproject.toml",
        ROOT / "uv.lock",
    ]
    code_hashes = {
        str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): digest(path)
        for path in source_paths if path.is_file()
    }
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
    resolved = {
        "environment": "mo-hopper-native",
        "task": task,
        "seed": seed,
        "steps": steps,
        "log_every": log_every,
        "eval_every": eval_every,
        "dev_seeds": list(dev_seeds),
        "request_tasks": list(REQUESTS),
        "trainer": trainer_config.to_dict(),
        "reward": asdict(reward_config),
        "reward_version": REWARD_VERSION,
        "torch_threads": torch_threads,
        "purpose": run_options.get("purpose", "hopper_update_direction_diagnostic"),
        "notes": str(run_options.get("notes", "")),
        "audit": {
            "from_step": from_step,
            "target_steps": targets,
            "position_steps": position_steps,
            "reference_per_task": reference_per_task,
            "verify_per_task": verify_per_task,
            "memory_per_task": memory_per_task,
            "reference_fraction": reference_fraction,
            "memory_seed_offset": memory_seed_offset,
            "sample_seed_offset": sample_seed_offset,
            "counterfactuals": list(COUNTERFACTUALS),
        },
        "budget": {
            "max_env_steps": steps,
            "max_eval_episodes": max_eval_episodes,
            "max_eval_control_steps": max_eval_control_steps,
        },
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
        "evaluation_budget": {"episodes": 0, "control_steps": 0},
        "artifacts": {},
    }
    write_json_atomic(output / "manifest.json", manifest)
    manifest_path = output / "manifest.json"
    started = time.monotonic()
    trainer: AuditedPhase2BTrainer | None = None
    evaluation_counts = {"dev_episodes": 0, "dev_control_steps": 0,
                         "candidate_episodes": 0, "candidate_control_steps": 0}
    dev_curve_csv = output / "evaluation" / "dev_curve.csv"
    dev_episode_csv = output / "evaluation" / "dev_episodes.csv"
    candidates_summary_csv = output / "evaluation" / "candidates_summary.csv"
    candidates_episode_csv = output / "evaluation" / "candidates_episodes.csv"
    train_csv = output / "train" / "scalars.csv"
    audit_csv = output / "train" / "audit_updates.csv"
    audit_buffer: list[dict] = []
    audit_written = 0

    def flush_audit() -> None:
        nonlocal audit_written
        if audit_buffer:
            append_csv(audit_csv, audit_buffer)
            audit_written += len(audit_buffer)
            audit_buffer.clear()

    def on_audit(row: dict) -> None:
        audit_buffer.append(row)
        if len(audit_buffer) >= 128:
            flush_audit()
        if int(row["actor_update"]) % 1000 == 0:
            print(
                f"[audit] actor_update={row['actor_update']} step={row['env_step']} "
                f"conflict_avg={row['conflict_average']} "
                f"cos_AB={row['cos_AB']:.3f} cos_AC={row['cos_AC']:.3f} "
                f"cos_BC={row['cos_BC']:.3f}",
                flush=True,
            )

    def progress_update(step: int, **extra) -> None:
        manifest["progress"] = {"step": int(step), **extra}
        manifest["elapsed_s"] = time.monotonic() - started
        manifest["evaluation_budget"] = {
            "episodes": evaluation_counts["dev_episodes"] + evaluation_counts["candidate_episodes"],
            "control_steps": evaluation_counts["dev_control_steps"]
            + evaluation_counts["candidate_control_steps"],
        }
        write_json_atomic(manifest_path, manifest)

    def evaluate_dev(step: int) -> None:
        assert trainer is not None
        summaries = []
        rows_all = []
        for request in REQUESTS:
            rows = evaluate_request(
                trainer.actor, request, dev_seeds, reward_config,
                policy_label=f"step_{step}",
            )
            evaluation_counts["dev_episodes"] += len(rows)
            evaluation_counts["dev_control_steps"] += sum(int(row["length"]) for row in rows)
            if (
                evaluation_counts["dev_episodes"] + evaluation_counts["candidate_episodes"]
                > max_eval_episodes
            ):
                raise RuntimeError("evaluation episode budget exceeded")
            summary = summarize_episodes(rows, request)
            summaries.append(summary_row(step, request, summary))
            rows_all.extend({"env_step": int(step), **row} for row in rows)
        append_csv(dev_curve_csv, summaries)
        append_csv(dev_episode_csv, rows_all)
        manifest["dev_latest"] = {
            "step": int(step),
            "requests": {item["request"]: item["success_count"] for item in summaries},
        }
        progress_update(
            step,
            critic_updates=trainer.stats.critic_updates,
            actor_updates=trainer.stats.actor_updates,
            replay_size=len(trainer.replay),
            dev_last_step=int(step),
        )
        text = " ".join(
            f"{item['request']}={item['success_count']}/{item['episodes']}"
            for item in summaries
        )
        print(f"[dev] step={step} {text}", flush=True)

    try:
        trainer = AuditedPhase2BTrainer(trainer_config, reward_config)
        trainer.configure_audit(
            audit_from=from_step,
            audit_until=steps,
            position_steps=position_steps,
            position_dir=output / "positions",
            reference_count=reference_per_task,
            verify_count=verify_per_task,
            memory_per_task=memory_per_task,
            reference_fraction=reference_fraction,
            memory_seed_offset=memory_seed_offset,
            sample_seed_offset=sample_seed_offset,
            on_update=on_audit,
        )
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

        def on_log(active: Phase2BTrainer, values: dict) -> None:
            append_csv(train_csv, [{"task": task, **values}], fieldnames=train_fields)
            step = int(values["env_steps"])
            progress_update(
                step,
                critic_updates=int(values["critic_updates"]),
                actor_updates=int(values["actor_updates"]),
                replay_size=int(values["replay_size"]),
            )
            def fmt(value):
                return "nan" if value is None else f"{float(value):.4f}"
            elapsed = time.monotonic() - started
            rate = step / elapsed if elapsed > 0 else 0.0
            print(
                f"[train] step={step} critic={values['critic_updates']} "
                f"actor={values['actor_updates']} replay={values['replay_size']} "
                f"closs={fmt(values['critic_loss'])} aloss={fmt(values['actor_loss'])} "
                f"qabs={fmt(values['critic_q_abs'])} td={fmt(values['critic_td_abs'])} "
                f"rate={rate:.1f} steps/s",
                flush=True,
            )
            if step % eval_every == 0 and step > 0:
                evaluate_dev(step)

        ended_stats = trainer.learn(steps, log_every=log_every, on_log=on_log)
        flush_audit()
        expected_critic = steps - trainer_config.warmup_steps
        expected_actor = expected_critic // trainer_config.actor_delay
        if ended_stats.env_steps != steps:
            raise RuntimeError("training did not reach the exact env-step budget")
        if ended_stats.critic_updates != expected_critic:
            raise RuntimeError("critic update count does not match the frozen schedule")
        if ended_stats.actor_updates != expected_actor:
            raise RuntimeError("actor update count does not match the frozen schedule")
        expected_audit = sum(
            1 for index in range(1, expected_actor + 1)
            if trainer_config.warmup_steps + index * trainer_config.actor_delay > from_step
        )
        if len(trainer.audit_rows) != expected_audit or audit_written != expected_audit:
            raise RuntimeError("dense audit row count does not match the expected window")
        if [int(row["env_step"]) for row in (trainer.audit_rows[0], trainer.audit_rows[-1])] != [
            position_steps[0], steps
        ]:
            raise RuntimeError("dense audit endpoints do not match the expected steps")
        if sorted(trainer.position_metadata) != sorted(position_steps):
            raise RuntimeError("not all position snapshots were saved")
        progress_update(
            ended_stats.env_steps,
            critic_updates=ended_stats.critic_updates,
            actor_updates=ended_stats.actor_updates,
            replay_size=len(trainer.replay),
        )
        print(
            f"[training-done] steps={ended_stats.env_steps} "
            f"critic={ended_stats.critic_updates} actor={ended_stats.actor_updates} "
            f"audit_rows={len(trainer.audit_rows)} elapsed={time.monotonic() - started:.1f}s",
            flush=True,
        )

        replay_checks: dict[str, dict] = {}
        with torch.random.fork_rng(devices=[]):
            twin = Phase2BTrainer(trainer_config, reward_config)
        for step in position_steps:
            folder = output / "positions" / f"step_{step:07d}"
            check = replay_position(folder, twin)
            replay_checks[str(step)] = check
            temporary = folder / ".replay.json.tmp"
            temporary.write_text((json.dumps(check, indent=2, allow_nan=False) + "\n"), encoding="utf-8")
            temporary.replace(folder / "replay.json")
            print(
                f"[replay] step={step} batch={check['batch_identical']} "
                f"param_diff={check['replayed_actor_max_abs_diff']:.3e} "
                f"opt_diff={check['replayed_optimizer_max_abs_diff']:.3e}",
                flush=True,
            )

        candidate_summaries: list[dict] = []
        unavailable: list[dict] = []
        for step in position_steps:
            folder = output / "positions" / f"step_{step:07d}"
            payload = torch.load(folder / "candidates.pt", map_location="cpu", weights_only=False)
            for candidate in COUNTERFACTUALS:
                state = payload["candidates"].get(candidate)
                if state is None:
                    unavailable.append({"position_step": step, "candidate": candidate})
                    continue
                with torch.random.fork_rng(devices=[]):
                    actor = PreferenceActor(
                        hidden_dim=trainer_config.hidden_dim, layers=trainer_config.layers
                    )
                actor.load_state_dict(state, strict=True)
                actor.eval()
                for request in REQUESTS:
                    rows = evaluate_request(
                        actor, request, dev_seeds, reward_config,
                        policy_label=f"step_{step}:{candidate}",
                    )
                    evaluation_counts["candidate_episodes"] += len(rows)
                    evaluation_counts["candidate_control_steps"] += sum(
                        int(row["length"]) for row in rows
                    )
                    if (
                        evaluation_counts["dev_episodes"] + evaluation_counts["candidate_episodes"]
                        > max_eval_episodes
                    ):
                        raise RuntimeError("evaluation episode budget exceeded")
                    if (
                        evaluation_counts["dev_control_steps"]
                        + evaluation_counts["candidate_control_steps"]
                        > max_eval_control_steps
                    ):
                        raise RuntimeError("evaluation control-step budget exceeded")
                    summary = summarize_episodes(rows, request)
                    entry = {
                        "position_step": step,
                        "candidate": candidate,
                        "available": True,
                        "request": request,
                        "policy": f"step_{step}:{candidate}",
                        **{key: value for key, value in summary.items() if key != "task"},
                        "jump_failure_totals": json.dumps(
                            summary["jump_failure_totals"], sort_keys=True
                        ),
                        "termination_causes": json.dumps(
                            summary["termination_causes"], sort_keys=True
                        ),
                    }
                    candidate_summaries.append(entry)
                    episode_rows = [
                        {
                            "position_step": step,
                            "candidate": candidate,
                            **row,
                        }
                        for row in rows
                    ]
                    append_csv(candidates_summary_csv, [entry])
                    append_csv(candidates_episode_csv, episode_rows)
            text = " ".join(
                f"{entry['candidate']}/{entry['request']}={entry['success_count']}"
                for entry in candidate_summaries if entry["position_step"] == step
            )
            print(f"[candidates] step={step} {text}", flush=True)
            progress_update(
                ended_stats.env_steps,
                critic_updates=ended_stats.critic_updates,
                actor_updates=ended_stats.actor_updates,
                replay_size=len(trainer.replay),
                dev_last_step=dev_points * eval_every,
                candidates_evaluated_steps=[int(x) for x in [s for s in position_steps if s <= step]],
            )

        total_eval_episodes = evaluation_counts["dev_episodes"] + evaluation_counts["candidate_episodes"]
        total_eval_steps = (
            evaluation_counts["dev_control_steps"] + evaluation_counts["candidate_control_steps"]
        )
        if evaluation_counts["dev_episodes"] != dev_points * len(REQUESTS) * dev_count:
            raise RuntimeError("development evaluation episode count does not match the frozen panel")
        if evaluation_counts["candidate_episodes"] > (
            len(position_steps) * len(COUNTERFACTUALS) * len(REQUESTS) * dev_count
        ):
            raise RuntimeError("candidate evaluation episode count exceeds the frozen panel")
        if total_eval_steps > max_eval_control_steps:
            raise RuntimeError("total evaluation control steps exceed the frozen cap")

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
                "dev_last_step": dev_points * eval_every,
            },
            evaluation_budget={
                "episodes": total_eval_episodes,
                "control_steps": total_eval_steps,
                "dev_episodes": evaluation_counts["dev_episodes"],
                "dev_control_steps": evaluation_counts["dev_control_steps"],
                "candidate_episodes": evaluation_counts["candidate_episodes"],
                "candidate_control_steps": evaluation_counts["candidate_control_steps"],
                "max_episodes": max_eval_episodes,
                "max_control_steps": max_eval_control_steps,
            },
            results={
                "audit_summary": audit_summary(trainer.audit_rows),
                "positions": {
                    str(step): {
                        **trainer.position_metadata[step],
                        "replay": replay_checks[str(step)],
                    }
                    for step in position_steps
                },
                "unavailable_candidates": unavailable,
                "dev_latest": manifest.get("dev_latest"),
            },
            limitations={
                "development_diagnostic": True,
                "dirty_at_start": bool(manifest["git"].get("dirty")),
                "single_development_seed": True,
                "prefix_not_acceptance": True,
                "component_shares_are_gradient_decomposition": True,
                "reference_memory_uses_training_states_only": True,
                "evaluation_isolated_from_training": True,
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
        print(
            f"[done] elapsed={elapsed:.1f}s eval_episodes={total_eval_episodes} "
            f"eval_control_steps={total_eval_steps} audit={audit_summary(trainer.audit_rows)}",
            flush=True,
        )
    except BaseException as error:
        try:
            flush_audit()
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
