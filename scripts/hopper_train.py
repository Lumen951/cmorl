#!/usr/bin/env python3
"""Development runner for the MO-Hopper continuous-control trainer (SPEC-025 D1).

Writes a RunTracker directory with ``tensorboard/`` scalars, ``train/`` CSV and
JSONL records, a ``live/actor.pt`` checkpoint that ``hopper_live_viewer.py``
follows, and a ``summary.json`` at the end.  The trainer is the project
candidate described in SPEC-025 section 8.1; it is not a frozen CORE3 config.

Example::

    uv run --locked python scripts/hopper_train.py \
        --config configs/hopper-d1-link.toml

    .venv/bin/mjpython scripts/hopper_live_viewer.py \
        --run-dir runs/hopper-d1-link-s101 --stage 0

    uv run --locked tensorboard --logdir runs --host 127.0.0.1 --port 6006
"""

from __future__ import annotations

import argparse
from dataclasses import fields
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cmorl.hopper_policy import save_live_actor  # noqa: E402
from cmorl.hopper_trainer import (  # noqa: E402
    HopperTrainer,
    HopperTrainerConfig,
    resolve_stage,
)
from cmorl.mo_hopper import OBJECTIVES, preference_vector  # noqa: E402
from cmorl.tracking import RunTracker  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None, help="TOML file with [run] and [trainer] tables")
    parser.add_argument("--run-dir", type=Path, default=None, help="output directory (new)")
    parser.add_argument("--steps", type=int, default=None, help="total environment steps to run")
    parser.add_argument("--stage", default=None, help="stage name (forward_energy) or two objective indices")
    parser.add_argument(
        "--stages",
        default=None,
        help="comma-separated stage names for a multi-stage history; --stage-steps sets steps per stage",
    )
    parser.add_argument("--stage-steps", type=int, default=None, help="steps per stage when --stages is used")
    parser.add_argument(
        "--restore-snapshot",
        type=Path,
        default=None,
        help="start from a snapshot saved by this script instead of fresh weights",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--replay-capacity", type=int, default=None)
    parser.add_argument("--actor-lr", type=float, default=None)
    parser.add_argument("--critic-lr", type=float, default=None)
    parser.add_argument("--reward-lr", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--exploration-noise", type=float, default=None)
    parser.add_argument("--policy-noise", type=float, default=None)
    parser.add_argument("--noise-clip", type=float, default=None)
    parser.add_argument("--actor-delay", type=int, default=None)
    parser.add_argument("--reward-batch-size", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--live-every", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--snapshot-every", type=int, default=None,
                        help="optional periodic snapshot interval in environment steps")
    parser.add_argument("--torch-threads", type=int, default=None)
    parser.add_argument("--critic-lr-factor", type=float, default=None,
                        help="explicit fork override multiplying the critic Adam learning rate")
    parser.add_argument("--reset-critic-adam", action="store_true", default=None,
                        help="explicit fork override replacing critic Adam state after restore")
    parser.add_argument("--paired-seed", type=int, default=None,
                        help="non-negative seed for paired episode/step/update RNG streams")
    parser.add_argument("--preference-sampling", default=None,
                        help="dirichlet, exact, grid, or mixture")
    parser.add_argument("--preference-exact-weight", type=float, default=None)
    parser.add_argument("--preference-grid-weight", type=float, default=None)
    parser.add_argument("--preference-dirichlet-weight", type=float, default=None)
    parser.add_argument("--no-tensorboard", action="store_true")
    return parser.parse_args()


def load_config_file(path: Path) -> tuple[dict, dict]:
    import tomllib

    document = tomllib.loads(path.read_text(encoding="utf-8"))
    return dict(document.get("run", {})), dict(document.get("trainer", {}))


TRAINER_FIELDS = {field.name for field in fields(HopperTrainerConfig)}


def main() -> None:
    args = parse_args()
    run_options: dict = {}
    trainer_options: dict = {}
    if args.config is not None:
        run_options, trainer_options = load_config_file(args.config)

    def pick(name: str, cli_value, default):
        if cli_value is not None:
            return cli_value
        return run_options.get(name, default)

    fork_fields = (
        "paired_seed",
        "preference_sampling",
        "preference_exact_weight",
        "preference_grid_weight",
        "preference_dirichlet_weight",
        "critic_lr_factor",
        "reset_critic_adam",
    )
    fork_overrides: dict = {}
    for name in fork_fields:
        cli_value = getattr(args, name, None)
        if cli_value is not None:
            fork_overrides[name] = cli_value
        elif name in run_options:
            fork_overrides[name] = run_options[name]

    # CLI overrides for trainer hyperparameters
    for name in TRAINER_FIELDS:
        value = getattr(args, name, None)
        if value is not None:
            trainer_options[name] = value

    seed = int(pick("seed", args.seed, 101))
    steps = int(pick("steps", args.steps, 10_000))
    stage_name = str(pick("stage", args.stage, "forward_energy"))
    stages_option = pick("stages", args.stages, None)
    stage_steps_option = pick("stage_steps", args.stage_steps, None)
    restore_snapshot = pick("restore_snapshot", args.restore_snapshot, None)
    snapshot_dir_name = str(pick("snapshot_dir", None, "snapshots"))
    log_every = int(pick("log_every", args.log_every, 1000))
    live_every = int(pick("live_every", args.live_every, 1000))
    eval_every = int(pick("eval_every", args.eval_every, 10_000))
    eval_episodes = int(pick("eval_episodes", args.eval_episodes, 3))
    snapshot_every = int(pick("snapshot_every", args.snapshot_every, 0))
    if snapshot_every < 0:
        raise SystemExit("snapshot_every must be non-negative")
    torch_threads = int(pick("torch_threads", args.torch_threads, 4))
    output = pick("output", args.run_dir, None)
    if output is None:
        raise SystemExit("an output directory is required (--run-dir or [run].output)")
    run_dir = Path(output)

    unknown = set(trainer_options) - TRAINER_FIELDS
    if unknown:
        raise SystemExit(f"unknown trainer options: {sorted(unknown)}")
    if restore_snapshot is not None:
        # Fork protocol fields belong in [run] or on the CLI; they are applied
        # only after validating the source snapshot config.
        for name in ("paired_seed", "preference_sampling", "preference_exact_weight",
                     "preference_grid_weight", "preference_dirichlet_weight"):
            if name in trainer_options:
                raise SystemExit(
                    f"{name} is a fork option for restored runs; put it in [run] or use the CLI"
                )
    else:
        for name in ("paired_seed", "preference_sampling", "preference_exact_weight",
                     "preference_grid_weight", "preference_dirichlet_weight"):
            if name in fork_overrides:
                trainer_options[name] = fork_overrides.pop(name)
    trainer_options.setdefault("seed", seed)
    trainer_options["seed"] = seed
    config = HopperTrainerConfig(**trainer_options)

    torch.set_num_threads(torch_threads)
    torch.set_num_interop_threads(1)

    if stages_option:
        if restore_snapshot is not None:
            raise SystemExit("--restore-snapshot cannot be combined with a multi-stage plan")
        if isinstance(stages_option, str):
            stage_names = [part.strip() for part in stages_option.split(",") if part.strip()]
        else:
            stage_names = [str(item) for item in stages_option]
        if not stage_names:
            raise SystemExit("stages list is empty")
        stage_steps = int(stage_steps_option if stage_steps_option is not None else steps)
        stage_specs = [(name, resolve_stage(name), stage_steps) for name in stage_names]
    else:
        stage_specs = [(stage_name, resolve_stage(stage_name), steps)]

    if restore_snapshot is not None:
        snapshot_path = Path(restore_snapshot)
        try:
            trainer = HopperTrainer.from_snapshot(snapshot_path, config, **fork_overrides)
        except ValueError as error:
            raise SystemExit(f"cannot restore snapshot {snapshot_path}: {error}") from error
        config = trainer.config
        base_stage_index = trainer.stage_index + 1
        start_steps = trainer.stats.env_steps
    else:
        trainer = HopperTrainer(config)
        if fork_overrides:
            trainer.apply_fork_overrides(**fork_overrides)
            config = trainer.config
        base_stage_index = 0
        start_steps = 0

    planned_steps = sum(item[2] for item in stage_specs)
    resolved = {
        "environment": "mo-hopper",
        "seed": config.seed,
        "device": config.device,
        "recycling": {"method": "none"},
        "recording": {"checkpoints": True, "detailed_evaluation": False, "weight_histograms": False},
        "diagnostics": {"enabled": False, "avalanche": False},
        "hopper": {
            "stage": list(stage_specs[0][1]),
            "stage_objectives": [OBJECTIVES[index] for index in stage_specs[0][1]],
            "steps": planned_steps,
            "start_steps": start_steps,
            "stages": [
                {
                    "stage_index": base_stage_index + offset,
                    "name": name,
                    "objectives": list(visible_stage),
                    "objective_names": [OBJECTIVES[index] for index in visible_stage],
                    "steps": stage_steps_item,
                }
                for offset, (name, visible_stage, stage_steps_item) in enumerate(stage_specs)
            ],
            "trainer": config.to_dict(),
            "fork_overrides": trainer.fork_overrides,
            "torch_threads": torch_threads,
            "snapshot_dir": snapshot_dir_name,
            "snapshot_every": snapshot_every,
            "restored_snapshot": str(restore_snapshot) if restore_snapshot is not None else "",
        },
    }

    final_name, final_visible, _ = stage_specs[-1]
    preference = preference_vector(final_visible)
    started = time.monotonic()

    with RunTracker(
        run_dir,
        resolved,
        tensorboard=not args.no_tensorboard,
        log_interval=log_every,
        command=sys.argv,
        config_source=str(args.config) if args.config is not None else None,
    ) as tracker:
        tracker.set_context(
            stage_index=base_stage_index,
            stage=stage_specs[0][0],
            stage_step=0,
            environment_step=start_steps,
            update=0,
        )

        last_evaluation: dict = {}
        periodic_paths: list[str] = []
        current = {
            "stage_index": base_stage_index,
            "stage_name": stage_specs[0][0],
            "visible": stage_specs[0][1],
            "preference": preference_vector(stage_specs[0][1]),
            "stage_start": start_steps,
            "stage_target": start_steps + stage_specs[0][2],
        }

        def on_log(trainer: HopperTrainer, values: dict) -> None:
            visible = current["visible"]
            preference = current["preference"]
            tracker.set_context(
                stage_index=current["stage_index"],
                stage=current["stage_name"],
                environment_step=values["env_steps"],
                update=values["critic_updates"],
                stage_step=values["env_steps"] - current["stage_start"],
            )
            def finite(value):
                value = float(value)
                return value if math.isfinite(value) else None

            scalars = {
                "loss/critic": finite(values["critic_loss"]),
                "loss/actor": finite(values["actor_loss"]),
                "loss/reward": finite(values["reward_loss"]),
                "q/critic_abs_mean": finite(values["critic_q_abs"]),
                "q/actor_weighted": finite(values["actor_q"]),
                "updates/critic": values["critic_updates"],
                "updates/actor": values["actor_updates"],
                "updates/reward": values["reward_updates"],
                "episodes": values["episodes"],
                "replay/size": values["replay_size"],
            }
            episode_return = values["episode_return"]
            for index in visible:
                scalars[f"return/{OBJECTIVES[index]}"] = float(episode_return[index])
            coverage = values.get("preference_coverage", {})
            fractions = coverage.get("source_fractions", {})
            for name in ("exact", "grid", "dirichlet"):
                scalars[f"preference/{name}_fraction"] = fractions.get(name)
            scalars["preference/max_weight"] = coverage.get("max_weight")
            scalars["preference/min_positive_weight"] = coverage.get("min_positive_weight")
            scalars["preference/unique"] = coverage.get("unique_preferences")
            scalars["preference/grid_coverage"] = coverage.get("grid_coverage")
            scalars["preference/exact_current_pair_fraction"] = coverage.get(
                "exact_current_pair_fraction"
            )
            tracker.scalars("train", scalars, force_tensorboard=True)
            evaluation_due = (
                values["env_steps"] % eval_every < log_every
                or values["env_steps"] >= current["stage_target"]
            )
            if evaluation_due and values["critic_updates"] > 0:
                evaluation = trainer.evaluate(preference, episodes=eval_episodes)
                evaluation_scalars = {
                    f"return/{OBJECTIVES[index]}": float(evaluation["returns"][index])
                    for index in visible
                }
                evaluation_scalars["episode_length"] = float(evaluation["episode_length"])
                tracker.scalars("evaluation", evaluation_scalars)
                last_evaluation.clear()
                last_evaluation.update(evaluation)
                evaluated = " ".join(
                    f"{OBJECTIVES[index]}={evaluation['returns'][index]:+.2f}" for index in visible
                )
                print(
                    f"[eval] stage={current['stage_name']} step={values['env_steps']} "
                    f"return {evaluated} length={evaluation['episode_length']:.1f}",
                    flush=True,
                )
            if values["critic_updates"] % live_every < log_every:
                save_live_actor(
                    run_dir / "live" / "actor.pt",
                    trainer.actor,
                    step=values["env_steps"],
                    preference=preference.tolist(),
                )
            if (
                snapshot_every > 0
                and values["env_steps"] % snapshot_every == 0
                and values["env_steps"] < current["stage_target"]
            ):
                periodic_path = trainer.save_snapshot(
                    run_dir / snapshot_dir_name / f"step_{values['env_steps']}.pt"
                )
                if str(periodic_path) not in periodic_paths:
                    periodic_paths.append(str(periodic_path))
                    print(
                        f"[checkpoint] stage={current['stage_name']} "
                        f"step={values['env_steps']} -> {periodic_path}",
                        flush=True,
                    )
            elapsed = time.monotonic() - started
            trained = values["env_steps"] - start_steps
            rate = trained / elapsed if elapsed > 0 else 0.0
            returns = " ".join(
                f"{OBJECTIVES[index]}={episode_return[index]:+.2f}" for index in visible
            )
            print(
                f"[train] stage={current['stage_name']} step={values['env_steps']} "
                f"critic={values['critic_updates']} "
                f"actor={values['actor_updates']} reward={values['reward_updates']} "
                f"closs={values['critic_loss']:.4f} aloss={values['actor_loss']:.4f} "
                f"rloss={values['reward_loss']:.4f} episodes={values['episodes']} "
                f"return {returns} rate={rate:.0f} steps/s",
                flush=True,
            )

        cumulative = start_steps
        snapshot_paths: list[str] = []
        for offset, (name, visible_stage, stage_steps_item) in enumerate(stage_specs):
            stage_index = base_stage_index + offset
            stage_start = trainer.stats.env_steps
            cumulative += stage_steps_item
            current.update(
                {
                    "stage_index": stage_index,
                    "stage_name": name,
                    "visible": visible_stage,
                    "preference": preference_vector(visible_stage),
                    "stage_start": stage_start,
                    "stage_target": cumulative,
                }
            )
            trainer.learn(
                cumulative,
                stage_index,
                visible_stage,
                log_every=log_every,
                on_log=on_log,
            )
            stage_snapshot = trainer.save_snapshot(
                run_dir / snapshot_dir_name / f"stage_{stage_index + 1}_{name}.pt"
            )
            snapshot_paths.append(str(stage_snapshot))
            print(
                f"[snapshot] stage={stage_index} name={name} "
                f"step={trainer.stats.env_steps} -> {stage_snapshot}",
                flush=True,
            )
        final_snapshot = trainer.save_snapshot(run_dir / snapshot_dir_name / "final.pt")
        snapshot_paths.append(str(final_snapshot))
        elapsed = time.monotonic() - started
        trained_steps = trainer.stats.env_steps - start_steps
        summary = {
            "purpose": "development_link_or_learnability_probe_not_a_result",
            "stage": final_name,
            "stage_objectives": [OBJECTIVES[index] for index in final_visible],
            "stages": [
                {
                    "stage_index": base_stage_index + offset,
                    "name": name,
                    "objectives": [OBJECTIVES[index] for index in visible_stage],
                    "steps": stage_steps_item,
                }
                for offset, (name, visible_stage, stage_steps_item) in enumerate(stage_specs)
            ],
            "start_steps": start_steps,
            "restored_snapshot": str(restore_snapshot) if restore_snapshot is not None else None,
            "environment_steps": trainer.stats.env_steps,
            "trained_steps": trained_steps,
            "critic_updates": trainer.stats.critic_updates,
            "actor_updates": trainer.stats.actor_updates,
            "reward_updates": trainer.stats.reward_updates,
            "episodes": trainer.stats.episodes,
            "wall_seconds": elapsed,
            "steps_per_second": trained_steps / elapsed if elapsed > 0 else None,
            "config": config.to_dict(),
            "fork_overrides": trainer.fork_overrides,
            "preference_coverage": trainer.preference_coverage(),
            "torch_threads": torch_threads,
            "snapshots": snapshot_paths,
            "periodic_snapshots": periodic_paths,
            "final_evaluation": (
                {
                    "objectives": {
                        OBJECTIVES[index]: float(last_evaluation["returns"][index])
                        for index in final_visible
                    },
                    "episode_length": float(last_evaluation["episode_length"]),
                    "episodes": eval_episodes,
                }
                if last_evaluation
                else None
            ),
        }
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        (run_dir / "preference-coverage.json").write_text(
            json.dumps(trainer.preference_coverage(), indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
