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
    parser.add_argument("--torch-threads", type=int, default=None)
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

    # CLI overrides for trainer hyperparameters
    for name in TRAINER_FIELDS:
        value = getattr(args, name, None)
        if value is not None:
            trainer_options[name] = value

    seed = int(pick("seed", args.seed, 101))
    steps = int(pick("steps", args.steps, 10_000))
    stage_name = str(pick("stage", args.stage, "forward_energy"))
    visible = resolve_stage(stage_name)
    log_every = int(pick("log_every", args.log_every, 1000))
    live_every = int(pick("live_every", args.live_every, 1000))
    torch_threads = int(pick("torch_threads", args.torch_threads, 4))
    output = pick("output", args.run_dir, None)
    if output is None:
        raise SystemExit("an output directory is required (--run-dir or [run].output)")
    run_dir = Path(output)

    unknown = set(trainer_options) - TRAINER_FIELDS
    if unknown:
        raise SystemExit(f"unknown trainer options: {sorted(unknown)}")
    trainer_options.setdefault("seed", seed)
    trainer_options["seed"] = seed
    config = HopperTrainerConfig(**trainer_options)

    torch.set_num_threads(torch_threads)
    torch.set_num_interop_threads(1)

    resolved = {
        "environment": "mo-hopper",
        "seed": config.seed,
        "device": config.device,
        "recycling": {"method": "none"},
        "recording": {"checkpoints": False, "detailed_evaluation": False, "weight_histograms": False},
        "diagnostics": {"enabled": False, "avalanche": False},
        "hopper": {
            "stage": list(visible),
            "stage_objectives": [OBJECTIVES[index] for index in visible],
            "steps": steps,
            "trainer": config.to_dict(),
            "torch_threads": torch_threads,
        },
    }

    preference = preference_vector(visible)
    trainer = HopperTrainer(config)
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
            stage_index=0,
            stage=stage_name,
            stage_step=0,
            environment_step=0,
            update=0,
        )

        def on_log(trainer: HopperTrainer, values: dict) -> None:
            tracker.set_context(
                environment_step=values["env_steps"],
                update=values["critic_updates"],
                stage_step=values["env_steps"],
            )
            def finite(value):
                value = float(value)
                return value if math.isfinite(value) else None

            scalars = {
                "loss/critic": finite(values["critic_loss"]),
                "loss/actor": finite(values["actor_loss"]),
                "loss/reward": finite(values["reward_loss"]),
                "updates/critic": values["critic_updates"],
                "updates/actor": values["actor_updates"],
                "updates/reward": values["reward_updates"],
                "episodes": values["episodes"],
                "replay/size": values["replay_size"],
            }
            episode_return = values["episode_return"]
            for index in visible:
                scalars[f"return/{OBJECTIVES[index]}"] = float(episode_return[index])
            tracker.scalars("train", scalars, force_tensorboard=True)
            if values["critic_updates"] % live_every < log_every:
                save_live_actor(
                    run_dir / "live" / "actor.pt",
                    trainer.actor,
                    step=values["env_steps"],
                    preference=preference.tolist(),
                )
            elapsed = time.monotonic() - started
            rate = values["env_steps"] / elapsed if elapsed > 0 else 0.0
            returns = " ".join(
                f"{OBJECTIVES[index]}={episode_return[index]:+.2f}" for index in visible
            )
            print(
                f"[train] step={values['env_steps']} critic={values['critic_updates']} "
                f"actor={values['actor_updates']} reward={values['reward_updates']} "
                f"closs={values['critic_loss']:.4f} aloss={values['actor_loss']:.4f} "
                f"rloss={values['reward_loss']:.4f} episodes={values['episodes']} "
                f"return {returns} rate={rate:.0f} steps/s",
                flush=True,
            )

        trainer.learn(
            steps,
            0,
            visible,
            log_every=log_every,
            on_log=on_log,
        )
        elapsed = time.monotonic() - started
        summary = {
            "purpose": "development_link_or_learnability_probe_not_a_result",
            "stage": stage_name,
            "stage_objectives": [OBJECTIVES[index] for index in visible],
            "environment_steps": trainer.stats.env_steps,
            "critic_updates": trainer.stats.critic_updates,
            "actor_updates": trainer.stats.actor_updates,
            "reward_updates": trainer.stats.reward_updates,
            "episodes": trainer.stats.episodes,
            "wall_seconds": elapsed,
            "steps_per_second": trainer.stats.env_steps / elapsed if elapsed > 0 else None,
            "config": config.to_dict(),
            "torch_threads": torch_threads,
        }
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
