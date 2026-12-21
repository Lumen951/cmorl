"""TOML configuration and local run directory for online CORE3-style pilots."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

from .core3_probe import ProbeConfig, prepare_environment, resolved_configuration, run
from .experiment_config import RecordingConfig, read_config
from .tracking import RunTracker, automatic_run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--ftn-data", type=Path)
    parser.add_argument("--output", type=Path, help="Optional legacy summary copy; full logs still use a run directory")
    for flag in ("seed", "steps-per-stage", "width", "redo-period", "cbp-maturity",
                 "cbp-selection-seed", "log-interval", "eval-interval"):
        parser.add_argument(f"--{flag}", type=int)
    for flag in ("redo-threshold", "cbp-rate", "cbp-decay", "cbp-outgoing-fraction",
                 "cbp-adam-fraction", "weight-decay"):
        parser.add_argument(f"--{flag}", type=float)
    parser.add_argument("--environment", choices=("diagnostic_tree", "ftn7"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda", "auto"))
    parser.add_argument("--method", choices=("none", "redo", "cbp"))
    parser.add_argument("--cbp-selection-policy", choices=("utility", "random"))
    parser.add_argument("--cbp-refresh-operation", choices=("both", "parameters_only", "state_only"))
    parser.add_argument("--cbp-decoupled", action="store_true", default=None)
    parser.add_argument("--cbp-age-correction", action="store_true", default=None)
    parser.add_argument("--cbp-outgoing-maturity", action="store_true", default=None)
    parser.add_argument("--cbp-adam-maturity", action="store_true", default=None)
    parser.add_argument("--cbp-retain-moments", action="store_true", default=None)
    parser.add_argument("--retain-events", action="store_true", default=None)
    parser.add_argument("--train-reward-encoder", action="store_true", default=None)
    parser.add_argument("--no-tensorboard", action="store_true")
    checkpoints = parser.add_mutually_exclusive_group()
    checkpoints.add_argument("--save-checkpoints", action="store_true")
    checkpoints.add_argument("--no-checkpoints", action="store_true")
    parser.add_argument("--weight-histograms", action="store_true")
    parser.add_argument("--detailed-evaluation", action="store_true")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("Output exists; choose a new path")
    if args.run_dir is not None and args.run_dir.exists():
        parser.error("Run directory exists; choose a new path")
    try:
        config, recording = read_config(args.config) if args.config else (ProbeConfig(), RecordingConfig())
        overrides = {name: getattr(args, name) for name in ("seed", "steps_per_stage", "eval_interval", "width", "weight_decay", "environment", "device")
                     if getattr(args, name) is not None}
        if args.train_reward_encoder is not None:
            overrides["train_reward_encoder_after_first"] = args.train_reward_encoder
        mapping = {"method": "method", "redo_period": "period", "redo_threshold": "threshold",
                   "cbp_rate": "replacement_rate", "cbp_maturity": "maturity", "cbp_decay": "decay",
                   "cbp_outgoing_fraction": "outgoing_fraction",
                   "cbp_adam_fraction": "adam_fraction",
                   "cbp_selection_policy": "selection_policy",
                   "cbp_refresh_operation": "refresh_operation",
                   "cbp_selection_seed": "selection_seed"}
        recycle = {target: getattr(args, source) for source, target in mapping.items()
                   if getattr(args, source) is not None}
        for source, target in (("cbp_decoupled", "decoupled"),
                               ("cbp_age_correction", "age_correction"),
                               ("cbp_outgoing_maturity", "outgoing_maturity"),
                               ("cbp_adam_maturity", "adam_maturity"),
                               ("cbp_retain_moments", "retain_moments")):
            if getattr(args, source) is not None:
                recycle[target] = True
        config = replace(config, **overrides, recycling=replace(config.recycling, **recycle))
        recording = replace(recording,
                            tensorboard=recording.tensorboard and not args.no_tensorboard,
                            checkpoints=(recording.checkpoints or args.save_checkpoints) and not args.no_checkpoints,
                            weight_histograms=recording.weight_histograms or args.weight_histograms,
                            detailed_evaluation=recording.detailed_evaluation or args.detailed_evaluation,
                            log_interval=args.log_interval if args.log_interval is not None else recording.log_interval)
        definition, schedule, source = prepare_environment(config, args.ftn_data)
        if config.steps_per_stage % definition.depth:
            raise ValueError("Stage steps must be multiples of episode depth")
        resolved = {**resolved_configuration(config, definition, schedule, source), "recording": asdict(recording)}
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))
    directory = args.run_dir if args.run_dir is not None else automatic_run_dir(config)
    with RunTracker(directory, resolved, tensorboard=recording.tensorboard,
                    log_interval=recording.log_interval, config_source=args.config) as tracker:
        result = run(config, ftn_data=args.ftn_data, tracker=tracker,
                     retain_events=bool(args.retain_events))
        tracker.summary(result)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Saved {result['purpose']} to {directory}")
    print("View locally: uv run --locked tensorboard --logdir runs --host 127.0.0.1 --port 6006")
