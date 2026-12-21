"""Launch the SPEC-019 FTN-7 CBP maturity-gate arms with low-memory recording.

Online interaction and vector Bellman updates use the project loop, while
Avalanche remains the fixed-preference evaluation and isolated fitting engine
documented in SPEC-003/008. Every arm/seed gets a new run directory: per-update
CSV scalars and JSONL events are streamed to disk, stage checkpoints are
written one stage at a time, and the in-memory event list is disabled by the
CLI unless --retain-events is passed. Arm switches are explicit CLI flags and
are recorded in each resolved configuration and manifest.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import tomllib

CONFIG = Path("configs/ftn7-cbp-maturity-gate.toml")
FTN_DATA = Path("runs/assets/core3-ftn-17473bc2-20261203/fruit_data.py")
ARMS = {
    "cbp20": [],
    "cbp20_retain": ["--cbp-retain-moments"],
    "outgoing_gate": ["--cbp-outgoing-maturity", "--cbp-outgoing-fraction", "0.25"],
    "adam_gate": ["--cbp-adam-maturity", "--cbp-adam-fraction", "0.1"],
    "both_gate": [
        "--cbp-outgoing-maturity", "--cbp-outgoing-fraction", "0.25",
        "--cbp-adam-maturity", "--cbp-adam-fraction", "0.1",
    ],
    "both_gate_retain": [
        "--cbp-outgoing-maturity", "--cbp-outgoing-fraction", "0.25",
        "--cbp-adam-maturity", "--cbp-adam-fraction", "0.1",
        "--cbp-retain-moments",
    ],
}


def run_name(batch, arm, seed):
    return f"{batch}-{arm}-s{seed}"


def executable():
    candidate = Path(sys.executable).parent / "cmorl-core3-probe"
    return str(candidate) if candidate.is_file() else None


def build_command(args, arm, seed, run_dir, config):
    base = [executable()] if executable() else [sys.executable, "-m", "cmorl.core3_probe"]
    command = base + [
        "--config", str(config),
        "--ftn-data", str(args.ftn_data),
        "--seed", str(seed),
        "--run-dir", str(run_dir),
        "--no-tensorboard",
        "--save-checkpoints",
    ]
    if args.steps_per_stage is not None:
        command += ["--steps-per-stage", str(args.steps_per_stage)]
    if args.eval_interval is not None:
        command += ["--eval-interval", str(args.eval_interval)]
    if args.width is not None:
        command += ["--width", str(args.width)]
    return command + ARMS[arm]


def verify(path, expected_steps, expected_updates, arm, seed, batch):
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("status") != "completed":
        raise RuntimeError(f"{path.name}: manifest status is {manifest.get('status')}")
    progress = manifest.get("progress", {})
    if progress.get("environment_step") != expected_steps or progress.get("update") != expected_updates:
        raise RuntimeError(f"{path.name}: unexpected progress {progress}")
    config = tomllib.loads((path / "config.resolved.toml").read_text())
    if config.get("seed") != seed or config.get("steps_per_stage") != expected_steps // 5:
        raise RuntimeError(f"{path.name}: resolved seed/stage budget mismatch")
    recycling = config["recycling"]
    expected = {
        "cbp20": (False, False, False),
        "cbp20_retain": (False, False, True),
        "outgoing_gate": (True, False, False),
        "adam_gate": (False, True, False),
        "both_gate": (True, True, False),
        "both_gate_retain": (True, True, True),
    }[arm]
    actual = (recycling.get("outgoing_maturity"), recycling.get("adam_maturity"),
              recycling.get("retain_moments"))
    if actual != expected:
        raise RuntimeError(f"{path.name}: arm switches mismatch {actual} != {expected}")
    if manifest.get("code", {}).get("dirty") is not False:
        raise RuntimeError(f"{path.name}: manifest is not from a clean checkout")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-name", required=True,
                        help="Unique prefix for run directories and the batch record")
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--ftn-data", type=Path, default=FTN_DATA)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--steps-per-stage", type=int)
    parser.add_argument("--eval-interval", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    if len(set(args.arms)) != len(args.arms) or len(set(args.seeds)) != len(args.seeds):
        parser.error("duplicate arms or seeds")
    if not args.config.is_file() or not args.ftn_data.is_file():
        parser.error("config and FTN data must exist locally")
    if not args.allow_dirty and not args.dry_run:
        status = subprocess.check_output(["git", "status", "--porcelain"], text=True)
        if status.strip():
            parser.error("commit or ignore changes before starting a clean batch")
    base_config = tomllib.loads(args.config.read_text())["training"]
    steps = args.steps_per_stage if args.steps_per_stage is not None else base_config["steps_per_stage"]
    updates = 5 * (steps - max(base_config["warmup"], base_config["batch_size"]) + 1)
    jobs = []
    for arm in args.arms:
        for seed in args.seeds:
            run_dir = args.runs_root / run_name(args.batch_name, arm, seed)
            if run_dir.exists():
                parser.error(f"run directory exists: {run_dir}")
            jobs.append((arm, seed, run_dir))
    batch_record = args.runs_root / f"{args.batch_name}-batch.json"
    log_root = args.runs_root / f"{args.batch_name}-logs"
    if not args.dry_run and (batch_record.exists() or log_root.exists()):
        parser.error("batch record or log directory already exists")
    if args.dry_run:
        for arm, seed, run_dir in jobs:
            print(" ".join(build_command(args, arm, seed, run_dir, args.config)))
        return
    log_root.mkdir(parents=True, exist_ok=False)
    record = {
        "purpose": "SPEC-019_FTN7_CBP_MATURITY_GATE_BATCH", "batch": args.batch_name,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": str(args.config), "ftn_data": str(args.ftn_data),
        "steps_per_stage": steps, "expected_updates": updates, "workers": args.workers,
        "runs": {run_dir.name: {"arm": arm, "seed": seed, "status": "pending"}
                 for arm, seed, run_dir in jobs},
    }
    batch_record.write_text(json.dumps(record, indent=2) + "\n")

    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")

    def execute(job):
        arm, seed, run_dir = job
        log = log_root / f"{run_dir.name}.log"
        command = build_command(args, arm, seed, run_dir, args.config)
        started = time.monotonic()
        with log.open("x", encoding="utf-8") as handle:
            process = subprocess.run(command, env=env, stdout=handle,
                                     stderr=subprocess.STDOUT, check=False)
        elapsed = time.monotonic() - started
        try:
            if process.returncode != 0:
                raise RuntimeError(f"exit code {process.returncode}; see {log}")
            verify(run_dir, steps * 5, updates, arm, seed, args.batch_name)
            return {"status": "completed", "seconds": elapsed}
        except Exception as error:
            return {"status": "failed", "seconds": elapsed, "error": str(error)}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {run_dir.name: pool.submit(execute, (arm, seed, run_dir))
                   for arm, seed, run_dir in jobs}
        for name, future in futures.items():
            result = future.result()
            record["runs"][name].update(result)
            print(f"{name}: {result['status']} ({result['seconds']:.1f}s)", flush=True)
            batch_record.write_text(json.dumps(record, indent=2) + "\n")
    record["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    record["status"] = ("completed" if all(item["status"] == "completed"
                                           for item in record["runs"].values()) else "failed")
    batch_record.write_text(json.dumps(record, indent=2) + "\n")
    if record["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
