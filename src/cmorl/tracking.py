"""Local, append-only experiment records independent of the training algorithm."""

import csv
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
import platform
import subprocess
import sys
import time
from uuid import uuid4

import tomli_w

from .devices import device_metadata


SCALAR_FIELDS = ("run_id", "environment", "method", "seed", "stage_index", "stage",
                 "stage_step", "environment_step", "update", "metric", "value", "wall_seconds")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def config_digest(config):
    return sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()


def automatic_run_dir(config):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return Path("runs") / f"{stamp}-{config.environment}-{config.recycling.method}-s{config.seed}-{uuid4().hex[:6]}"


class RunTracker:
    def __init__(self, directory, resolved_config, *, tensorboard=True, log_interval=10,
                 command=None, config_source=None):
        if type(log_interval) is not int or log_interval < 1:
            raise ValueError("Log interval must be a positive integer")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.run_id = self.directory.name
        self.config = resolved_config
        self.options = resolved_config.get("recording", {})
        self.log_interval = log_interval
        self.started = time.monotonic()
        self.writer = None
        self.handles = {}
        self.csv_writers = {}
        self.context = {name: 0 for name in ("stage_index", "stage_step", "environment_step", "update")}
        self.context["stage"] = "not_started"
        self.manifest = {
            "schema_version": 1, "run_id": self.run_id, "status": "initializing",
            "started_at": utc_now(), "config_sha256": config_digest(resolved_config),
            "command": list(command if command is not None else sys.argv),
            "config_source": str(config_source) if config_source else None,
            "python": platform.python_version(), "platform": platform.platform(),
            **device_metadata(resolved_config.get("device", "cpu")),
            "versions": {name: version(name) for name in ("torch", "numpy", "tensorboard", "avalanche-lib")},
            "seed_roles": {"initialization": resolved_config["seed"],
                           "recycling": resolved_config["seed"] + 1000,
                           "exploration": resolved_config["seed"] + 2000,
                           "preferences": resolved_config["seed"] + 3000,
                           "replay_sampling": resolved_config["seed"] + 4000},
            "tensorboard": tensorboard, "tensorboard_log_interval": log_interval,
            "checkpoint_scope": ("stage_boundary_training_state_no_resume_cli"
                                 if self.options.get("checkpoints", False) else "disabled"),
        }
        try:
            folders = ["train", "evaluation"]
            if self.options.get("checkpoints", False):
                folders.append("checkpoints")
            for name in folders:
                (self.directory / name).mkdir()
            (self.directory / "config.resolved.toml").write_text(
                tomli_w.dumps(resolved_config), encoding="utf-8")
            self._record_code()
            for split in ("train", "evaluation"):
                handle = (self.directory / split / "scalars.csv").open("x", newline="", encoding="utf-8")
                self.handles[f"{split}_csv"] = handle
                writer = csv.DictWriter(handle, fieldnames=SCALAR_FIELDS)
                writer.writeheader()
                self.csv_writers[split] = writer
                if split == "train" or self.options.get("detailed_evaluation", False):
                    records = "events.jsonl" if split == "train" else "records.jsonl"
                    self.handles[split] = (self.directory / split / records).open("x", encoding="utf-8")
            if resolved_config.get("diagnostics", {}).get("enabled", False):
                self.handles["diagnostics"] = (self.directory / "evaluation" / "diagnostics.jsonl").open("x", encoding="utf-8")
                self.manifest["diagnostics"] = {"evaluation_engine": "avalanche" if resolved_config["diagnostics"]["avalanche"] else "project",
                                                "privileged_data_scope": "evaluation_only",
                                                "fitting_branch_writeback": False}
            if tensorboard:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(log_dir=str(self.directory / "tensorboard"), flush_secs=10)
                self.writer.add_text("configuration/resolved", "```toml\n" + tomli_w.dumps(resolved_config) + "\n```", 0)
            self.manifest["status"] = "running"
            self._write_manifest()
        except BaseException as error:
            self.finish("interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error)
            raise

    def _record_code(self):
        root = Path(__file__).resolve().parents[2]
        files = [path for folder in ("src", "configs", "scripts", "tests")
                 for path in (root / folder).rglob("*")
                 if path.is_file() and "__pycache__" not in path.parts and path.suffix in (".py", ".toml")]
        files += [root / name for name in ("pyproject.toml", "uv.lock", ".python-version") if (root / name).is_file()]
        if not (root / "src" / "cmorl").is_dir():
            raise RuntimeError("Code provenance requires a source checkout; run from the uv project")
        self.manifest["source_files"] = [
            {"path": str(source.relative_to(root)), "sha256": sha256(source.read_bytes()).hexdigest()}
            for source in sorted(files)
        ]
        git = {"commit": None, "dirty": None, "source": "file_hashes_no_git"}
        if (root / ".git").exists():
            revision = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
                text=True, capture_output=True, check=False)
            git["commit"] = revision.stdout.strip() if revision.returncode == 0 else None
            git["dirty"] = bool(subprocess.check_output(
                ["git", "-C", str(root), "status", "--porcelain"], text=True))
            git["source"] = "git_plus_file_hashes" if git["commit"] else "git_without_commit_plus_file_hashes"
        self.manifest["code"] = git

    def _write_manifest(self):
        self.manifest["progress"] = dict(self.context)
        temporary = self.directory / ".manifest.tmp"
        temporary.write_text(json.dumps(self.manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(self.directory / "manifest.json")

    def set_context(self, **values):
        self.context.update(values)

    def scalars(self, split, values, *, force_tensorboard=False):
        for metric, value in values.items():
            if value is None:
                continue
            value = float(value)
            if not isfinite(value):
                raise ValueError(f"Nonfinite metric: {metric}")
            self.csv_writers[split].writerow({
                "run_id": self.run_id, "environment": self.config["environment"],
                "method": self.config["recycling"]["method"], "seed": self.config["seed"],
                **self.context, "metric": metric, "value": value,
                "wall_seconds": time.monotonic() - self.started,
            })
            if self.writer is not None and (force_tensorboard or split == "evaluation" or
                                            self.context["update"] % self.log_interval == 0):
                self.writer.add_scalar(f"{split}/{metric}", value, self.context["environment_step"])
        self.handles[f"{split}_csv"].flush()

    def event(self, event):
        self.handles["train"].write(json.dumps({**self.context, **event}, allow_nan=False) + "\n")
        self.handles["train"].flush()

    def evaluation(self, record):
        if "evaluation" in self.handles:
            self.handles["evaluation"].write(json.dumps(
                {"purpose": "privileged_evaluation_not_training_data", **self.context, **record}, allow_nan=False) + "\n")
            self.handles["evaluation"].flush()
        for group, values in record["evaluation"].items():
            self.scalars("evaluation", {f"{group}/mean_utility": values["mean_utility"],
                                        f"{group}/mean_regret": values["mean_regret"]})
        if self.writer is not None:
            self.writer.flush()
        self._write_manifest()

    def diagnostic(self, record):
        self.handles["diagnostics"].write(json.dumps({**self.context, **record}, allow_nan=False) + "\n")
        self.handles["diagnostics"].flush()
        self.scalars("evaluation", record.get("scalars", {}), force_tensorboard=True)
        self._write_manifest()

    def network_diagnostics(self, agent):
        scalars = {}
        for index, activation in enumerate(agent.q.shared.activations):
            activity = activation.abs().mean(0)
            normalized = activity / activity.mean().clamp_min(1e-12)
            scalars[f"layer_{index}/dormant_fraction"] = float((normalized <= 0.025).float().mean())
            scalars[f"layer_{index}/replaced_total"] = agent.recycler.replaced[index]
        self.scalars("train", scalars, force_tensorboard=True)
        if self.writer is not None and self.options.get("weight_histograms", False):
            for index, layer in enumerate(agent.q.shared.layers):
                self.writer.add_histogram(f"weights/shared_{index}", layer.weight.detach(), self.context["environment_step"])

    def checkpoint(self, state, stage_index):
        import torch
        path = self.directory / "checkpoints" / f"stage-{stage_index:02d}.pt"
        if path.exists():
            raise FileExistsError(path)
        temporary = path.with_suffix(".tmp")
        with temporary.open("xb") as handle:
            torch.save(state, handle)
        temporary.replace(path)

    def summary(self, result):
        compact = {key: result[key] for key in ("purpose", "environment_steps", "gradient_updates",
                                                "wall_seconds", "limitations", "device", "model_parameter_devices")}
        compact.update(schema_version=3, run_id=self.run_id, config_file="config.resolved.toml",
                       config_sha256=self.manifest["config_sha256"],
                       recycling={key: value for key, value in result["recycling"].items()
                                  if key != "last_normalized_activity"},
                       results=[{"stage": stage["stage"], "known_ids": stage["known_ids"],
                                 "active_ids": stage["active_ids"], "updates": stage["updates"],
                                 "final_evaluation": {name: {key: value for key, value in group.items()
                                                              if key != "preferences"}
                                                      for name, group in stage["curve"][-1]["evaluation"].items()}}
                                for stage in result["results"]])
        if "diagnostics" in result:
            compact["diagnostics"] = result["diagnostics"]
        with (self.directory / "summary.json").open("x", encoding="utf-8") as handle:
            json.dump(compact, handle, indent=2, allow_nan=False)
            handle.write("\n")

    def finish(self, status, error=None):
        if self.writer is not None:
            self.writer.close()
        for handle in self.handles.values():
            handle.close()
        self.manifest.update(status=status, ended_at=utc_now(), wall_seconds=time.monotonic() - self.started)
        if error is not None:
            self.manifest["error"] = {"type": type(error).__name__, "message": str(error)}
        artifacts = []
        for path in sorted(self.directory.rglob("*")):
            if path.is_file() and path.name not in ("manifest.json", ".manifest.tmp"):
                digest = sha256()
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                artifacts.append({"path": str(path.relative_to(self.directory)), "bytes": path.stat().st_size,
                                  "sha256": digest.hexdigest()})
        self.manifest["artifacts"] = artifacts
        self._write_manifest()

    def __enter__(self):
        return self

    def __exit__(self, error_type, error, traceback):
        status = "completed" if error is None else "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        self.finish(status, error)
        return False
