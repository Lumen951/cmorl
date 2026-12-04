"""Strict TOML input; the complete resolved configuration is saved per run."""

from dataclasses import dataclass, fields
from pathlib import Path
import tomllib

from .plasticity import RecyclingConfig
from .diagnostics import DiagnosticsConfig


@dataclass(frozen=True)
class RecordingConfig:
    tensorboard: bool = True
    log_interval: int = 10
    checkpoints: bool = False
    weight_histograms: bool = False
    detailed_evaluation: bool = False

    def __post_init__(self):
        for name in ("tensorboard", "checkpoints", "weight_histograms", "detailed_evaluation"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"Recording flag {name} must be boolean")
        if type(self.log_interval) is not int or self.log_interval < 1:
            raise ValueError("Log interval must be a positive integer")


def read_config(path):
    from .core3_probe import ProbeConfig
    with Path(path).open("rb") as handle:
        document = tomllib.load(handle)
    unknown = set(document) - {"training", "recycling", "recording", "diagnostics"}
    if unknown:
        raise ValueError(f"Unknown configuration sections: {sorted(unknown)}")
    sections = {}
    for name, schema in (("training", ProbeConfig), ("recycling", RecyclingConfig),
                         ("recording", RecordingConfig), ("diagnostics", DiagnosticsConfig)):
        values = document.get(name, {})
        if not isinstance(values, dict):
            raise ValueError(f"{name} must be a TOML table")
        allowed = {item.name for item in fields(schema)} - ({"recycling", "diagnostics"} if name == "training" else set())
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown {name} fields: {sorted(unknown)}")
        sections[name] = values
    try:
        config = ProbeConfig(**sections["training"], recycling=RecyclingConfig(**sections["recycling"]),
                             diagnostics=DiagnosticsConfig(**sections["diagnostics"]))
        recording = RecordingConfig(**sections["recording"])
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid configuration: {error}") from error
    return config, recording
