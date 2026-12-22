"""Preference-conditioned actor shared by Hopper live previews and trainers.

The 2x256 MLP with an explicit five-slot preference vector is the SPEC-025
interface candidate, not a frozen CORE3 architecture.  Checkpoints carry the
architecture config so the live viewer can rebuild the module without the
trainer, and are written atomically so the viewer can poll the file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch import nn

OBS_DIM = 11
PREFERENCE_DIM = 5
ACTION_DIM = 3
HIDDEN_DIM = 256
LAYERS = 2
ACTION_LOW = (-2.0, -2.0, -4.0)
ACTION_HIGH = (2.0, 2.0, 4.0)


class PreferenceActor(nn.Module):
    """MLP that maps ``(obs, preference)`` to a bounded continuous action."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        preference_dim: int = PREFERENCE_DIM,
        action_dim: int = ACTION_DIM,
        hidden_dim: int = HIDDEN_DIM,
        layers: int = LAYERS,
        action_low: Sequence[float] = ACTION_LOW,
        action_high: Sequence[float] = ACTION_HIGH,
    ) -> None:
        super().__init__()
        self.meta = {
            "obs_dim": int(obs_dim),
            "preference_dim": int(preference_dim),
            "action_dim": int(action_dim),
            "hidden_dim": int(hidden_dim),
            "layers": int(layers),
            "action_low": [float(v) for v in action_low],
            "action_high": [float(v) for v in action_high],
        }
        input_dim = obs_dim + preference_dim
        modules: list[nn.Module] = []
        for _ in range(layers):
            modules.append(nn.Linear(input_dim, hidden_dim))
            modules.append(nn.ReLU())
            input_dim = hidden_dim
        modules.append(nn.Linear(input_dim, action_dim))
        self.net = nn.Sequential(*modules)
        self.register_buffer("action_low", torch.tensor(action_low, dtype=torch.float32))
        self.register_buffer("action_high", torch.tensor(action_high, dtype=torch.float32))

    def forward(self, obs: torch.Tensor, preference: torch.Tensor) -> torch.Tensor:
        raw = self.net(torch.cat([obs, preference], dim=-1))
        return self.action_low + (torch.tanh(raw) + 1.0) * 0.5 * (self.action_high - self.action_low)


def save_live_actor(
    path: str | Path,
    actor: PreferenceActor,
    *,
    step: int | None = None,
    preference: Sequence[float] | None = None,
) -> Path:
    """Atomically write a live-preview checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": dict(actor.meta),
        "state_dict": actor.state_dict(),
        "step": None if step is None else int(step),
        "preference": None if preference is None else [float(v) for v in preference],
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def load_live_actor(path: str | Path) -> tuple[PreferenceActor, dict]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    actor = PreferenceActor(**payload["config"])
    actor.load_state_dict(payload["state_dict"])
    actor.eval()
    return actor, payload
