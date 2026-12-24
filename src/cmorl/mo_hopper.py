"""MO-Hopper environment wrapper matching the CORE3 HopperEnv rewards.

The wrapper runs the frozen CORE3 ``hopper.xml`` model (re-saved as
``hopper_converted.xml`` with MuJoCo 2.3.3, because modern MuJoCo no longer
accepts ``coordinate="global"``) under the modern ``mujoco`` Python bindings.
It reproduces the CORE3 ``HopperEnv.step`` quantities: five rewards in the
order ``forward, jump, backward, energy, low``, the health termination and a
separate 500-step truncation.

The asset lives under the ignored ``runs/assets`` directory and is not part
of the repository source.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "runs" / "assets" / "core3-mujoco-17473bc2-20261221" / "hopper_converted.xml"

OBJECTIVES = ("forward", "jump", "backward", "energy", "low")

# CORE3 mojoco.yaml learning_obj_lst: [[0,3],[3,1],[1,2],[2,4],[4,0]]
CORE3_STAGES = ((0, 3), (3, 1), (1, 2), (2, 4), (4, 0))
# SPEC-025 pilot history: H1 forward/energy, H2 energy/low, H3 low/forward.
PILOT_HISTORY_STAGES = ((0, 3), (3, 4), (4, 0))

_HEALTHY_MIN_HEIGHT = 0.4
_HEALTHY_MAX_ANGLE = np.pi / 2.0


def preference_vector(
    active: Sequence[int], weight: float = 0.5, dim: int = len(OBJECTIVES)
) -> np.ndarray:
    """Return a preference vector that splits weight over ``active`` slots.

    With two active objectives and ``weight=0.5`` this gives a 0.5/0.5 split;
    only the listed slots are non-zero.
    """
    if len(active) != 2:
        raise ValueError("active must hold exactly two objective indices")
    vector = np.zeros(dim, dtype=np.float32)
    vector[active[0]] = weight
    vector[active[1]] = 1.0 - weight
    return vector


def mask_rewards(rewards: np.ndarray, visible: Sequence[int], dim: int = len(OBJECTIVES)) -> np.ndarray:
    """Zero the reward slots that are not visible at the current stage."""
    masked = np.zeros(dim, dtype=np.float32)
    for index in visible:
        masked[index] = rewards[index]
    return masked


class MOHopperEnv:
    """CORE3 MO-Hopper-v2 in modern MuJoCo, with explicit truncation."""

    obs_dim = 11
    action_dim = 3
    num_objectives = len(OBJECTIVES)
    action_low = np.array([-2.0, -2.0, -4.0], dtype=np.float32)
    action_high = np.array([2.0, 2.0, 4.0], dtype=np.float32)

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        frame_skip: int = 5,
        max_episode_steps: int = 500,
        reset_perturbation: float = 0.005,
        seed: int | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Hopper asset not found: {self.model_path}; see "
                "runs/assets/core3-mujoco-17473bc2-20261221"
            )
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self.frame_skip = int(frame_skip)
        self.max_episode_steps = int(max_episode_steps)
        self.reset_perturbation = float(reset_perturbation)
        self.dt = self.model.opt.timestep * self.frame_skip
        self._torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        if self._torso_id < 0:
            raise ValueError("Hopper model has no torso body")
        self._qpos0 = self.model.qpos0.copy()
        self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._init_pos: np.ndarray | None = None
        self._done = True

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        qpos = self._qpos0 + self._rng.uniform(
            -self.reset_perturbation, self.reset_perturbation, size=self.model.nq
        )
        qvel = self._rng.uniform(
            -self.reset_perturbation, self.reset_perturbation, size=self.model.nv
        )
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        self.data.ctrl[:] = 0.0
        self.data.time = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._init_pos = self.data.xpos[self._torso_id].copy()
        self._step_count = 0
        self._done = False
        return self._observation()

    # ------------------------------------------------------------------- step
    def step(self, action: np.ndarray):
        if self._done:
            raise RuntimeError("call reset() before step()")
        clipped = np.clip(
            np.asarray(action, dtype=np.float64), self.action_low, self.action_high
        ).astype(np.float32)

        pos_before = float(self.data.qpos[0])
        old_pos = self.data.xpos[self._torso_id].copy()

        self.data.ctrl[:] = clipped
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        pos_after = float(self.data.qpos[0])
        height = float(self.data.qpos[1])
        new_pos = self.data.xpos[self._torso_id].copy()

        action_sq = float(np.square(clipped).sum())
        bonus = 1.0 - 2e-4 * action_sq

        forward = 1.5 * (pos_after - pos_before) / self.dt + bonus
        jump = 12.0 * (height - self._qpos0[1]) + bonus
        backward = -(new_pos[0] - old_pos[0]) * 40.0
        energy = 5.0 - action_sq
        low = -(new_pos[2] - self._init_pos[2]) * 12.0

        rewards = np.array([forward, jump, backward, energy, low], dtype=np.float32)

        state = np.concatenate([self.data.qpos, self.data.qvel])
        terminated = not self._healthy(state)
        self._step_count += 1
        truncated = self._step_count >= self.max_episode_steps
        self._done = bool(terminated or truncated)

        info = {
            "height": height,
            "torso_x": float(new_pos[0]),
            "torso_z": float(new_pos[2]),
            "step": self._step_count,
        }
        return self._observation(), rewards, bool(terminated), bool(truncated), info

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _healthy(state: np.ndarray) -> bool:
        # CORE3 HopperEnv: done = not((s[1] > 0.4) and |s[2]|, ..., |s[5]| < 90 deg)
        if not (state[1] > _HEALTHY_MIN_HEIGHT):
            return False
        for index in range(2, 6):
            if abs(state[index]) >= _HEALTHY_MAX_ANGLE:
                return False
        return True

    def _observation(self) -> np.ndarray:
        obs = np.concatenate(
            [self.data.qpos[1:], np.clip(self.data.qvel, -10.0, 10.0)]
        )
        return obs.astype(np.float32)

    def get_rng_state(self) -> dict:
        """Return a copy of the reset RNG state for snapshot save/restore."""
        return copy.deepcopy(self._rng.bit_generator.state)

    def set_rng_state(self, state: dict) -> None:
        """Restore a reset RNG state previously returned by ``get_rng_state``."""
        self._rng.bit_generator.state = copy.deepcopy(state)

    def close(self) -> None:
        return None
