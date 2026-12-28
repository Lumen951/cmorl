"""Versioned MO-Hopper rewards and contact events for SPEC-027 Phase 2B.

The dynamics, action bounds, observation, health termination and 500-step
truncation match :class:`cmorl.mo_hopper.MOHopperEnv`.  This module only adds a
new five-slot reward vector and sub-step ground-contact bookkeeping; the legacy
CORE3 rewards and completed history runs remain unchanged.

Reward version ``cmorl-mo-hopper-phase2b-v6`` has five slots::

    (track_slow, track_fast, energy, low, jump)

Tasks are two-objective requests with equal preference weights:
A=(track_slow, energy), B=(track_fast, energy), C=(track_slow, low) and
J=(jump, energy).  A jump counts only after a stable initial contact, at least
50 ms of continuous air time, torso rise of at least 0.05 m above the takeoff
height, landing contact, and another 0.2 s of continuous health on the ground.
The jump slot awards one-time takeoff and rise bonuses, a qualified-landing
bonus, a small per-substep bonus while holding a healthy landing, and a large
completed-event bonus.  Air time itself is not rewarded, so hovering or short
bounces cannot earn a reward.  Version v2 replaced v1's per-substep airborne
reward after the v1 pilot learned to hover instead of landing stably.  Version
v3 raises the completed-event reward from 100 to 300 after the v2 J pilot
reached healthy full episodes but often completed fewer than two jumps.  Version
v4 lowers the low-posture target height from 1.0 to 0.9 m after the lower-lr A
pilot naturally walked near 1.05 m, leaving too little room for C to be 0.1 m
lower.  Version v5 raises low_gain from 2 to 4 so the C expert is pushed closer
to the 0.9 m posture target. Version v6 resets the peak at every new flight,
including a rebound directly after a landing.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

from .mo_hopper import DEFAULT_MODEL

REWARD_VERSION = "cmorl-mo-hopper-phase2b-v6"
V2_OBJECTIVES = ("track_slow", "track_fast", "energy", "low", "jump")
V2_OBJECTIVE_INDEX = {name: index for index, name in enumerate(V2_OBJECTIVES)}
TASK_OBJECTIVES = {
    "A": ("track_slow", "energy"),
    "B": ("track_fast", "energy"),
    "C": ("track_slow", "low"),
    "J": ("jump", "energy"),
}
SHARED_TASKS = ("A", "B", "C")
TARGET_SPEED = {"A": 1.0, "B": 2.0, "C": 1.0}

_HEALTHY_MIN_HEIGHT = 0.4
_HEALTHY_MAX_ANGLE = np.pi / 2.0


@dataclass(frozen=True)
class RewardV2Config:
    """Frozen component scales; jump bonuses are sparse and larger than step rewards."""

    version: str = REWARD_VERSION
    tracking_baseline: float = 1.0
    tracking_scale: float = 1.0
    energy_baseline: float = 1.0
    energy_cost_scale: float = 0.05
    low_target_height: float = 0.9
    low_gain: float = 4.0
    jump_event_reward: float = 300.0
    jump_takeoff_reward: float = 5.0
    jump_rise_reward: float = 10.0
    jump_landing_reward: float = 10.0
    jump_landing_hold_substep_reward: float = 0.5
    jump_stable_contact_substeps: int = 3
    jump_airborne_substeps: int = 25
    jump_rise_m: float = 0.05
    jump_landing_health_substeps: int = 100

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> None:
        if self.version != REWARD_VERSION:
            raise ValueError(f"unknown reward version: {self.version}")
        numeric = (
            self.tracking_baseline,
            self.tracking_scale,
            self.energy_baseline,
            self.energy_cost_scale,
            self.low_target_height,
            self.low_gain,
            self.jump_event_reward,
            self.jump_takeoff_reward,
            self.jump_rise_reward,
            self.jump_landing_reward,
            self.jump_landing_hold_substep_reward,
            self.jump_rise_m,
        )
        if not all(np.isfinite(value) for value in numeric):
            raise ValueError("reward scales must be finite")
        if self.tracking_scale <= 0 or self.energy_cost_scale < 0 or self.low_gain < 0:
            raise ValueError("reward scales must be non-negative")
        if min(
            self.jump_event_reward,
            self.jump_takeoff_reward,
            self.jump_rise_reward,
            self.jump_landing_reward,
            self.jump_landing_hold_substep_reward,
        ) < 0:
            raise ValueError("jump reward scales must be non-negative")
        if not np.isfinite(self.jump_rise_m) or self.jump_rise_m <= 0:
            raise ValueError("jump_rise_m must be positive")
        if min(
            self.jump_stable_contact_substeps,
            self.jump_airborne_substeps,
            self.jump_landing_health_substeps,
        ) < 1:
            raise ValueError("jump timing thresholds must be positive substep counts")


def task_preference(task: str) -> np.ndarray:
    """Return the fixed five-slot preference vector for a Phase 2B task."""
    if task not in TASK_OBJECTIVES:
        raise ValueError(f"unknown task: {task}")
    first, second = TASK_OBJECTIVES[task]
    preference = np.zeros(len(V2_OBJECTIVES), dtype=np.float32)
    preference[V2_OBJECTIVE_INDEX[first]] = 0.5
    preference[V2_OBJECTIVE_INDEX[second]] = 0.5
    return preference


def task_visible_mask(tasks: Sequence[str]) -> np.ndarray:
    """Return the slots visible while training exactly these tasks."""
    if not tasks or any(task not in TASK_OBJECTIVES for task in tasks):
        raise ValueError(f"invalid task list: {tasks!r}")
    mask = np.zeros(len(V2_OBJECTIVES), dtype=bool)
    for task in tasks:
        for name in TASK_OBJECTIVES[task]:
            mask[V2_OBJECTIVE_INDEX[name]] = True
    return mask


class MOHopperV2Env:
    """Native MO-Hopper with Phase 2B rewards and sub-step contact checks."""

    obs_dim = 11
    action_dim = 3
    num_objectives = len(V2_OBJECTIVES)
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
        reward: RewardV2Config | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Hopper asset not found: {self.model_path}; see "
                "runs/assets/core3-mujoco-17473bc2-20261221"
            )
        self.reward_config = reward if reward is not None else RewardV2Config()
        self.reward_config.validate()
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self.frame_skip = int(frame_skip)
        self.max_episode_steps = int(max_episode_steps)
        self.reset_perturbation = float(reset_perturbation)
        self.dt = self.model.opt.timestep * self.frame_skip
        self.substep_dt = float(self.model.opt.timestep)
        self._torso_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "torso"
        )
        if self._torso_id < 0:
            raise ValueError("Hopper model has no torso body")
        self._floor_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
        )
        if self._floor_id < 0:
            raise ValueError("Hopper model has no floor geom")
        self._qpos0 = self.model.qpos0.copy()
        self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._init_pos: np.ndarray | None = None
        self._done = True
        self._substep_count = 0
        self._reset_jump_state()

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
        self._substep_count = 0
        self._done = False
        self._reset_jump_state()
        return self._observation()

    def _reset_jump_state(self) -> None:
        self._contact_streak = 0
        self._grounded_ready = False
        self._last_contact_height: float | None = None
        self._airborne_streak = 0
        self._takeoff_active = False
        self._takeoff_height: float | None = None
        self._takeoff_substep: int | None = None
        self._landed_substep: int | None = None
        self._airborne_peak_height: float | None = None
        self._landing_pending = False
        self._landing_healthy_streak = 0
        self._rise_awarded = False
        self._new_jump_events = 0
        self._new_jump_landings = 0
        self._new_jump_dense = 0.0
        self.jump_events: list[dict] = []
        self.jump_failures = {
            "insufficient_rise": 0,
            "unstable_landing": 0,
            "unhealthy": 0,
        }

    # --------------------------------------------------------------- contacts
    def _has_ground_contact(self) -> bool:
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            if float(contact.dist) > 1e-6:
                continue
            if geom1 == self._floor_id and geom2 != self._floor_id:
                return True
            if geom2 == self._floor_id and geom1 != self._floor_id:
                return True
        return False

    def _update_jump_state(
        self, *, torso_height: float, healthy: bool, contact: bool, substep: int
    ) -> None:
        """Advance the jump state machine using one physical sub-step."""
        cfg = self.reward_config
        if not healthy:
            if self._landing_pending:
                self.jump_failures["unhealthy"] += 1
            self._landing_pending = False
            self._takeoff_active = False
            self._airborne_streak = 0
            self._contact_streak = 0
            self._landing_healthy_streak = 0
            self._rise_awarded = False
            return

        if self._landing_pending:
            if contact:
                self._landing_healthy_streak += 1
                self._new_jump_dense += cfg.jump_landing_hold_substep_reward
                self._last_contact_height = torso_height
                if self._landing_healthy_streak >= cfg.jump_landing_health_substeps:
                    self.jump_events.append(
                        {
                            "takeoff_substep": int(self._takeoff_substep),
                            "landed_substep": int(self._landed_substep),
                            "completed_substep": int(substep),
                            "takeoff_height": float(self._takeoff_height),
                            "peak_height": float(self._airborne_peak_height),
                            "rise": float(self._airborne_peak_height - self._takeoff_height),
                            "takeoff_time": float(self._takeoff_substep * self.substep_dt),
                            "landed_time": float(self._landed_substep * self.substep_dt),
                            "completed_time": float(substep * self.substep_dt),
                            "landing_hold_substeps": int(cfg.jump_landing_health_substeps),
                            "landing_hold_time": float(
                                cfg.jump_landing_health_substeps * self.substep_dt
                            ),
                        }
                    )
                    self._new_jump_events += 1
                    self._landing_pending = False
                    self._takeoff_active = False
                    self._airborne_streak = 0
                    self._contact_streak = cfg.jump_stable_contact_substeps
                    self._grounded_ready = True
                    self._landing_healthy_streak = 0
                    self._takeoff_height = None
                    self._rise_awarded = False
                return
            self.jump_failures["unstable_landing"] += 1
            self._landing_pending = False
            self._takeoff_active = False
            self._airborne_streak = 0
            self._contact_streak = 0
            self._landing_healthy_streak = 0
            self._rise_awarded = False

        if contact:
            if not self._takeoff_active and not self._landing_pending:
                self._airborne_peak_height = None
                self._rise_awarded = False
            self._contact_streak += 1
            self._last_contact_height = torso_height
            if self._contact_streak >= cfg.jump_stable_contact_substeps:
                self._grounded_ready = True
            if self._takeoff_active:
                rise = float(self._airborne_peak_height - self._takeoff_height)
                if rise + 1e-12 >= cfg.jump_rise_m:
                    # The landing contact substep already counts as one healthy
                    # grounded substep toward the 0.2 s hold.
                    self._landed_substep = int(substep)
                    self._landing_pending = True
                    self._landing_healthy_streak = 1
                    self._new_jump_landings += 1
                    self._new_jump_dense += cfg.jump_landing_reward
                    self._new_jump_dense += cfg.jump_landing_hold_substep_reward
                    self._takeoff_active = False
                    self._airborne_streak = 0
                    if self._landing_healthy_streak >= cfg.jump_landing_health_substeps:
                        self._landing_pending = False
                        self.jump_events.append(
                            {
                                "takeoff_substep": int(self._takeoff_substep),
                                "landed_substep": int(self._landed_substep),
                                "completed_substep": int(substep),
                                "takeoff_height": float(self._takeoff_height),
                                "peak_height": float(self._airborne_peak_height),
                                "rise": rise,
                                "takeoff_time": float(self._takeoff_substep * self.substep_dt),
                                "landed_time": float(self._landed_substep * self.substep_dt),
                                "completed_time": float(substep * self.substep_dt),
                                "landing_hold_substeps": int(cfg.jump_landing_health_substeps),
                                "landing_hold_time": float(
                                    cfg.jump_landing_health_substeps * self.substep_dt
                                ),
                            }
                        )
                        self._new_jump_events += 1
                        self._takeoff_height = None
                        self._rise_awarded = False
                else:
                    self.jump_failures["insufficient_rise"] += 1
                    self._takeoff_active = False
                    self._airborne_streak = 0
                    self._takeoff_height = None
                    self._rise_awarded = False
            self._airborne_streak = 0
            return

        self._contact_streak = 0
        if not self._grounded_ready:
            return
        self._airborne_streak += 1
        # A rebound can start immediately after a failed or completed landing.
        # Each airborne streak must establish its own peak, even in that case.
        if self._airborne_streak == 1 or torso_height > self._airborne_peak_height:
            self._airborne_peak_height = float(torso_height)
        if not self._takeoff_active:
            if self._airborne_streak >= cfg.jump_airborne_substeps:
                self._takeoff_active = True
                self._takeoff_substep = int(
                    substep - cfg.jump_airborne_substeps + 1
                )
                self._takeoff_height = float(self._last_contact_height)
                self._landed_substep = None
                self._new_jump_dense += cfg.jump_takeoff_reward
        if (
            self._takeoff_active
            and not self._rise_awarded
            and self._takeoff_height is not None
            and self._airborne_peak_height is not None
            and self._airborne_peak_height - self._takeoff_height + 1e-12 >= cfg.jump_rise_m
        ):
            self._new_jump_dense += cfg.jump_rise_reward
            self._rise_awarded = True

    # ------------------------------------------------------------------- step
    def step(self, action: np.ndarray):
        if self._done:
            raise RuntimeError("call reset() before step()")
        clipped = np.clip(
            np.asarray(action, dtype=np.float64), self.action_low, self.action_high
        ).astype(np.float32)

        pos_before = float(self.data.qpos[0])
        self._new_jump_events = 0
        self._new_jump_landings = 0
        self._new_jump_dense = 0.0
        self.data.ctrl[:] = clipped
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            self._substep_count += 1
            state = np.concatenate([self.data.qpos, self.data.qvel])
            self._update_jump_state(
                torso_height=float(self.data.xpos[self._torso_id, 2]),
                healthy=bool(self._healthy(state)),
                contact=self._has_ground_contact(),
                substep=self._substep_count - 1,
            )

        pos_after = float(self.data.qpos[0])
        torso_height = float(self.data.xpos[self._torso_id, 2])
        speed = (pos_after - pos_before) / self.dt
        action_sq = float(np.square(clipped).sum())
        cfg = self.reward_config
        track_slow = cfg.tracking_baseline - cfg.tracking_scale * abs(speed - 1.0)
        track_fast = cfg.tracking_baseline - cfg.tracking_scale * abs(speed - 2.0)
        energy = cfg.energy_baseline - cfg.energy_cost_scale * action_sq
        low = 1.0 - cfg.low_gain * (torso_height - cfg.low_target_height) ** 2
        jump = (
            self._new_jump_dense
            + cfg.jump_event_reward * self._new_jump_events
        )
        rewards = np.array(
            [track_slow, track_fast, energy, low, jump], dtype=np.float32
        )

        state = np.concatenate([self.data.qpos, self.data.qvel])
        terminated = not self._healthy(state)
        self._step_count += 1
        truncated = self._step_count >= self.max_episode_steps
        self._done = bool(terminated or truncated)
        info = {
            "height": torso_height,
            "torso_x": float(self.data.xpos[self._torso_id, 0]),
            "torso_z": torso_height,
            "speed": float(speed),
            "action_sq": action_sq,
            "ground_contact": self._has_ground_contact(),
            "jump_events": len(self.jump_events),
            "new_jump_events": self._new_jump_events,
            "new_jump_landings": self._new_jump_landings,
            "jump_dense_reward": float(self._new_jump_dense),
            "step": self._step_count,
        }
        return self._observation(), rewards, bool(terminated), bool(truncated), info

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _healthy(state: np.ndarray) -> bool:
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
        return copy.deepcopy(self._rng.bit_generator.state)

    def set_rng_state(self, state: dict) -> None:
        self._rng.bit_generator.state = copy.deepcopy(state)

    def close(self) -> None:
        return None
