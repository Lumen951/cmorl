"""Phase 2B preference-conditioned TD3 trainer and deterministic evaluation.

Single-task experts and the shared A/B/C actor use the same five-slot actor and
vector-critic architecture.  A transition stores the vector of rewards visible
for the trained task set.  For the shared actor, training preferences are drawn
uniformly among the exact A, B and C requests on each batch; each transition
is stored once and counted once as a real interaction.  No reward model or reward
completion is needed for these single-stage developments because every active
objective's reward is observable at every step.

The development training uses deterministic evaluation seeds 10000--10031 and
acceptance seeds 10100--10131.  Evaluation is isolated in a separate
environment and never feeds replay, preferences, or optimizer state.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
from statistics import mean
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .hopper_policy import PreferenceActor
from .hopper_trainer import VectorCritic, _init_xavier_normal
from .mo_hopper_v2 import (
    MOHopperV2Env,
    RewardV2Config,
    SHARED_TASKS,
    TARGET_SPEED,
    TASK_OBJECTIVES,
    V2_OBJECTIVES,
    task_preference,
    task_visible_mask,
)


@dataclass(frozen=True)
class Phase2BTrainerConfig:
    seed: int = 202
    task: str = "A"
    hidden_dim: int = 256
    layers: int = 2
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    batch_size: int = 256
    replay_capacity: int = 1_000_000
    warmup_steps: int = 10_000
    gamma: float = 0.99
    tau: float = 0.005
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    exploration_noise: float = 0.1
    actor_delay: int = 2
    soft_update_mode: str = "every_step"
    xavier_init: bool = True
    scale_exploration_noise: bool = True
    grad_clip_norm: float = 100.0
    device: str = "cpu"

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> None:
        if self.task not in (*TASK_OBJECTIVES, "shared"):
            raise ValueError(f"unknown task: {self.task}")
        if self.soft_update_mode not in ("every_step", "actor_update"):
            raise ValueError(f"unknown soft_update_mode: {self.soft_update_mode}")
        if self.actor_delay < 1 or self.batch_size < 1 or self.replay_capacity < self.batch_size:
            raise ValueError("invalid delay, batch size or replay capacity")
        if self.hidden_dim < 1 or self.layers < 1:
            raise ValueError("invalid network size")
        if not np.isfinite(self.gamma) or not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must lie in [0, 1]")
        if not np.isfinite(self.tau) or not 0.0 < self.tau <= 1.0:
            raise ValueError("tau must lie in (0, 1]")


class TaskReplay:
    """Flat replay of real transitions with insertion steps for age logging."""

    def __init__(self, capacity: int, obs_dim: int, action_dim: int, num_objectives: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.action = np.zeros((self.capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, num_objectives), dtype=np.float32)
        self.visible = np.zeros((self.capacity, num_objectives), dtype=bool)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros(self.capacity, dtype=bool)
        self.entry_step = np.zeros(self.capacity, dtype=np.int64)
        self.size = 0
        self.position = 0
        self.added = 0

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        rewards: np.ndarray,
        visible: np.ndarray,
        next_obs: np.ndarray,
        done: bool,
        step: int,
    ) -> None:
        index = self.position
        self.obs[index] = obs
        self.action[index] = action
        self.rewards[index] = rewards
        self.visible[index] = visible
        self.next_obs[index] = next_obs
        self.done[index] = bool(done)
        self.entry_step[index] = int(step)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self.added += 1

    def clear(self) -> None:
        self.size = 0
        self.position = 0

    def sample(
        self, batch_size: int, rng: np.random.Generator, current_step: int
    ) -> dict[str, torch.Tensor]:
        if self.size < batch_size:
            raise ValueError(f"replay holds {self.size} transitions, need {batch_size}")
        indices = rng.integers(0, self.size, size=batch_size)
        return {
            "obs": torch.as_tensor(self.obs[indices]),
            "action": torch.as_tensor(self.action[indices]),
            "rewards": torch.as_tensor(self.rewards[indices]),
            "visible": torch.as_tensor(self.visible[indices]),
            "next_obs": torch.as_tensor(self.next_obs[indices]),
            "done": torch.as_tensor(self.done[indices]),
            "age": torch.as_tensor(
                np.maximum(0, int(current_step) - self.entry_step[indices]),
                dtype=torch.float32,
            ),
        }

    def __len__(self) -> int:
        return self.size


@dataclass
class Phase2BStats:
    env_steps: int = 0
    critic_updates: int = 0
    actor_updates: int = 0
    episodes: int = 0
    critic_loss: float = float("nan")
    actor_loss: float = float("nan")
    q_abs: float = float("nan")


STATS_FIELDS = {field.name for field in fields(Phase2BStats)}
SNAPSHOT_FORMAT = "cmorl-hopper-phase2b-snapshot-v1"


class Phase2BTrainer:
    """Preference-conditioned TD3 on the versioned Phase 2B rewards."""

    def __init__(
        self,
        config: Phase2BTrainerConfig | None = None,
        reward_config: RewardV2Config | None = None,
    ) -> None:
        self.config = config if config is not None else Phase2BTrainerConfig()
        self.config.validate()
        self.reward_config = reward_config if reward_config is not None else RewardV2Config()
        self.reward_config.validate()
        torch.manual_seed(self.config.seed)
        self.env = MOHopperV2Env(seed=self.config.seed, reward=self.reward_config)
        self.tasks = SHARED_TASKS if self.config.task == "shared" else (self.config.task,)
        self.visible_mask = task_visible_mask(self.tasks)
        self.encountered_mask = self.visible_mask.copy()
        self.task_preferences = {
            task: torch.as_tensor(task_preference(task), dtype=torch.float32)
            for task in self.tasks
        }
        self.observation_dim = self.env.obs_dim
        self.action_dim = self.env.action_dim
        self.num_objectives = self.env.num_objectives
        self.action_low = torch.as_tensor(self.env.action_low, dtype=torch.float32)
        self.action_high = torch.as_tensor(self.env.action_high, dtype=torch.float32)

        self.exploration_rng = np.random.default_rng(self.config.seed + 2000)
        self.preference_rng = np.random.default_rng(self.config.seed + 3000)
        self.replay_rng = np.random.default_rng(self.config.seed + 4000)
        self.noise_generator = torch.Generator().manual_seed(self.config.seed + 2000)

        self.actor = PreferenceActor(
            hidden_dim=self.config.hidden_dim, layers=self.config.layers
        )
        if self.config.xavier_init:
            self.actor.apply(_init_xavier_normal)
        self.actor_target = PreferenceActor(
            hidden_dim=self.config.hidden_dim, layers=self.config.layers
        )
        self.actor_target.load_state_dict(self.actor.state_dict())

        critic_args = dict(
            obs_dim=self.observation_dim,
            action_dim=self.action_dim,
            preference_dim=self.num_objectives,
            num_objectives=self.num_objectives,
            hidden_dim=self.config.hidden_dim,
            layers=self.config.layers,
        )
        self.q1 = VectorCritic(**critic_args)
        self.q2 = VectorCritic(**critic_args)
        if self.config.xavier_init:
            self.q1.apply(_init_xavier_normal)
            self.q2.apply(_init_xavier_normal)
        self.q1_target = VectorCritic(**critic_args)
        self.q2_target = VectorCritic(**critic_args)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=self.config.critic_lr
        )
        self.replay = TaskReplay(
            capacity=self.config.replay_capacity,
            obs_dim=self.observation_dim,
            action_dim=self.action_dim,
            num_objectives=self.num_objectives,
        )
        self.stats = Phase2BStats()
        self._last_observation: np.ndarray | None = None
        self._last_preference: np.ndarray | None = None
        self._current_task: str | None = None
        self._episode_index = 0
        self._behavior_task_counts = {task: 0 for task in self.tasks}
        self._metric_window: dict[str, float] = {}
        self._metric_counts: dict[str, int] = {}
        self._task_window_counts = {task: 0 for task in self.tasks}
        self._jump_events_seen = 0
        self._jump_landings_seen = 0
        self._last_actor_parameters = self._parameter_snapshot(self.actor.parameters())
        self._last_critic_parameters = self._parameter_snapshot(
            list(self.q1.parameters()) + list(self.q2.parameters())
        )

    # ------------------------------------------------------------ diagnostics
    @staticmethod
    def _parameter_snapshot(parameters: Sequence[nn.Parameter]) -> list[torch.Tensor]:
        return [parameter.detach().clone() for parameter in parameters]

    def _record_metric(self, name: str, value: float) -> None:
        value = float(value)
        if not np.isfinite(value):
            return
        self._metric_window[name] = self._metric_window.get(name, 0.0) + value
        self._metric_counts[name] = self._metric_counts.get(name, 0) + 1

    def _parameter_delta(self, parameters, previous: list[torch.Tensor]) -> float:
        total = 0.0
        with torch.no_grad():
            for parameter, old in zip(parameters, previous):
                total += float(((parameter.detach() - old) ** 2).sum().item())
        return float(np.sqrt(total))

    def _sample_training_preferences(
        self, batch_size: int, rng: np.random.Generator
    ) -> torch.Tensor:
        if len(self.tasks) == 1:
            return self.task_preferences[self.tasks[0]].unsqueeze(0).expand(batch_size, -1).clone()
        choices = rng.integers(0, len(self.tasks), size=batch_size)
        preferences = torch.empty((batch_size, self.num_objectives), dtype=torch.float32)
        for index, task in enumerate(self.tasks):
            mask = choices == index
            if bool(mask.any()):
                preferences[mask] = self.task_preferences[task]
        return preferences

    # ----------------------------------------------------------------- acting
    def _choose_episode_task(self) -> None:
        task = self.tasks[self._episode_index % len(self.tasks)]
        self._current_task = task
        self._last_preference = task_preference(task)

    def reset_environment(self) -> np.ndarray:
        self._choose_episode_task()
        self._episode_index += 1
        self._last_observation = self.env.reset()
        return self._last_observation

    def act(self, observation: np.ndarray, preference: np.ndarray, *, explore: bool = True) -> np.ndarray:
        if explore and self.stats.env_steps < self.config.warmup_steps:
            return self.exploration_rng.uniform(
                self.env.action_low, self.env.action_high
            ).astype(np.float32)
        with torch.no_grad():
            obs_tensor = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
            pref_tensor = torch.as_tensor(preference, dtype=torch.float32).unsqueeze(0)
            action = self.actor(obs_tensor, pref_tensor).squeeze(0).numpy()
        if explore:
            noise_std: float | np.ndarray = self.config.exploration_noise
            if self.config.scale_exploration_noise:
                noise_std = self.config.exploration_noise * self.env.action_high
            action = action + self.exploration_rng.normal(
                0.0, noise_std, size=self.action_dim
            ).astype(np.float32)
        return np.clip(action, self.env.action_low, self.env.action_high).astype(np.float32)

    # ---------------------------------------------------------------- updates
    def _sample_batch(self) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        batch = self.replay.sample(
            self.config.batch_size, self.replay_rng, self.stats.env_steps
        )
        preferences = self._sample_training_preferences(
            self.config.batch_size, self.preference_rng
        )
        return batch, preferences

    def update_critic(self) -> float:
        batch, preference = self._sample_batch()
        obs = batch["obs"]
        action = batch["action"]
        next_obs = batch["next_obs"]
        done = batch["done"].to(torch.float32)
        masks = torch.as_tensor(self.encountered_mask, dtype=torch.bool).unsqueeze(0)
        rewards = batch["rewards"] * masks.to(torch.float32)
        noise = torch.randn(action.shape, generator=self.noise_generator) * self.config.policy_noise
        noise = noise.clamp(-self.config.noise_clip, self.config.noise_clip)
        with torch.no_grad():
            next_action = (self.actor_target(next_obs, preference) + noise).clamp(
                self.action_low, self.action_high
            )
            target_q1 = self.q1_target(next_obs, next_action, preference)
            target_q2 = self.q2_target(next_obs, next_action, preference)
            weighted_q1 = (target_q1 * preference).sum(dim=-1, keepdim=True)
            weighted_q2 = (target_q2 * preference).sum(dim=-1, keepdim=True)
            target_vector = torch.where(weighted_q1 <= weighted_q2, target_q1, target_q2)
            target = rewards + self.config.gamma * (1.0 - done.unsqueeze(1)) * target_vector
        q1 = self.q1(obs, action, preference)
        q2 = self.q2(obs, action, preference)
        mask_float = torch.as_tensor(self.encountered_mask, dtype=torch.float32).unsqueeze(0)
        normaliser = mask_float.sum().clamp_min(1.0) * q1.shape[0] * 2.0
        loss = (
            (F.smooth_l1_loss(q1, target, reduction="none") * mask_float).sum()
            + (F.smooth_l1_loss(q2, target, reduction="none") * mask_float).sum()
        ) / normaliser
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            list(self.q1.parameters()) + list(self.q2.parameters()),
            self.config.grad_clip_norm,
        ) if self.config.grad_clip_norm > 0 else torch.tensor(0.0)
        self.critic_optimizer.step()
        self.stats.critic_updates += 1
        self.stats.critic_loss = float(loss.detach())
        with torch.no_grad():
            active_q = q1[:, masks[0]]
            active_target = target[:, masks[0]]
            self.stats.q_abs = float(active_q.abs().mean().item())
            self._record_metric("critic_loss", self.stats.critic_loss)
            self._record_metric("critic_grad_norm", float(grad_norm))
            self._record_metric("critic_q_abs", self.stats.q_abs)
            self._record_metric("critic_target_abs", float(active_target.abs().mean().item()))
            self._record_metric(
                "critic_td_abs", float((active_q - active_target).abs().mean().item())
            )
            self._record_metric("replay_age_mean", float(batch["age"].mean().item()))
        return self.stats.critic_loss

    def update_actor(self) -> float:
        batch, preference = self._sample_batch()
        obs = batch["obs"]
        policy_action = self.actor(obs, preference)
        q1 = self.q1(obs, policy_action, preference)
        weighted_q = (q1 * preference).sum(dim=-1)
        loss = -weighted_q.mean()
        self.stats.actor_loss = float(loss.detach())
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(), self.config.grad_clip_norm
        ) if self.config.grad_clip_norm > 0 else torch.tensor(0.0)
        self.actor_optimizer.step()
        self.critic_optimizer.zero_grad(set_to_none=True)
        self.stats.actor_updates += 1
        self.stats.actor_loss = float(loss.detach())
        self._record_metric("actor_loss", self.stats.actor_loss)
        self._record_metric("actor_grad_norm", float(grad_norm))
        self._record_metric("actor_weighted_q", float(weighted_q.detach().mean().item()))
        return self.stats.actor_loss

    def soft_update(self) -> None:
        tau = self.config.tau
        with torch.no_grad():
            for target, source in (
                (self.actor_target, self.actor),
                (self.q1_target, self.q1),
                (self.q2_target, self.q2),
            ):
                for target_parameter, source_parameter in zip(
                    target.parameters(), source.parameters()
                ):
                    target_parameter.mul_(1.0 - tau).add_(source_parameter, alpha=tau)

    # -------------------------------------------------------------- snapshots
    def snapshot_state(self) -> dict:
        return {
            "format": SNAPSHOT_FORMAT,
            "config": self.config.to_dict(),
            "reward_config": self.reward_config.to_dict(),
            "tasks": list(self.tasks),
            "visible_mask": self.visible_mask.copy(),
            "stats": asdict(self.stats),
            "models": {
                "actor": self.actor.state_dict(),
                "actor_target": self.actor_target.state_dict(),
                "q1": self.q1.state_dict(),
                "q2": self.q2.state_dict(),
                "q1_target": self.q1_target.state_dict(),
                "q2_target": self.q2_target.state_dict(),
            },
            "optimizers": {
                "actor": self.actor_optimizer.state_dict(),
                "critic": self.critic_optimizer.state_dict(),
            },
            "rng": {
                "exploration": copy.deepcopy(self.exploration_rng.bit_generator.state),
                "preference": copy.deepcopy(self.preference_rng.bit_generator.state),
                "replay": copy.deepcopy(self.replay_rng.bit_generator.state),
                "noise_generator": self.noise_generator.get_state().clone(),
                "environment": self.env.get_rng_state(),
            },
            "behavior_task_counts": dict(self._behavior_task_counts),
            "episode_index": self._episode_index,
        }

    def save_snapshot(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.snapshot_state(), target)
        return target

    # --------------------------------------------------------------- training
    def _reset_window(self) -> None:
        self._metric_window.clear()
        self._metric_counts.clear()
        for task in self.tasks:
            self._task_window_counts[task] = 0

    def _log_values(self) -> dict:
        values: dict[str, float | int | None] = {
            "env_steps": self.stats.env_steps,
            "critic_updates": self.stats.critic_updates,
            "actor_updates": self.stats.actor_updates,
            "episodes": self.stats.episodes,
            "replay_size": len(self.replay),
            "replay_added": self.replay.added,
            "replay_capacity": self.replay.capacity,
            "critic_loss_last": self.stats.critic_loss,
            "actor_loss_last": self.stats.actor_loss,
            "q_abs_last": self.stats.q_abs,
            "jump_events_seen": self._jump_events_seen,
            "jump_landings_seen": self._jump_landings_seen,
        }
        for name in sorted(set(self._metric_window) | {
            "critic_loss", "actor_loss", "critic_grad_norm", "actor_grad_norm",
            "critic_q_abs", "critic_target_abs", "critic_td_abs", "actor_weighted_q",
            "replay_age_mean", "episode_return", "episode_length",
        }):
            count = self._metric_counts.get(name, 0)
            values[name] = self._metric_window.get(name, 0.0) / count if count else None
        values["actor_param_delta_l2"] = self._parameter_delta(
            self.actor.parameters(), self._last_actor_parameters
        )
        values["critic_param_delta_l2"] = self._parameter_delta(
            list(self.q1.parameters()) + list(self.q2.parameters()),
            self._last_critic_parameters,
        )
        self._last_actor_parameters = self._parameter_snapshot(self.actor.parameters())
        self._last_critic_parameters = self._parameter_snapshot(
            list(self.q1.parameters()) + list(self.q2.parameters())
        )
        window_total = sum(self._task_window_counts.values())
        for task in self.tasks:
            values[f"behavior_fraction_{task}"] = (
                self._task_window_counts[task] / window_total if window_total else None
            )
        self._reset_window()
        return values

    def learn(
        self,
        total_steps: int,
        *,
        log_every: int = 5000,
        on_log: Callable[["Phase2BTrainer", dict], None] | None = None,
    ) -> Phase2BStats:
        if self._last_observation is None or self.env._done:
            self.reset_environment()
        episode_return = np.zeros(self.num_objectives, dtype=np.float64)
        episode_steps = 0
        last_logged = self.stats.env_steps
        while self.stats.env_steps < total_steps:
            observation = self._last_observation
            preference = self._last_preference
            assert observation is not None and preference is not None and self._current_task
            action = self.act(observation, preference, explore=True)
            next_obs, rewards, terminated, truncated, info = self.env.step(action)
            self._jump_events_seen += int(info["new_jump_events"])
            self._jump_landings_seen += int(info["new_jump_landings"])
            stored_rewards = rewards * self.visible_mask
            self.replay.add(
                observation,
                action,
                stored_rewards,
                self.visible_mask,
                next_obs,
                terminated,
                self.stats.env_steps,
            )
            self.stats.env_steps += 1
            self._behavior_task_counts[self._current_task] += 1
            self._task_window_counts[self._current_task] += 1
            episode_return += stored_rewards
            episode_steps += 1
            if terminated or truncated:
                self.stats.episodes += 1
                scalar_return = float(episode_return @ preference)
                self._record_metric("episode_return", scalar_return)
                self._record_metric("episode_length", episode_steps)
                episode_return[:] = 0.0
                episode_steps = 0
                self.reset_environment()
            else:
                self._last_observation = next_obs

            if (
                self.stats.env_steps > self.config.warmup_steps
                and len(self.replay) >= self.config.batch_size
            ):
                self.update_critic()
                acted = self.stats.critic_updates % self.config.actor_delay == 0
                if acted:
                    self.update_actor()
                if self.config.soft_update_mode == "actor_update":
                    if acted:
                        self.soft_update()
                else:
                    self.soft_update()

            if on_log is not None and self.stats.env_steps - last_logged >= log_every:
                last_logged = self.stats.env_steps
                on_log(self, self._log_values())
        if on_log is not None and last_logged != self.stats.env_steps:
            on_log(self, self._log_values())
        return self.stats


def load_actor_from_snapshot(path: str | Path) -> tuple[PreferenceActor, dict]:
    """Load only the actor from a trusted local Phase 2B snapshot."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("format") != SNAPSHOT_FORMAT:
        raise ValueError(f"unsupported snapshot format: {payload.get('format')!r}")
    config = Phase2BTrainerConfig(**payload["config"])
    actor = PreferenceActor(hidden_dim=config.hidden_dim, layers=config.layers)
    actor.load_state_dict(payload["models"]["actor"])
    actor.eval()
    return actor, payload


# --------------------------------------------------------------- evaluation
def evaluate_request(
    actor: PreferenceActor | None,
    task: str,
    seeds: Sequence[int],
    reward_config: RewardV2Config,
    *,
    policy_label: str = "policy",
) -> list[dict]:
    """Deterministically evaluate one task request on fixed reset seeds."""
    if task not in TASK_OBJECTIVES:
        raise ValueError(f"unknown task: {task}")
    preference = task_preference(task)
    pref_tensor = torch.as_tensor(preference, dtype=torch.float32).unsqueeze(0)
    env = MOHopperV2Env(seed=int(seeds[0]), reward=reward_config)
    target_speed = TARGET_SPEED.get(task)
    target_distance = (
        float(target_speed) * env.dt * env.max_episode_steps
        if target_speed is not None else None
    )
    rows: list[dict] = []
    try:
        for seed in seeds:
            obs = env.reset(seed=int(seed))
            initial_qpos = env.data.qpos.copy()
            returns = np.zeros(env.num_objectives, dtype=np.float64)
            speeds: list[float] = []
            heights: list[float] = []
            max_angle = 0.0
            effort_sum = 0.0
            length = 0
            terminated = truncated = False
            while True:
                if actor is None:
                    action = np.zeros(env.action_dim, dtype=np.float32)
                else:
                    with torch.no_grad():
                        action = (
                            actor(
                                torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0),
                                pref_tensor,
                            )
                            .squeeze(0)
                            .numpy()
                        )
                obs, rewards, terminated, truncated, info = env.step(action)
                returns += rewards
                speeds.append(float(info["speed"]))
                heights.append(float(info["height"]))
                max_angle = max(max_angle, float(np.abs(env.data.qpos[2:6]).max()))
                effort_sum += float(info["action_sq"])
                length += 1
                if terminated or truncated:
                    break
            final_qpos = env.data.qpos.copy()
            distance = float(final_qpos[0] - initial_qpos[0])
            healthy_full = bool(truncated and not terminated and length == env.max_episode_steps)
            if not terminated:
                cause = "time_limit"
            else:
                height_bad = bool(final_qpos[1] <= 0.4)
                angle_bad = bool(np.any(np.abs(final_qpos[2:6]) >= np.pi / 2.0))
                cause = "height+angle" if height_bad and angle_bad else "height" if height_bad else "angle" if angle_bad else "other"
            speed_error = (
                mean(abs(speed - float(target_speed)) for speed in speeds)
                if target_speed is not None else None
            )
            if task == "J":
                base_success = healthy_full and len(env.jump_events) >= 2
            else:
                assert speed_error is not None and target_distance is not None
                base_success = bool(
                    healthy_full
                    and speed_error <= 0.3
                    and distance >= 0.75 * target_distance
                )
            row = {
                "policy": policy_label,
                "task": task,
                "reset_seed": int(seed),
                "target_speed_mps": target_speed,
                "length": int(length),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "termination_cause": cause,
                "healthy_full": healthy_full,
                "base_success": bool(base_success),
                "mean_abs_speed_error_mps": speed_error,
                "mean_speed_mps": distance / (length * env.dt) if length else None,
                "distance_m": distance,
                "target_distance_m": target_distance,
                "mean_torso_height_m": mean(heights) if heights else None,
                "min_torso_height_m": min(heights) if heights else None,
                "max_abs_joint_angle_rad": max_angle,
                "effort_sum": effort_sum,
                "effort_per_step": effort_sum / length if length else None,
                "cost_per_forward_metre": effort_sum / distance if distance > 0.1 else None,
                "weighted_return": float(returns @ preference),
                **{f"return_{name}": float(returns[i]) for i, name in enumerate(V2_OBJECTIVES)},
                "jump_events": len(env.jump_events),
                "jump_events_json": json.dumps(env.jump_events, separators=(",", ":")),
                "jump_failures_json": json.dumps(env.jump_failures, separators=(",", ":")),
            }
            rows.append(row)
    finally:
        env.close()
    return rows


def summarize_episodes(rows: Sequence[dict], task: str) -> dict:
    """Compact aggregate of fixed-panel episode rows for one request."""
    if not rows:
        raise ValueError("cannot summarize empty rows")
    def avg(name: str):
        values = [float(row[name]) for row in rows if row.get(name) is not None]
        return float(mean(values)) if values else None
    failure_totals: dict[str, int] = {}
    for row in rows:
        for name, value in json.loads(row["jump_failures_json"]).items():
            failure_totals[name] = failure_totals.get(name, 0) + int(value)
    return {
        "task": task,
        "episodes": len(rows),
        "success_count": sum(bool(row["base_success"]) for row in rows),
        "healthy_full_count": sum(bool(row["healthy_full"]) for row in rows),
        "mean_length": avg("length"),
        "mean_weighted_return": avg("weighted_return"),
        "mean_abs_speed_error_mps": avg("mean_abs_speed_error_mps"),
        "mean_speed_mps": avg("mean_speed_mps"),
        "mean_distance_m": avg("distance_m"),
        "mean_torso_height_m": avg("mean_torso_height_m"),
        "min_torso_height_m": min(float(row["min_torso_height_m"]) for row in rows),
        "max_abs_joint_angle_rad": max(float(row["max_abs_joint_angle_rad"]) for row in rows),
        "mean_effort_per_step": avg("effort_per_step"),
        "mean_cost_per_forward_metre": avg("cost_per_forward_metre"),
        "jump_event_count_total": sum(int(row["jump_events"]) for row in rows),
        "jump_failure_totals": failure_totals,
        "termination_causes": {
            cause: sum(row["termination_cause"] == cause for row in rows)
            for cause in sorted({row["termination_cause"] for row in rows})
        },
    }
