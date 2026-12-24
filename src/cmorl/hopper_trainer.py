"""Continuous-control TD3 trainer for MO-Hopper (SPEC-025 development candidate).

The structure follows the CORE3 TD3 reference:

* a preference-conditioned actor ``pi(a | s, omega)``;
* two vector critics with one Q value per objective, scalarised by the
  preference vector, with separate target networks;
* delayed actor updates, target-policy smoothing and soft target updates;
* a multi-objective reward model: shared encoder, next-state head and one
  reward head per objective.  Only objectives visible at the stage of a
  transition are supervised; old encountered objectives are completed by the
  reward model; future objectives receive zero weight and never enter a loss.

The default numbers are the SPEC-025 section 8.1 candidates (``2x256``,
batch 256, lr 3e-4, gamma 0.99, tau 0.005, one critic update per environment
step after warmup, actor every two critic updates).  They are a development
configuration, not the frozen CORE3 settings.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .hopper_policy import PreferenceActor, save_live_actor
from .mo_hopper import (
    CORE3_STAGES,
    OBJECTIVES,
    PILOT_HISTORY_STAGES,
    MOHopperEnv,
    mask_rewards,
)

OBJECTIVE_INDEX = {name: index for index, name in enumerate(OBJECTIVES)}

# Named stage pairs used by the development CLI (SPEC-025).
STAGE_NAMES = {
    "forward_energy": (0, 3),
    "energy_jump": (3, 1),
    "jump_backward": (1, 2),
    "backward_low": (2, 4),
    "low_forward": (4, 0),
    "energy_low": (3, 4),
}


def resolve_stage(name: str) -> tuple[int, int]:
    """Return the visible objective pair for a stage name or indices."""
    if name in STAGE_NAMES:
        return STAGE_NAMES[name]
    parts = [part.strip() for part in name.replace("/", ",").split(",") if part.strip()]
    if len(parts) == 2:
        if all(part in OBJECTIVE_INDEX for part in parts):
            first, second = (OBJECTIVE_INDEX[part] for part in parts)
            return (first, second)
        try:
            pair = tuple(int(part) for part in parts)
        except ValueError as error:
            raise ValueError(f"Unknown stage name or objectives: {name}") from error
        if len(pair) == 2 and 0 <= pair[0] < len(OBJECTIVES) and 0 <= pair[1] < len(OBJECTIVES):
            return pair  # type: ignore[return-value]
    raise ValueError(f"Unknown stage name or objectives: {name}")


def _init_xavier_normal(module: nn.Module) -> None:
    """CORE3 ``init_weights``: xavier_normal Linear weights with zero bias."""
    if isinstance(module, nn.Linear):
        nn.init.xavier_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


@dataclass(frozen=True)
class HopperTrainerConfig:
    """Development training hyperparameters (SPEC-025 section 8.1 candidates)."""

    seed: int = 101
    hidden_dim: int = 256
    layers: int = 2
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    reward_lr: float = 1e-4
    batch_size: int = 256
    replay_capacity: int = 100_000
    warmup_steps: int = 10_000
    gamma: float = 0.99
    tau: float = 0.005
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    exploration_noise: float = 0.1
    actor_delay: int = 2
    # CORE3 td3_learner updates the target networks inside the actor update
    # block (actor_freq=10), not on every critic step; "actor_update" mirrors
    # that cadence, "every_step" keeps the plain TD3 candidate behaviour.
    soft_update_mode: str = "every_step"
    # CORE3 TransitionReplayBuffer use_her/weight_num: store extra copies of a
    # transition with freshly sampled preferences (0 disables the augmentation).
    preference_augment: int = 0
    xavier_init: bool = False
    scale_exploration_noise: bool = False
    grad_clip_norm: float = 100.0
    reward_batch_size: int = 256
    reward_state_loss_weight: float = 1.0
    freeze_reward_encoder_after_first_stage: bool = True
    device: str = "cpu"

    def to_dict(self) -> dict:
        return asdict(self)


class HopperReplay:
    """Flat numpy replay buffer with per-transition visible-objective masks."""

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        action_dim: int,
        preference_dim: int,
        num_objectives: int,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.action = np.zeros((self.capacity, action_dim), dtype=np.float32)
        self.preference = np.zeros((self.capacity, preference_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, num_objectives), dtype=np.float32)
        self.visible = np.zeros((self.capacity, num_objectives), dtype=bool)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros(self.capacity, dtype=bool)
        self.size = 0
        self.position = 0

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        rewards: np.ndarray,
        visible: np.ndarray,
        next_obs: np.ndarray,
        done: bool,
        preference: np.ndarray,
    ) -> None:
        index = self.position
        self.obs[index] = obs
        self.action[index] = action
        self.preference[index] = preference
        self.rewards[index] = rewards
        self.visible[index] = visible
        self.next_obs[index] = next_obs
        self.done[index] = bool(done)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def clear(self) -> None:
        self.size = 0
        self.position = 0

    def __len__(self) -> int:
        return self.size

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        if self.size < batch_size:
            raise ValueError(f"replay holds {self.size} transitions, need {batch_size}")
        indices = rng.integers(0, self.size, size=batch_size)
        return {
            "obs": torch.as_tensor(self.obs[indices]),
            "action": torch.as_tensor(self.action[indices]),
            "preference": torch.as_tensor(self.preference[indices]),
            "rewards": torch.as_tensor(self.rewards[indices]),
            "visible": torch.as_tensor(self.visible[indices]),
            "next_obs": torch.as_tensor(self.next_obs[indices]),
            "done": torch.as_tensor(self.done[indices]),
        }


class VectorCritic(nn.Module):
    """Q(s, a, omega) -> one value per objective (CORE3 per-objective heads)."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        preference_dim: int,
        num_objectives: int,
        hidden_dim: int = 256,
        layers: int = 2,
    ) -> None:
        super().__init__()
        input_dim = obs_dim + action_dim + preference_dim
        modules: list[nn.Module] = []
        for _ in range(layers):
            modules.extend([nn.Linear(input_dim, hidden_dim), nn.ReLU()])
            input_dim = hidden_dim
        modules.append(nn.Linear(input_dim, num_objectives))
        self.net = nn.Sequential(*modules)

    def forward(self, obs: torch.Tensor, action: torch.Tensor, preference: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, action, preference], dim=-1))


class MultiObjectiveRewardModel(nn.Module):
    """Shared encoder, next-state head and one reward head per objective."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        num_objectives: int,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
        )
        self.state_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, obs_dim),
        )
        self.reward_heads = nn.ModuleList(
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LeakyReLU(),
                nn.Linear(hidden_dim, 1),
            )
            for _ in range(num_objectives)
        )

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feature = self.encoder(torch.cat([obs, action], dim=-1))
        next_state = self.state_head(feature)
        rewards = torch.cat([head(feature) for head in self.reward_heads], dim=-1)
        return next_state, rewards


@dataclass
class TrainerStats:
    env_steps: int = 0
    critic_updates: int = 0
    actor_updates: int = 0
    reward_updates: int = 0
    episodes: int = 0
    critic_loss: float = float("nan")
    actor_loss: float = float("nan")
    reward_loss: float = float("nan")
    critic_q_abs: float = float("nan")
    actor_q: float = float("nan")


SNAPSHOT_FORMAT = "cmorl-hopper-snapshot-v1"
STATS_FIELDS = {field.name for field in fields(TrainerStats)}


class HopperTrainer:
    """Preference-conditioned TD3 with a multi-objective reward model."""

    def __init__(self, config: HopperTrainerConfig | None = None) -> None:
        self.config = config if config is not None else HopperTrainerConfig()
        if self.config.soft_update_mode not in ("every_step", "actor_update"):
            raise ValueError(f"Unknown soft_update_mode: {self.config.soft_update_mode}")
        torch.manual_seed(self.config.seed)
        self.env = MOHopperEnv(seed=self.config.seed)
        self.observation_dim = self.env.obs_dim
        self.action_dim = self.env.action_dim
        self.num_objectives = self.env.num_objectives
        self.action_low = torch.as_tensor(self.env.action_low, dtype=torch.float32)
        self.action_high = torch.as_tensor(self.env.action_high, dtype=torch.float32)

        self.exploration_rng = np.random.default_rng(self.config.seed + 2000)
        self.preference_rng = np.random.default_rng(self.config.seed + 3000)
        self.replay_rng = np.random.default_rng(self.config.seed + 4000)
        self.augment_rng = np.random.default_rng(self.config.seed + 5000)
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

        self.reward_model = MultiObjectiveRewardModel(
            obs_dim=self.observation_dim,
            action_dim=self.action_dim,
            num_objectives=self.num_objectives,
            hidden_dim=self.config.hidden_dim,
        )

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()),
            lr=self.config.critic_lr,
        )
        self.reward_optimizer: torch.optim.Adam | None = None

        self.replay = HopperReplay(
            capacity=self.config.replay_capacity,
            obs_dim=self.observation_dim,
            action_dim=self.action_dim,
            preference_dim=self.num_objectives,
            num_objectives=self.num_objectives,
        )

        self.stats = TrainerStats()
        self.stage_index = -1
        self.visible_objectives: tuple[int, int] = ()
        self.encountered: set[int] = set()
        self.encountered_mask = np.zeros(self.num_objectives, dtype=bool)
        self.visible_mask = np.zeros(self.num_objectives, dtype=bool)
        self._last_observation: np.ndarray | None = None
        self._last_preference: np.ndarray | None = None

    # --------------------------------------------------------------- stages
    def set_stage(self, stage_index: int, visible_objectives: Sequence[int]) -> None:
        """Switch the visible objective pair, clear replay and reward optimiser.

        ``encountered`` grows monotonically: old objectives stay available for
        reward-model completion and preference sampling, future ones never do.
        """
        visible = tuple(int(index) for index in visible_objectives)
        if self.stage_index == stage_index and visible == self.visible_objectives:
            return
        if any(not 0 <= index < self.num_objectives for index in visible):
            raise ValueError(f"Invalid objective indices: {visible}")
        self.stage_index = int(stage_index)
        self.visible_objectives = visible  # type: ignore[assignment]
        self.encountered.update(visible)
        self.encountered_mask = np.zeros(self.num_objectives, dtype=bool)
        self.encountered_mask[sorted(self.encountered)] = True
        self.visible_mask = np.zeros(self.num_objectives, dtype=bool)
        self.visible_mask[list(visible)] = True
        self.replay.clear()
        self._configure_reward_optimizer()

    def _configure_reward_optimizer(self) -> None:
        frozen = (
            self.config.freeze_reward_encoder_after_first_stage and self.stage_index > 0
        )
        for parameter in self.reward_model.parameters():
            parameter.requires_grad = True
        if frozen:
            # CORE3 world_model_update_newhead: after the first phase only the
            # current objectives' reward heads are trainable.
            for parameter in self.reward_model.parameters():
                parameter.requires_grad = False
            for index in self.visible_objectives:
                for parameter in self.reward_model.reward_heads[index].parameters():
                    parameter.requires_grad = True
        parameters = [p for p in self.reward_model.parameters() if p.requires_grad]
        self.reward_optimizer = torch.optim.Adam(parameters, lr=self.config.reward_lr)

    # ----------------------------------------------------------- preferences
    def sample_preference(self, rng: np.random.Generator | None = None) -> np.ndarray:
        encountered = sorted(self.encountered)
        if not encountered:
            raise RuntimeError("set_stage() must be called before sampling preferences")
        generator = self.preference_rng if rng is None else rng
        weights = generator.dirichlet(np.ones(len(encountered), dtype=np.float64))
        preference = np.zeros(self.num_objectives, dtype=np.float32)
        preference[encountered] = weights.astype(np.float32)
        return preference

    # ---------------------------------------------------------------- acting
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
                # CORE3 ContinuousActionSelector scales exploration noise by
                # max_action: [2, 2, 4] * 0.1 = [0.2, 0.2, 0.4].
                noise_std = self.config.exploration_noise * self.env.action_high
            noise = self.exploration_rng.normal(
                0.0, noise_std, size=self.action_dim
            ).astype(np.float32)
            action = action + noise
        return np.clip(action, self.env.action_low, self.env.action_high).astype(np.float32)

    # ------------------------------------------------------------ evaluation
    def evaluate(self, preference: np.ndarray, *, episodes: int = 3) -> dict:
        """Deterministic greedy evaluation that only reports visible objectives.

        A separate environment instance is used so the training episode is not
        disturbed, and rewards of objectives outside the current stage are
        zeroed to keep the visible-label boundary.
        """
        if getattr(self, "_eval_env", None) is None:
            self._eval_env = MOHopperEnv(seed=self.config.seed + 9000)
        env = self._eval_env
        returns = np.zeros(self.num_objectives, dtype=np.float64)
        lengths = 0
        pref_tensor = torch.as_tensor(preference, dtype=torch.float32).unsqueeze(0)
        for _ in range(episodes):
            obs = env.reset()
            while True:
                with torch.no_grad():
                    action = (
                        self.actor(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0), pref_tensor)
                        .squeeze(0)
                        .numpy()
                    )
                obs, rewards, terminated, truncated, _ = env.step(action)
                returns += rewards * self.visible_mask
                lengths += 1
                if terminated or truncated:
                    break
        return {"returns": returns / episodes, "episode_length": lengths / episodes}

    # --------------------------------------------------------------- updates
    def complete_rewards(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Fill non-visible encountered objectives with the reward model."""
        with torch.no_grad():
            _, predicted = self.reward_model(batch["obs"], batch["action"])
        rewards = torch.where(batch["visible"], batch["rewards"], predicted)
        encountered = torch.as_tensor(self.encountered_mask, dtype=torch.bool).unsqueeze(0)
        return rewards * encountered.to(rewards.dtype)

    def update_critic(self, batch: dict[str, torch.Tensor] | None = None) -> float:
        if batch is None:
            batch = self.replay.sample(self.config.batch_size, self.replay_rng)
        obs = batch["obs"]
        action = batch["action"]
        preference = batch["preference"]
        next_obs = batch["next_obs"]
        done = batch["done"].to(torch.float32)
        rewards = self.complete_rewards(batch)
        with torch.no_grad():
            noise = torch.randn(action.shape, generator=self.noise_generator) * self.config.policy_noise
            noise = noise.clamp(-self.config.noise_clip, self.config.noise_clip)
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
        mask = torch.as_tensor(self.encountered_mask, dtype=torch.float32).unsqueeze(0).expand_as(q1)
        normaliser = mask.sum().clamp_min(1.0)
        with torch.no_grad():
            self.stats.critic_q_abs = float(
                ((q1.detach().abs() * mask).sum() / normaliser).item()
            )
        loss = (
            F.smooth_l1_loss(q1, target, reduction="none") * mask
        ).sum() / normaliser + (
            F.smooth_l1_loss(q2, target, reduction="none") * mask
        ).sum() / normaliser
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.config.grad_clip_norm > 0:
            nn.utils.clip_grad_norm_(
                list(self.q1.parameters()) + list(self.q2.parameters()),
                self.config.grad_clip_norm,
            )
        self.critic_optimizer.step()
        self.stats.critic_updates += 1
        self.stats.critic_loss = float(loss.detach())
        return self.stats.critic_loss

    def update_actor(self, batch: dict[str, torch.Tensor] | None = None) -> float:
        if batch is None:
            batch = self.replay.sample(self.config.batch_size, self.replay_rng)
        obs = batch["obs"]
        preference = batch["preference"]
        policy_action = self.actor(obs, preference)
        q1 = self.q1(obs, policy_action, preference)
        weighted_q = (q1 * preference).sum(dim=-1)
        loss = -weighted_q.mean()
        self.stats.actor_q = float(weighted_q.mean().detach().item())
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.config.grad_clip_norm > 0:
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.grad_clip_norm)
        self.actor_optimizer.step()
        self.critic_optimizer.zero_grad(set_to_none=True)
        self.stats.actor_updates += 1
        self.stats.actor_loss = float(loss.detach())
        return self.stats.actor_loss

    def update_reward_model(self, batch: dict[str, torch.Tensor] | None = None) -> float:
        if batch is None:
            batch = self.replay.sample(self.config.reward_batch_size, self.replay_rng)
        predicted_next, predicted_reward = self.reward_model(batch["obs"], batch["action"])
        mask = batch["visible"].to(predicted_reward.dtype)
        reward_loss = (
            (predicted_reward - batch["rewards"]) ** 2 * mask
        ).sum() / mask.sum().clamp_min(1.0)
        state_loss = F.mse_loss(predicted_next, batch["next_obs"])
        loss = reward_loss + self.config.reward_state_loss_weight * state_loss
        assert self.reward_optimizer is not None
        self.reward_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.config.grad_clip_norm > 0:
            nn.utils.clip_grad_norm_(
                [p for p in self.reward_model.parameters() if p.requires_grad],
                self.config.grad_clip_norm,
            )
        self.reward_optimizer.step()
        self.stats.reward_updates += 1
        self.stats.reward_loss = float(loss.detach())
        return self.stats.reward_loss

    def soft_update(self) -> None:
        tau = self.config.tau
        with torch.no_grad():
            for target, source in (
                (self.actor_target, self.actor),
                (self.q1_target, self.q1),
                (self.q2_target, self.q2),
            ):
                for target_parameter, source_parameter in zip(target.parameters(), source.parameters()):
                    target_parameter.mul_(1.0 - tau).add_(source_parameter, alpha=tau)

    # ------------------------------------------------------------- snapshots
    def reset_environment(self) -> None:
        """Start a fresh training episode with a preference from encountered objectives."""
        self._last_observation = self.env.reset()
        self._last_preference = self.sample_preference()

    def snapshot_state(self) -> dict:
        """Return everything needed to resume or fork training deterministically.

        The snapshot holds the online and target networks, all optimizers, the
        reward model with its frozen-encoder state implied by ``stage_index``,
        RNG states (including the environment reset RNG) and counters.  The
        replay buffer is intentionally not saved: ``set_stage`` always clears
        it when a new stage starts.
        """
        return {
            "format": SNAPSHOT_FORMAT,
            "config": self.config.to_dict(),
            "stage_index": self.stage_index,
            "visible_objectives": list(self.visible_objectives),
            "encountered": sorted(self.encountered),
            "visible_mask": self.visible_mask.copy(),
            "encountered_mask": self.encountered_mask.copy(),
            "stats": asdict(self.stats),
            "models": {
                "actor": self.actor.state_dict(),
                "actor_target": self.actor_target.state_dict(),
                "q1": self.q1.state_dict(),
                "q2": self.q2.state_dict(),
                "q1_target": self.q1_target.state_dict(),
                "q2_target": self.q2_target.state_dict(),
                "reward_model": self.reward_model.state_dict(),
            },
            "optimizers": {
                "actor": self.actor_optimizer.state_dict(),
                "critic": self.critic_optimizer.state_dict(),
                "reward": (
                    self.reward_optimizer.state_dict()
                    if self.reward_optimizer is not None
                    else None
                ),
            },
            "rng": {
                "exploration": copy.deepcopy(self.exploration_rng.bit_generator.state),
                "preference": copy.deepcopy(self.preference_rng.bit_generator.state),
                "replay": copy.deepcopy(self.replay_rng.bit_generator.state),
                "augment": copy.deepcopy(self.augment_rng.bit_generator.state),
                "noise_generator": self.noise_generator.get_state().clone(),
                "environment": self.env.get_rng_state(),
            },
        }

    def load_snapshot_state(self, state: dict) -> None:
        """Restore a snapshot produced by :meth:`snapshot_state`.

        The restored trainer resumes from a fresh episode drawn from the saved
        environment RNG state, so two trainers loaded from the same snapshot
        produce identical continuations.
        """
        if state.get("format") != SNAPSHOT_FORMAT:
            raise ValueError(f"Unsupported snapshot format: {state.get('format')!r}")
        if state.get("config") != self.config.to_dict():
            raise ValueError("Snapshot config does not match this trainer config")
        self.stage_index = int(state["stage_index"])
        self.visible_objectives = tuple(int(index) for index in state["visible_objectives"])
        self.encountered = {int(index) for index in state["encountered"]}
        self.visible_mask = np.asarray(state["visible_mask"], dtype=bool).copy()
        self.encountered_mask = np.asarray(state["encountered_mask"], dtype=bool).copy()
        models = state["models"]
        self.actor.load_state_dict(models["actor"])
        self.actor_target.load_state_dict(models["actor_target"])
        self.q1.load_state_dict(models["q1"])
        self.q2.load_state_dict(models["q2"])
        self.q1_target.load_state_dict(models["q1_target"])
        self.q2_target.load_state_dict(models["q2_target"])
        self.reward_model.load_state_dict(models["reward_model"])
        # Rebuild requires_grad flags and the reward optimizer for this stage
        # before restoring optimizer moments.
        self._configure_reward_optimizer()
        optimizers = state["optimizers"]
        self.actor_optimizer.load_state_dict(copy.deepcopy(optimizers["actor"]))
        self.critic_optimizer.load_state_dict(copy.deepcopy(optimizers["critic"]))
        if optimizers["reward"] is not None:
            assert self.reward_optimizer is not None
            self.reward_optimizer.load_state_dict(copy.deepcopy(optimizers["reward"]))
        stats_values = {k: v for k, v in state["stats"].items() if k in STATS_FIELDS}
        self.stats = TrainerStats(**stats_values)
        rng = state["rng"]
        self.exploration_rng.bit_generator.state = copy.deepcopy(rng["exploration"])
        self.preference_rng.bit_generator.state = copy.deepcopy(rng["preference"])
        self.replay_rng.bit_generator.state = copy.deepcopy(rng["replay"])
        self.augment_rng.bit_generator.state = copy.deepcopy(rng["augment"])
        self.noise_generator.set_state(rng["noise_generator"].clone())
        self.env.set_rng_state(rng["environment"])
        self.replay.clear()
        self._last_observation = None
        self._last_preference = None
        self.env._done = True
        for attribute in ("_episode_return", "_episode_steps"):
            if hasattr(self, attribute):
                delattr(self, attribute)

    def save_snapshot(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.snapshot_state(), target)
        return target

    @classmethod
    def from_snapshot(cls, path: str | Path, config: HopperTrainerConfig | None = None) -> "HopperTrainer":
        state = torch.load(Path(path), map_location="cpu", weights_only=False)
        loaded_config = config
        if loaded_config is None:
            loaded_config = HopperTrainerConfig(**state["config"])
        trainer = cls(loaded_config)
        trainer.load_snapshot_state(state)
        return trainer

    # ------------------------------------------------------------------ loop
    def learn(
        self,
        total_steps: int,
        stage_index: int,
        visible_objectives: Sequence[int],
        *,
        log_every: int = 1000,
        on_log: Callable[[HopperTrainer, dict], None] | None = None,
    ) -> TrainerStats:
        """Run environment steps and the matching TD3 updates.

        ``total_steps`` is the target *total* environment step count for this
        trainer, matching ``stats.env_steps``.
        """
        previous_stage = (self.stage_index, self.visible_objectives)
        self.set_stage(stage_index, visible_objectives)
        stage_changed = (self.stage_index, self.visible_objectives) != previous_stage
        if stage_changed or self._last_observation is None or self.env._done:
            self.reset_environment()
        episode_return = np.zeros(self.num_objectives, dtype=np.float64)
        episode_steps = 0
        last_logged = self.stats.env_steps

        while self.stats.env_steps < total_steps:
            observation = self._last_observation
            preference = self._last_preference
            action = self.act(observation, preference, explore=True)
            next_obs, rewards, terminated, truncated, _ = self.env.step(action)
            stored_rewards = mask_rewards(rewards, self.visible_objectives)
            self.replay.add(
                observation,
                action,
                stored_rewards,
                self.visible_mask,
                next_obs,
                terminated,  # truncation is not a terminal bootstrapping state
                preference,
            )
            for _ in range(max(0, self.config.preference_augment)):
                self.replay.add(
                    observation,
                    action,
                    stored_rewards,
                    self.visible_mask,
                    next_obs,
                    terminated,
                    self.sample_preference(rng=self.augment_rng),
                )
            self.stats.env_steps += 1
            episode_return += stored_rewards
            episode_steps += 1

            if terminated or truncated:
                self.stats.episodes += 1
                self._last_observation = self.env.reset()
                self._last_preference = self.sample_preference()
                self._episode_return = episode_return.copy()
                self._episode_steps = episode_steps
                episode_return[:] = 0.0
                episode_steps = 0
            else:
                self._last_observation = next_obs
                self._last_preference = preference

            if self.stats.env_steps > self.config.warmup_steps and len(self.replay) >= self.config.batch_size:
                self.update_critic()
                acted = self.stats.critic_updates % max(1, self.config.actor_delay) == 0
                if acted:
                    self.update_actor()
                self.update_reward_model()
                if self.config.soft_update_mode == "actor_update":
                    if acted:
                        self.soft_update()
                else:
                    self.soft_update()

            if on_log is not None and self.stats.env_steps - last_logged >= log_every:
                last_logged = self.stats.env_steps
                on_log(self, self._log_values())

        if on_log is not None:
            on_log(self, self._log_values())
        return self.stats

    def _log_values(self) -> dict:
        return {
            "env_steps": self.stats.env_steps,
            "critic_updates": self.stats.critic_updates,
            "actor_updates": self.stats.actor_updates,
            "reward_updates": self.stats.reward_updates,
            "episodes": self.stats.episodes,
            "critic_loss": self.stats.critic_loss,
            "actor_loss": self.stats.actor_loss,
            "reward_loss": self.stats.reward_loss,
            "critic_q_abs": self.stats.critic_q_abs,
            "actor_q": self.stats.actor_q,
            "episode_return": getattr(self, "_episode_return", np.zeros(self.num_objectives)),
            "replay_size": len(self.replay),
        }
