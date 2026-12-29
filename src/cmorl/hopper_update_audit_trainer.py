"""Full-state snapshots, replay checks and audited actor updates for Hopper.

The audited trainer is a subclass of the unchanged Phase 2B trainer.  Its
recording hooks only copy tensors and read explicit RNG streams; they do not
draw from the training streams.  Position snapshots contain the complete
training process so that a separate trainer can replay one actor update from
disk after training.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path
from typing import Callable, Sequence

import mujoco
import numpy as np
import torch

from .hopper_phase2b import Phase2BStats, Phase2BTrainer, Phase2BTrainerConfig
from .hopper_policy import PreferenceActor
from .hopper_update_audit import (
    REQUESTS,
    StateMemory,
    assign,
    average,
    branches,
    cosine,
    displacement,
    inner,
    losses,
    loss_gradients,
    norm,
    projected,
    task_loss,
)
from .mo_hopper_v2 import RewardV2Config

STATE_FORMAT = "cmorl-hopper-update-audit-state-v1"
_ENV_STATIC = {"model", "data", "_rng", "reward_config", "model_path"}
_STATE_SPEC = int(mujoco.mjtState.mjSTATE_INTEGRATION)


def capture_env_state(env) -> dict:
    """Serialize the MuJoCo integration state and all Python-side step state."""
    size = int(mujoco.mj_stateSize(env.model, _STATE_SPEC))
    mj_state = np.empty(size, dtype=np.float64)
    mujoco.mj_getState(env.model, env.data, mj_state, _STATE_SPEC)
    attrs = {
        key: deepcopy(value)
        for key, value in env.__dict__.items()
        if key not in _ENV_STATIC
    }
    return {"mj_state": mj_state, "attrs": attrs, "rng": env.get_rng_state()}


def restore_env_state(env, payload: dict) -> None:
    mujoco.mj_setState(
        env.model, env.data, np.asarray(payload["mj_state"], dtype=np.float64), _STATE_SPEC
    )
    env.__dict__.update(deepcopy(payload["attrs"]))
    env.set_rng_state(payload["rng"])


def capture_full_state(trainer: Phase2BTrainer) -> dict:
    """Copy every piece of training state needed for an isolated local replay."""
    replay = trainer.replay
    env = trainer.env
    return {
        "format": STATE_FORMAT,
        "trainer_config": trainer.config.to_dict(),
        "reward_config": trainer.reward_config.to_dict(),
        "models": {
            name: {key: value.detach().clone() for key, value in model.state_dict().items()}
            for name, model in (
                ("actor", trainer.actor),
                ("actor_target", trainer.actor_target),
                ("q1", trainer.q1),
                ("q2", trainer.q2),
                ("q1_target", trainer.q1_target),
                ("q2_target", trainer.q2_target),
            )
        },
        "optimizers": {
            "actor": deepcopy(trainer.actor_optimizer.state_dict()),
            "critic": deepcopy(trainer.critic_optimizer.state_dict()),
        },
        "rng": {
            "exploration": deepcopy(trainer.exploration_rng.bit_generator.state),
            "preference": deepcopy(trainer.preference_rng.bit_generator.state),
            "replay": deepcopy(trainer.replay_rng.bit_generator.state),
            "noise_generator": trainer.noise_generator.get_state().clone(),
        },
        "env": capture_env_state(env),
        "replay": {
            "capacity": int(replay.capacity),
            "size": int(replay.size),
            "position": int(replay.position),
            "added": int(replay.added),
            "obs": replay.obs.copy(),
            "action": replay.action.copy(),
            "rewards": replay.rewards.copy(),
            "visible": replay.visible.copy(),
            "next_obs": replay.next_obs.copy(),
            "done": replay.done.copy(),
            "entry_step": replay.entry_step.copy(),
        },
        "stats": asdict(trainer.stats),
        "trainer": {
            "visible_mask": trainer.visible_mask.copy(),
            "encountered_mask": trainer.encountered_mask.copy(),
            "last_observation": None if trainer._last_observation is None
            else trainer._last_observation.copy(),
            "last_preference": None if trainer._last_preference is None
            else trainer._last_preference.copy(),
            "current_task": trainer._current_task,
            "episode_index": int(trainer._episode_index),
            "behavior_task_counts": dict(trainer._behavior_task_counts),
            "metric_window": dict(trainer._metric_window),
            "metric_counts": dict(trainer._metric_counts),
            "task_window_counts": dict(trainer._task_window_counts),
            "jump_events_seen": int(trainer._jump_events_seen),
            "jump_landings_seen": int(trainer._jump_landings_seen),
            "last_actor_parameters": [
                value.detach().clone() for value in trainer._last_actor_parameters
            ],
            "last_critic_parameters": [
                value.detach().clone() for value in trainer._last_critic_parameters
            ],
        },
    }


def restore_full_state(trainer: Phase2BTrainer, payload: dict) -> None:
    """Restore a snapshot into a fresh trainer; rejects incompatible layouts."""
    if payload.get("format") != STATE_FORMAT:
        raise ValueError(f"unsupported audit state format: {payload.get('format')!r}")
    if trainer.config.to_dict() != payload["trainer_config"]:
        raise ValueError("trainer config does not match snapshot")
    if trainer.reward_config.to_dict() != payload["reward_config"]:
        raise ValueError("reward config does not match snapshot")
    for name, model in (
        ("actor", trainer.actor),
        ("actor_target", trainer.actor_target),
        ("q1", trainer.q1),
        ("q2", trainer.q2),
        ("q1_target", trainer.q1_target),
        ("q2_target", trainer.q2_target),
    ):
        model.load_state_dict(payload["models"][name], strict=True)
    trainer.actor_optimizer.load_state_dict(deepcopy(payload["optimizers"]["actor"]))
    trainer.critic_optimizer.load_state_dict(deepcopy(payload["optimizers"]["critic"]))
    trainer.exploration_rng.bit_generator.state = deepcopy(payload["rng"]["exploration"])
    trainer.preference_rng.bit_generator.state = deepcopy(payload["rng"]["preference"])
    trainer.replay_rng.bit_generator.state = deepcopy(payload["rng"]["replay"])
    trainer.noise_generator.set_state(payload["rng"]["noise_generator"].clone())
    restore_env_state(trainer.env, payload["env"])
    replay = trainer.replay
    saved_replay = payload["replay"]
    if int(saved_replay["capacity"]) != replay.capacity:
        raise ValueError("replay capacity does not match snapshot")
    replay.obs = saved_replay["obs"].copy()
    replay.action = saved_replay["action"].copy()
    replay.rewards = saved_replay["rewards"].copy()
    replay.visible = saved_replay["visible"].copy()
    replay.next_obs = saved_replay["next_obs"].copy()
    replay.done = saved_replay["done"].copy()
    replay.entry_step = saved_replay["entry_step"].copy()
    replay.size = int(saved_replay["size"])
    replay.position = int(saved_replay["position"])
    replay.added = int(saved_replay["added"])
    trainer.stats = Phase2BStats(**payload["stats"])
    saved = payload["trainer"]
    trainer.visible_mask = saved["visible_mask"].copy()
    trainer.encountered_mask = saved["encountered_mask"].copy()
    trainer._last_observation = (
        None if saved["last_observation"] is None else saved["last_observation"].copy()
    )
    trainer._last_preference = (
        None if saved["last_preference"] is None else saved["last_preference"].copy()
    )
    trainer._current_task = saved["current_task"]
    trainer._episode_index = int(saved["episode_index"])
    trainer._behavior_task_counts = dict(saved["behavior_task_counts"])
    trainer._metric_window = dict(saved["metric_window"])
    trainer._metric_counts = dict(saved["metric_counts"])
    trainer._task_window_counts = dict(saved["task_window_counts"])
    trainer._jump_events_seen = int(saved["jump_events_seen"])
    trainer._jump_landings_seen = int(saved["jump_landings_seen"])
    trainer._last_actor_parameters = [
        value.detach().clone() for value in saved["last_actor_parameters"]
    ]
    trainer._last_critic_parameters = [
        value.detach().clone() for value in saved["last_critic_parameters"]
    ]


def _max_abs_difference(left, right) -> float:
    if isinstance(left, torch.Tensor):
        if not isinstance(right, torch.Tensor) or left.shape != right.shape:
            return float("inf")
        if left.numel() == 0:
            return 0.0
        return float((left.detach().double() - right.detach().double()).abs().max())
    if isinstance(left, np.ndarray):
        if not isinstance(right, np.ndarray) or left.shape != right.shape:
            return float("inf")
        return float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64)))) if left.size else 0.0
    if isinstance(left, dict):
        if set(left) != set(right):
            return float("inf")
        return max((_max_abs_difference(left[key], right[key]) for key in left), default=0.0)
    if isinstance(left, (list, tuple)):
        if len(left) != len(right):
            return float("inf")
        return max((_max_abs_difference(a, b) for a, b in zip(left, right)), default=0.0)
    if isinstance(left, (int, float, bool, np.number)) and isinstance(
        right, (int, float, bool, np.number)
    ):
        return abs(float(left) - float(right))
    return 0.0 if left == right else float("inf")


def _save_torch_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def replay_position(folder: str | Path, twin: Phase2BTrainer) -> dict:
    """Restore one saved position into ``twin`` and replay its actor update."""
    folder = Path(folder)
    state = torch.load(folder / "state.pt", map_location="cpu", weights_only=False)
    saved_batch = torch.load(folder / "batch.pt", map_location="cpu", weights_only=False)
    expected = torch.load(folder / "expected.pt", map_location="cpu", weights_only=False)
    restore_full_state(twin, state)
    restored_env = capture_env_state(twin.env)
    env_max_diff = _max_abs_difference(restored_env["mj_state"], state["env"]["mj_state"])
    obs_equal = (
        twin._last_observation is not None
        and np.array_equal(twin._last_observation, state["trainer"]["last_observation"])
    )
    batch, preference = twin._sample_batch()
    batch_diffs = {
        "obs": _max_abs_difference(batch["obs"], saved_batch["batch"]["obs"]),
        "action": _max_abs_difference(batch["action"], saved_batch["batch"]["action"]),
        "rewards": _max_abs_difference(batch["rewards"], saved_batch["batch"]["rewards"]),
        "visible": _max_abs_difference(batch["visible"], saved_batch["batch"]["visible"]),
        "next_obs": _max_abs_difference(batch["next_obs"], saved_batch["batch"]["next_obs"]),
        "done": _max_abs_difference(batch["done"], saved_batch["batch"]["done"]),
        "age": _max_abs_difference(batch["age"], saved_batch["batch"]["age"]),
        "preference": _max_abs_difference(preference, saved_batch["preference"]),
    }
    restore_full_state(twin, state)
    twin.update_actor()
    actor_state = twin.actor.state_dict()
    param_diff = max(
        (_max_abs_difference(actor_state[key], expected["actor"][key]) for key in actor_state),
        default=0.0,
    )
    optimizer_diff = _max_abs_difference(
        twin.actor_optimizer.state_dict(), expected["actor_optimizer"]
    )
    return {
        "env_state_max_abs_diff": env_max_diff,
        "last_observation_identical": bool(obs_equal),
        "batch_max_abs_diff": batch_diffs,
        "batch_identical": bool(all(value == 0.0 for value in batch_diffs.values())),
        "replayed_actor_max_abs_diff": param_diff,
        "replayed_optimizer_max_abs_diff": optimizer_diff,
        "actor_updates_matches": bool(
            twin.stats.actor_updates == int(expected["actor_updates"])
        ),
        "actor_loss_max_abs_diff": abs(
            float(twin.stats.actor_loss) - float(expected["actor_loss"])
        ),
    }


class AuditedPhase2BTrainer(Phase2BTrainer):
    """Phase 2B trainer with read-only hooks for real actor-update diagnostics."""

    def __init__(
        self,
        config: Phase2BTrainerConfig | None = None,
        reward_config: RewardV2Config | None = None,
    ) -> None:
        super().__init__(config, reward_config)
        with torch.random.fork_rng(devices=[]):
            self._scratch_actor = PreferenceActor(
                hidden_dim=self.config.hidden_dim, layers=self.config.layers
            )
        self._memory: StateMemory | None = None
        self._audit_rng: np.random.Generator | None = None
        self._audit_from: int | None = None
        self._audit_until: int | None = None
        self._position_steps: tuple[int, ...] = ()
        self._position_dir: Path | None = None
        self._reference_count = 0
        self._verify_count = 0
        self._capture_batch = False
        self._last_sampled_batch = None
        self._last_sampled_indices: np.ndarray | None = None
        self._on_update: Callable[[dict], None] | None = None
        self.audit_rows: list[dict] = []
        self.position_metadata: dict[int, dict] = {}

    def configure_audit(
        self,
        *,
        audit_from: int,
        audit_until: int,
        position_steps: Sequence[int],
        position_dir: str | Path,
        reference_count: int,
        verify_count: int,
        memory_per_task: int,
        reference_fraction: float = 0.75,
        memory_seed_offset: int = 5000,
        sample_seed_offset: int = 6000,
        on_update: Callable[[dict], None] | None = None,
    ) -> None:
        if self.config.task != "shared" or tuple(self.tasks) != REQUESTS:
            raise ValueError("the update audit requires the shared A/B/C trainer")
        if audit_until <= audit_from or reference_count < 1 or verify_count < 1:
            raise ValueError("invalid audit window or sample counts")
        ordered = tuple(sorted({int(step) for step in position_steps}))
        if not ordered or ordered[0] <= audit_from or ordered[-1] > audit_until:
            raise ValueError("position steps must lie inside the dense audit window")
        self._memory = StateMemory(
            self.tasks,
            self.observation_dim,
            int(memory_per_task),
            int(self.config.seed) + int(memory_seed_offset),
            reference_fraction,
        )
        self._audit_rng = np.random.default_rng(int(self.config.seed) + int(sample_seed_offset))
        self._audit_from = int(audit_from)
        self._audit_until = int(audit_until)
        self._position_steps = ordered
        self._position_dir = Path(position_dir)
        self._position_dir.mkdir(parents=True, exist_ok=True)
        self._reference_count = int(reference_count)
        self._verify_count = int(verify_count)
        self._on_update = on_update

    def act(self, observation, preference, *, explore: bool = True):
        if self._memory is not None and self._current_task is not None:
            self._memory.add(
                self._current_task, observation, transfer_id=int(self.stats.env_steps)
            )
        return super().act(observation, preference, explore=explore)

    def _sample_batch(self):
        if not self._capture_batch:
            return super()._sample_batch()
        before = deepcopy(self.replay_rng.bit_generator.state)
        batch, preference = super()._sample_batch()
        after = deepcopy(self.replay_rng.bit_generator.state)
        self.replay_rng.bit_generator.state = deepcopy(before)
        indices = self.replay_rng.integers(
            0, self.replay.size, size=self.config.batch_size
        )
        self.replay_rng.bit_generator.state = after
        self._last_sampled_batch = (batch, preference)
        self._last_sampled_indices = np.asarray(indices, dtype=np.int64)
        return batch, preference

    def _actor_state_dict(self, tensors: Sequence[torch.Tensor]) -> dict:
        state = {
            key: value.detach().clone() for key, value in self.actor.state_dict().items()
        }
        names = [name for name, _ in self.actor.named_parameters()]
        if len(names) != len(tensors) or any(name not in state for name in names):
            raise ValueError("actor parameter layout does not match state_dict")
        for name, tensor in zip(names, tensors):
            if state[name].shape != tensor.shape:
                raise ValueError("actor tensor shape mismatch")
            state[name] = tensor.detach().clone()
        return state

    def _references(
        self, indices: np.ndarray, actor_pre
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict, dict]:
        assert self._memory is not None and self._audit_rng is not None
        exclude = {int(value) for value in self.replay.entry_step[indices]}
        references: dict[str, torch.Tensor] = {}
        verification: dict[str, torch.Tensor] = {}
        for task in REQUESTS:
            references[task] = self._memory.sample(
                task, self._reference_count, self._audit_rng, exclude
            )
            verification[task] = self._memory.sample_verify(
                task, self._verify_count, self._audit_rng, exclude
            )
        ref_grads: dict[str, list[torch.Tensor]] = {}
        for task, obs in references.items():
            parameters = list(actor_pre.parameters())
            ref_grads[task] = list(
                torch.autograd.grad(task_loss(self.q1, actor_pre, obs, task), parameters)
            )
        before_reference = losses(self.q1, actor_pre, references)
        after_reference = losses(self.q1, self.actor, references)
        before_verify = losses(self.q1, actor_pre, verification)
        after_verify = losses(self.q1, self.actor, verification)
        return references, verification, ref_grads, {
            "reference_loss_before": before_reference,
            "reference_loss_after": after_reference,
            "verify_loss_before": before_verify,
            "verify_loss_after": after_verify,
        }

    def _dense_row(
        self,
        before: list[torch.Tensor],
        after: list[torch.Tensor],
        shares: dict[str, list[torch.Tensor]],
        total: list[torch.Tensor],
        batch: dict[str, torch.Tensor],
        preference: torch.Tensor,
        pre_actor,
        indices: np.ndarray,
        reported_grad_norm: float | None,
        actor_loss: float,
    ) -> dict:
        masks = {
            task: (preference == self.task_preferences[task]).all(dim=-1)
            for task in REQUESTS
        }
        names = [name for name, _ in self.actor.named_parameters()]
        displacement_metrics = displacement(before, after, names)
        delta = [after_value - before_value for before_value, after_value in zip(before, after)]
        total_norm = norm(total)
        if not math.isfinite(total_norm):
            raise RuntimeError("non-finite total gradient norm")
        if not math.isfinite(displacement_metrics["all"]):
            raise RuntimeError("non-finite actor displacement")
        row: dict[str, float | int | None] = {
            "env_step": int(self.stats.env_steps),
            "actor_update": int(self.stats.actor_updates),
            "n_A": int(masks["A"].sum()),
            "n_B": int(masks["B"].sum()),
            "n_C": int(masks["C"].sum()),
            "trainer_actor_loss": float(actor_loss),
            "reported_grad_norm_preclip": (
                float(reported_grad_norm) if reported_grad_norm is not None else None
            ),
            "share_grad_norm": float(total_norm),
            "grad_clip_coefficient": (
                min(1.0, float(self.config.grad_clip_norm) / float(reported_grad_norm))
                if reported_grad_norm and reported_grad_norm > 0
                and self.config.grad_clip_norm > 0 else 1.0
            ),
            "displacement_all": displacement_metrics["all"],
            "displacement_hidden1": displacement_metrics["hidden1"],
            "displacement_hidden2": displacement_metrics["hidden2"],
            "displacement_output": displacement_metrics["output"],
        }
        for task in REQUESTS:
            row[f"share_norm_{task}"] = norm(shares[task])
            row[f"cos_total_{task}"] = cosine(total, shares[task])
        row["cos_AB"] = cosine(shares["A"], shares["B"])
        row["cos_AC"] = cosine(shares["A"], shares["C"])
        row["cos_BC"] = cosine(shares["B"], shares["C"])

        references, verification, ref_grads, reference_losses = self._references(
            indices, pre_actor
        )
        for task in REQUESTS:
            gradient = ref_grads[task]
            row[f"reference_count_{task}"] = int(references[task].shape[0])
            row[f"verify_count_{task}"] = int(verification[task].shape[0])
            row[f"reference_norm_{task}"] = norm(gradient)
            row[f"cos_total_reference_{task}"] = cosine(total, gradient)
            row[f"conflict_{task}"] = int(inner(total, gradient) < 0)
            row[f"rdotdelta_{task}"] = inner(gradient, delta)
            row[f"reference_loss_before_{task}"] = reference_losses[
                "reference_loss_before"
            ][task]
            row[f"reference_loss_after_{task}"] = reference_losses[
                "reference_loss_after"
            ][task]
            row[f"reference_delta_{task}"] = (
                reference_losses["reference_loss_after"][task]
                - reference_losses["reference_loss_before"][task]
            )
            row[f"verify_loss_before_{task}"] = reference_losses["verify_loss_before"][task]
            row[f"verify_loss_after_{task}"] = reference_losses["verify_loss_after"][task]
            row[f"verify_delta_{task}"] = (
                reference_losses["verify_loss_after"][task]
                - reference_losses["verify_loss_before"][task]
            )
        average_reference = average([ref_grads[task] for task in REQUESTS])
        row["average_reference_norm"] = norm(average_reference)
        row["conflict_average"] = int(inner(total, average_reference) < 0)
        row["rdotdelta_average"] = inner(average_reference, delta)
        _, ratio = projected(average_reference, total)
        row["gradient_projection_ratio_average"] = ratio
        return row

    def _save_position_before(self, step: int, payload: dict) -> None:
        if self._position_dir is None:
            raise ValueError("position directory is not configured")
        folder = self._position_dir / f"step_{step:07d}"
        if folder.exists():
            raise FileExistsError(f"position snapshot already exists: {folder}")
        folder.mkdir(parents=True)
        _save_torch_atomic(folder / "state.pt", payload)

    def _save_position_after(
        self,
        step: int,
        before: list[torch.Tensor],
        after: list[torch.Tensor],
        pre_optimizer: dict,
        shares: dict[str, list[torch.Tensor]],
        total: list[torch.Tensor],
        batch: dict[str, torch.Tensor],
        preference: torch.Tensor,
        indices: np.ndarray,
        actor_loss: float,
    ) -> None:
        assert self._position_dir is not None
        folder = self._position_dir / f"step_{step:07d}"
        length = norm([a - b for a, b in zip(after, before)])
        candidate_tensors, factors = branches(
            self._scratch_actor,
            before,
            after,
            shares,
            total,
            pre_optimizer,
            self.config.grad_clip_norm,
        )
        candidate_states = {
            name: None if tensors is None else self._actor_state_dict(tensors)
            for name, tensors in candidate_tensors.items()
        }
        _save_torch_atomic(
            folder / "candidates.pt",
            {
                "env_step": step,
                "actor_update": int(self.stats.actor_updates),
                "displacement_length": length,
                "factors": factors,
                "candidates": candidate_states,
                "batch_request_counts": {
                    task: int((preference == self.task_preferences[task]).all(dim=-1).sum())
                    for task in REQUESTS
                },
            },
        )
        _save_torch_atomic(
            folder / "batch.pt",
            {
                "batch": {key: value.detach().clone() for key, value in batch.items()},
                "preference": preference.detach().clone(),
                "replay_indices": torch.as_tensor(indices, dtype=torch.long),
                "transfer_ids": torch.as_tensor(
                    self.replay.entry_step[indices], dtype=torch.long
                ),
            },
        )
        _save_torch_atomic(
            folder / "expected.pt",
            {
                "env_step": step,
                "actor_updates": int(self.stats.actor_updates),
                "actor": self._actor_state_dict(after),
                "actor_optimizer": deepcopy(self.actor_optimizer.state_dict()),
                "actor_loss": float(actor_loss),
            },
        )
        metadata = {
            "env_step": int(step),
            "actor_update": int(self.stats.actor_updates),
            "displacement_length": float(length),
            "factors": {key: float(value) for key, value in factors.items()},
            "candidates": {
                name: state is not None for name, state in candidate_states.items()
            },
            "batch_request_counts": {
                task: int((preference == self.task_preferences[task]).all(dim=-1).sum())
                for task in REQUESTS
            },
            "position_directory": str(folder),
        }
        temporary = folder / ".metadata.json.tmp"
        temporary.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(folder / "metadata.json")
        self.position_metadata[int(step)] = metadata

    def update_actor(self) -> float:
        step = int(self.stats.env_steps)
        if (
            self._memory is None
            or self._audit_rng is None
            or self._audit_from is None
            or self._audit_until is None
            or step <= self._audit_from
            or step > self._audit_until
        ):
            return super().update_actor()
        is_position = step in self._position_steps
        before = [parameter.detach().clone() for parameter in self.actor.parameters()]
        pre_optimizer = deepcopy(self.actor_optimizer.state_dict())
        metric_sum_before = self._metric_window.get("actor_grad_norm", 0.0)
        metric_count_before = self._metric_counts.get("actor_grad_norm", 0)
        if is_position:
            self._save_position_before(step, capture_full_state(self))
        self._capture_batch = True
        try:
            actor_loss = super().update_actor()
        finally:
            self._capture_batch = False
        if self._last_sampled_batch is None or self._last_sampled_indices is None:
            raise RuntimeError("audited actor update did not capture its batch")
        batch, preference = self._last_sampled_batch
        indices = self._last_sampled_indices
        after = [parameter.detach().clone() for parameter in self.actor.parameters()]
        metric_sum = self._metric_window.get("actor_grad_norm", 0.0) - metric_sum_before
        metric_count = self._metric_counts.get("actor_grad_norm", 0) - metric_count_before
        reported_grad_norm = float(metric_sum) if metric_count == 1 else None
        assign(self._scratch_actor, before)
        shares, total = loss_gradients(
            self._scratch_actor, self.q1, batch["obs"], preference
        )
        row = self._dense_row(
            before,
            after,
            shares,
            total,
            batch,
            preference,
            self._scratch_actor,
            indices,
            reported_grad_norm,
            actor_loss,
        )
        self.audit_rows.append(row)
        if self._on_update is not None:
            self._on_update(row)
        if is_position:
            self._save_position_after(
                step,
                before,
                after,
                pre_optimizer,
                shares,
                total,
                batch,
                preference,
                indices,
                actor_loss,
            )
        return actor_loss
