#!/usr/bin/env python3
"""SPEC-026 Phase 0A: isolated offline critic refit and action-ranking check.

Reads the trusted D3 history snapshots in read-only mode.  A fixed panel is
built from the first action of three candidates (current preference action,
old ``forward_energy`` action, zero action), each continued with the requested
preference policy.  Critic targets are the realised discounted vector returns
of those trajectories, so ``Q(s, a, w)`` has the same continuation semantics
as the action-ranking evaluation.

Evaluation uses independent initial seeds 9300--9319: 9300--9309 build the
fit panel and 9310--9319 are held out.  Q1/Q2 are refitted on deep copies
only; source snapshots, optimizers and replay are never written.  Two explicit
fork conditions are compared: retain the saved critic Adam state, or reset it.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from cmorl.hopper_trainer import HopperTrainer, resolve_stage
from cmorl.mo_hopper import MOHopperEnv, DEFAULT_MODEL, OBJECTIVES, preference_vector

OLD = "forward_energy"
PAIRS = ("energy_low", "low_forward")
FIT_SEEDS = tuple(range(9300, 9310))
EVAL_SEEDS = tuple(range(9310, 9320))
SNAPSHOT_FILES = {
    "H2": "snapshots/stage_2_energy_low.pt",
    "H3": "snapshots/stage_3_low_forward.pt",
}
EPS = 1e-6


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)


def verify_source(run: Path) -> tuple[dict, dict]:
    manifest = run / "manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if payload["status"] != "completed":
        raise ValueError(f"incomplete source run: {run}")
    hashes = {row["path"]: row["sha256"] for row in payload["artifacts"]}
    selected = {}
    for name, relative in SNAPSHOT_FILES.items():
        if relative not in hashes:
            raise ValueError(f"unexpected snapshot path: {relative}")
        if digest(run / relative) != hashes[relative]:
            raise ValueError(f"checksum mismatch: {run / relative}")
        selected[name] = hashes[relative]
    for name in ("config.resolved.toml", "summary.json"):
        if digest(run / name) != hashes[name]:
            raise ValueError(f"checksum mismatch: {run / name}")
    return selected, {"manifest": digest(manifest), "snapshot_sha256": selected}


def forced_trajectory(trainer: HopperTrainer, seed: int, preference: np.ndarray,
                      first_action: np.ndarray) -> dict:
    """Run one greedy rollout with a forced first action, then the preference policy."""
    env = MOHopperEnv(seed=seed)
    try:
        obs = env.reset()
        start = obs.copy()
        states, actions, rewards = [], [], []
        initial = None
        while True:
            if initial is None:
                action = np.asarray(first_action, dtype=np.float32)
                initial = action.copy()
            else:
                action = trainer.act(obs, preference, explore=False)
            if not (np.all(action >= env.action_low) and np.all(action <= env.action_high)):
                raise ValueError("invalid action")
            states.append(obs.copy())
            actions.append(action.copy())
            obs, reward, terminated, truncated, _ = env.step(action)
            rewards.append(np.asarray(reward, dtype=np.float32))
            if terminated or truncated:
                break
    finally:
        env.close()
    rewards_array = np.stack(rewards)
    states_array = np.stack(states).astype(np.float32)
    actions_array = np.stack(actions).astype(np.float32)
    returns = np.empty_like(rewards_array, dtype=np.float64)
    running = np.zeros(rewards_array.shape[1], dtype=np.float64)
    for index in range(len(rewards_array) - 1, -1, -1):
        running = rewards_array[index].astype(np.float64) + trainer.config.gamma * running
        returns[index] = running
    return {
        "reset_seed": seed,
        "initial_state": start,
        "initial_action": initial,
        "states": states_array,
        "actions": actions_array,
        "rewards": rewards_array,
        "returns": returns,
        "length": len(rewards_array),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "start_return": returns[0],
        "last_state": states_array[-1],
        "last_action": actions_array[-1],
        "last_reward": rewards_array[-1].astype(np.float64),
    }


def candidates(trainer: HopperTrainer, seed: int, preference: np.ndarray,
               old_preference: np.ndarray) -> dict[str, dict]:
    env = MOHopperEnv(seed=seed)
    try:
        start = env.reset()
    finally:
        env.close()
    direct = trainer.act(start, preference, explore=False)
    old = trainer.act(start, old_preference, explore=False)
    zero = np.zeros_like(direct)
    toward = direct + 0.01 * (old - direct)
    return {
        "direct": forced_trajectory(trainer, seed, preference, direct),
        "old": forced_trajectory(trainer, seed, preference, old),
        "zero": forced_trajectory(trainer, seed, preference, zero),
        "toward_old_1pct": forced_trajectory(trainer, seed, preference, toward),
    }


@torch.no_grad()
def predict(models, states: np.ndarray, actions: np.ndarray,
            preference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    states_t = torch.as_tensor(states, dtype=torch.float32)
    actions_t = torch.as_tensor(actions, dtype=torch.float32)
    pref_t = torch.as_tensor(preference, dtype=torch.float32).expand(len(states), -1)
    return tuple(model(states_t, actions_t, pref_t).numpy().astype(float) for model in models)


def action_value_rows(stage: str, pair: str, split: str, condition: str, seeds,
                      preference: np.ndarray, infos: dict, models) -> list[dict]:
    rows = []
    for seed in seeds:
        for name in ("direct", "old", "zero"):
            trajectory = infos[seed][name]
            q1, q2 = predict(models, trajectory["initial_state"][None],
                              trajectory["initial_action"][None], preference)
            realized = float(trajectory["start_return"] @ preference)
            rows.append({
                "stage": stage, "pair": pair, "split": split, "condition": condition,
                "reset_seed": seed, "candidate": name,
                "length": trajectory["length"],
                "terminated": trajectory["terminated"],
                "truncated": trajectory["truncated"],
                "realized_w": realized,
                "q1_w": float(q1[0] @ preference),
                "q2_w": float(q2[0] @ preference),
                "q1_w_error": float(q1[0] @ preference) - realized,
                "q2_w_error": float(q2[0] @ preference) - realized,
                **{f"g_{obj}": float(trajectory["start_return"][index])
                   for index, obj in enumerate(OBJECTIVES)},
                **{f"q1_{obj}": float(q1[0, index]) for index, obj in enumerate(OBJECTIVES)},
                **{f"q2_{obj}": float(q2[0, index]) for index, obj in enumerate(OBJECTIVES)},
            })
    return rows


def rank_pair_rows(stage: str, pair: str, split: str, condition: str, seeds,
                   preference: np.ndarray, infos: dict, models) -> list[dict]:
    rows = []
    for seed in seeds:
        group = []
        for name in ("direct", "old", "zero"):
            trajectory = infos[seed][name]
            q1, q2 = predict(models, trajectory["initial_state"][None],
                              trajectory["initial_action"][None], preference)
            realized = float(trajectory["start_return"] @ preference)
            group.append({
                "candidate": name,
                "truncated": trajectory["truncated"],
                "realized_w": realized,
                "q1_w": float(q1[0] @ preference),
                "q2_w": float(q2[0] @ preference),
            })
        for left, right in combinations(group, 2):
            real = left["realized_w"] - right["realized_w"]
            row = {
                "stage": stage, "pair": pair, "split": split, "condition": condition,
                "reset_seed": seed, "left": left["candidate"], "right": right["candidate"],
                "horizon": "timeout" if (left["truncated"] or right["truncated"]) else "terminal",
                "delta_g": real,
            }
            for critic in ("q1", "q2"):
                diff = left[critic + "_w"] - right[critic + "_w"]
                row["delta_" + critic] = diff
                row[critic + "_correct"] = (
                    None if min(abs(diff), abs(real)) <= EPS else int(diff * real > 0)
                )
            rows.append(row)
    return rows


def terminal_calibration_rows(stage: str, pair: str, split: str, condition: str, seeds,
                              preference: np.ndarray, infos: dict, models) -> list[dict]:
    rows = []
    for seed in seeds:
        for name in ("direct", "old", "zero"):
            trajectory = infos[seed][name]
            if not trajectory["terminated"] or trajectory["truncated"]:
                continue
            q1, q2 = predict(models, trajectory["last_state"][None],
                              trajectory["last_action"][None], preference)
            for index, objective in enumerate(OBJECTIVES):
                rows.append({
                    "stage": stage, "pair": pair, "split": split, "condition": condition,
                    "reset_seed": seed, "candidate": name, "objective": objective,
                    "reward": float(trajectory["last_reward"][index]),
                    "q1": float(q1[0, index]), "q2": float(q2[0, index]),
                    "q1_error": float(q1[0, index] - trajectory["last_reward"][index]),
                    "q2_error": float(q2[0, index] - trajectory["last_reward"][index]),
                })
    return rows


def local_slope_rows(stage: str, pair: str, split: str, condition: str, seeds,
                     preference: np.ndarray, infos: dict, models) -> list[dict]:
    rows = []
    for seed in seeds:
        direct = infos[seed]["direct"]
        toward = infos[seed]["toward_old_1pct"]
        real = float((toward["start_return"] - direct["start_return"]) @ preference)
        q1_d, q2_d = predict(models, direct["initial_state"][None],
                              direct["initial_action"][None], preference)
        q1_t, q2_t = predict(models, toward["initial_state"][None],
                              toward["initial_action"][None], preference)
        for critic, left, right in (("q1", q1_d, q1_t), ("q2", q2_d, q2_t)):
            diff = float((right[0] - left[0]) @ preference)
            correct = None if min(abs(diff), abs(real)) <= EPS else int(diff * real > 0)
            rows.append({
                "stage": stage, "pair": pair, "split": split, "condition": condition,
                "reset_seed": seed, "critic": critic, "delta_g": real,
                "delta_" + critic: diff, critic + "_correct": correct,
            })
    return rows


def fit_critic(trainer: HopperTrainer, mode: str, states: np.ndarray, actions: np.ndarray,
               preferences: np.ndarray, targets: np.ndarray, encountered: np.ndarray,
               *, updates: int, batch_size: int, seed: int) -> tuple[tuple, dict]:
    q1 = copy.deepcopy(trainer.q1)
    q2 = copy.deepcopy(trainer.q2)
    lr = trainer.config.critic_lr
    optimizer = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=lr)
    if mode == "retain":
        optimizer.load_state_dict(copy.deepcopy(trainer.critic_optimizer.state_dict()))
    elif mode != "reset":
        raise ValueError(mode)
    states_t = torch.as_tensor(states, dtype=torch.float32)
    actions_t = torch.as_tensor(actions, dtype=torch.float32)
    prefs_t = torch.as_tensor(preferences, dtype=torch.float32)
    targets_t = torch.as_tensor(targets, dtype=torch.float32)
    masks = torch.as_tensor(encountered, dtype=torch.float32).unsqueeze(0).expand_as(targets_t)
    generator = torch.Generator().manual_seed(seed)

    def loss_batch(indices=None):
        if indices is None:
            obs, act, pref, target, mask = states_t, actions_t, prefs_t, targets_t, masks
        else:
            obs, act, pref, target, mask = (
                states_t[indices], actions_t[indices], prefs_t[indices],
                targets_t[indices], masks[indices],
            )
        q1_pred = q1(obs, act, pref)
        q2_pred = q2(obs, act, pref)
        normaliser = mask.sum().clamp_min(1.0)
        return (
            ((q1_pred - target).square() * mask).sum() / normaliser
            + ((q2_pred - target).square() * mask).sum() / normaliser
        )

    with torch.no_grad():
        initial_loss = float(loss_batch().item())
    for _ in range(updates):
        indices = torch.randint(len(states_t), (batch_size,), generator=generator)
        loss = loss_batch(indices)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if trainer.config.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(list(q1.parameters()) + list(q2.parameters()),
                                           trainer.config.grad_clip_norm)
        optimizer.step()
    with torch.no_grad():
        final_loss = float(loss_batch().item())
    if not np.isfinite(initial_loss) or not np.isfinite(final_loss):
        raise ValueError("non-finite fit loss")
    return (q1, q2), {
        "updates": updates,
        "batch_size": batch_size,
        "fit_rows": len(states_t),
        "fit_mse_initial": initial_loss,
        "fit_mse_final": final_loss,
        "optimizer_state_entries": len(optimizer.state_dict()["state"]),
        "lr": lr,
    }


def rank_summary(rows: list[dict], critic: str, horizon: str, stage: str, pair: str,
                 condition: str, split: str) -> dict:
    selected = [row for row in rows
                if row["horizon"] == horizon
                and row["stage"] == stage and row["pair"] == pair
                and row["condition"] == condition and row["split"] == split]
    by_seed = {}
    ties = 0
    for row in selected:
        correct = row[critic + "_correct"]
        if correct is None:
            ties += 1
        else:
            by_seed.setdefault(row["reset_seed"], []).append(correct)
    return {
        "rank_seeds": len(by_seed), "rank_ties": ties,
        "rank_comparable": sum(map(len, by_seed.values())),
        "rank_correct": sum(map(sum, by_seed.values())),
        "rank_agreement": mean(mean(x) for x in by_seed.values()) if by_seed else None,
    }


def terminal_summary(rows: list[dict], critic: str, stage: str, pair: str,
                     condition: str, split: str) -> dict:
    active = {OBJECTIVES[index] for index in resolve_stage(pair)}
    selected = [row for row in rows
                if row["stage"] == stage and row["pair"] == pair
                and row["condition"] == condition and row["split"] == split
                and row["objective"] in active]
    if not selected:
        return {"terminal_rows": 0, "terminal_mae": None,
                "terminal_q_abs_mean": None, "terminal_reward_abs_mean": None,
                "terminal_bias": None}
    errors = [abs(row[critic + "_error"]) for row in selected]
    values = [row[critic] for row in selected]
    rewards = [row["reward"] for row in selected]
    return {
        "terminal_rows": len(selected),
        "terminal_mae": mean(errors),
        "terminal_q_abs_mean": mean(abs(value) for value in values),
        "terminal_reward_abs_mean": mean(abs(value) for value in rewards),
        "terminal_bias": mean(values) - mean(rewards),
    }


def slope_summary(rows: list[dict], critic: str, stage: str, pair: str,
                  condition: str, split: str) -> dict:
    selected = [row for row in rows
                if row["critic"] == critic and row["stage"] == stage and row["pair"] == pair
                and row["condition"] == condition and row["split"] == split]
    by_seed = {}
    ties = 0
    for row in selected:
        correct = row[critic + "_correct"]
        if correct is None:
            ties += 1
        else:
            by_seed.setdefault(row["reset_seed"], []).append(correct)
    return {
        "slope_seeds": len(by_seed), "slope_ties": ties,
        "slope_comparable": sum(map(len, by_seed.values())),
        "slope_correct": sum(map(sum, by_seed.values())),
        "slope_agreement": mean(mean(x) for x in by_seed.values()) if by_seed else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.history.resolve()):
        parser.error("output must be independent of the source history")
    if args.updates < 1 or args.batch_size < 1:
        parser.error("updates and batch-size must be positive")
    torch.set_num_threads(1)
    started = perf_counter()
    args.out.mkdir(parents=True, exist_ok=False)
    _, source_audit = verify_source(args.history)
    old_pref = preference_vector(resolve_stage(OLD))

    action_rows, rank_rows, terminal_rows_all, slope_rows_all, summary_rows = [], [], [], [], []
    fit_audits, panel_hashes, fit_row_counts = [], {}, {}
    for stage, relative in SNAPSHOT_FILES.items():
        trainer = HopperTrainer.from_snapshot(args.history / relative)
        if trainer.stage_index != (1 if stage == "H2" else 2):
            raise ValueError(f"unexpected stage for {stage}")
        if trainer.encountered != {0, 3, 4}:
            raise ValueError(f"unexpected encountered set for {stage}: {trainer.encountered}")
        encountered = np.zeros(trainer.num_objectives, dtype=bool)
        encountered[sorted(trainer.encountered)] = True
        for pair in PAIRS:
            preference = preference_vector(resolve_stage(pair))
            fit_infos = {seed: candidates(trainer, seed, preference, old_pref)
                         for seed in FIT_SEEDS}
            eval_infos = {seed: candidates(trainer, seed, preference, old_pref)
                          for seed in EVAL_SEEDS}
            states, actions, prefs, targets = [], [], [], []
            for info in fit_infos.values():
                for name in ("direct", "old", "zero"):
                    trajectory = info[name]
                    states.append(trajectory["states"])
                    actions.append(trajectory["actions"])
                    prefs.append(np.repeat(preference[None, :], trajectory["length"], axis=0))
                    targets.append(trajectory["returns"])
            states = np.concatenate(states)
            actions = np.concatenate(actions)
            prefs = np.concatenate(prefs)
            targets = np.concatenate(targets)
            panel_hash = hashlib.sha256(
                b"".join(part.numpy().tobytes() for part in
                         (torch.from_numpy(states), torch.from_numpy(actions),
                          torch.from_numpy(prefs), torch.from_numpy(targets)))
            ).hexdigest()
            panel_hashes[f"{stage}:{pair}"] = panel_hash
            fit_row_counts[f"{stage}:{pair}"] = len(states)
            conditions = {"before": (trainer.q1, trainer.q2)}
            condition_meta = {
                "before": {
                    "updates": 0, "batch_size": args.batch_size,
                    "fit_rows": len(states), "fit_mse_initial": None,
                    "fit_mse_final": None, "optimizer_state_entries": None,
                    "lr": trainer.config.critic_lr,
                }
            }
            fit_seed = 1600 + (0 if stage == "H2" else 100) + PAIRS.index(pair)
            for mode in ("retain", "reset"):
                models, meta = fit_critic(
                    trainer, mode, states, actions, prefs, targets, encountered,
                    updates=args.updates, batch_size=args.batch_size, seed=fit_seed,
                )
                conditions[mode] = models
                condition_meta[mode] = meta
                fit_audits.append({"stage": stage, "pair": pair, "condition": mode,
                                   "panel_sha256": panel_hash, **meta})
            for condition, models in conditions.items():
                for split, seeds, infos in (
                    ("fit_panel", FIT_SEEDS, fit_infos),
                    ("heldout", EVAL_SEEDS, eval_infos),
                ):
                    action_rows.extend(action_value_rows(
                        stage, pair, split, condition, seeds, preference, infos, models
                    ))
                    rank_rows.extend(rank_pair_rows(
                        stage, pair, split, condition, seeds, preference, infos, models
                    ))
                    terminal_rows_all.extend(terminal_calibration_rows(
                        stage, pair, split, condition, seeds, preference, infos, models
                    ))
                    slope_rows_all.extend(local_slope_rows(
                        stage, pair, split, condition, seeds, preference, infos, models
                    ))
            for condition in conditions:
                meta = condition_meta[condition]
                for split in ("fit_panel", "heldout"):
                    for critic in ("q1", "q2"):
                        row = {
                            "stage": stage, "pair": pair, "condition": condition,
                            "split": split, "critic": critic,
                            "updates": meta["updates"], "lr": meta["lr"],
                            "fit_rows": meta["fit_rows"],
                            "fit_mse_initial": meta["fit_mse_initial"],
                            "fit_mse_final": meta["fit_mse_final"],
                            "optimizer_state_entries": meta["optimizer_state_entries"],
                        }
                        row.update(rank_summary(rank_rows, critic, "terminal",
                                                stage, pair, condition, split))
                        row.update({f"timeout_{key}": value for key, value in
                                    rank_summary(rank_rows, critic, "timeout",
                                                 stage, pair, condition, split).items()})
                        row.update(terminal_summary(terminal_rows_all, critic, stage, pair,
                                                     condition, split))
                        row.update(slope_summary(slope_rows_all, critic, stage, pair,
                                                 condition, split))
                        summary_rows.append(row)
        del trainer
    write_csv(args.out / "actions.csv", action_rows)
    write_csv(args.out / "rank-pairs.csv", rank_rows)
    write_csv(args.out / "terminal.csv", terminal_rows_all)
    write_csv(args.out / "local-slope.csv", slope_rows_all)
    write_csv(args.out / "summary.csv", summary_rows)
    audit = {
        "source": str(args.history),
        **source_audit,
        "script": digest(Path(__file__)),
        "xml": digest(DEFAULT_MODEL),
        "old_preference": OLD,
        "pairs": list(PAIRS),
        "fit_seeds": list(FIT_SEEDS),
        "eval_seeds": list(EVAL_SEEDS),
        "updates": args.updates,
        "batch_size": args.batch_size,
        "loss": "mse_over_encountered_objectives",
        "fit_rows": fit_row_counts,
        "panel_sha256": panel_hashes,
        "fit_conditions": fit_audits,
        "seconds": perf_counter() - started,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(summary_rows), "seconds": audit["seconds"]}, indent=2))


if __name__ == "__main__":
    main()
