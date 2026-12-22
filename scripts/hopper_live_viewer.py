#!/usr/bin/env python3
"""Live MuJoCo viewer for MO-Hopper.

The viewer can follow a running trainer through a live checkpoint
``<run-dir>/live/actor.pt`` written by ``cmorl.hopper_policy.save_live_actor``.
When the file is missing or changes, the viewer falls back to a scripted
policy or reloads the latest actor automatically.

Run it on macOS with MuJoCo's ``mjpython`` launcher::

    .venv/bin/mjpython scripts/hopper_live_viewer.py --run-dir runs/<run>
    .venv/bin/mjpython scripts/hopper_live_viewer.py            # scripted policy

In the window drag to rotate, scroll to zoom, Esc closes.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cmorl.hopper_policy import load_live_actor  # noqa: E402
from cmorl.mo_hopper import (  # noqa: E402
    CORE3_STAGES,
    OBJECTIVES,
    MOHopperEnv,
    preference_vector,
)


def _scripted_action(env, rng, t, policy):
    if policy == "random":
        return rng.uniform(env.action_low, env.action_high).astype(np.float32)
    if policy == "zero":
        return np.zeros(env.action_dim, dtype=np.float32)
    # sin: the same hand-made gait used by scripts/mujoco_preview.py
    phases = np.array([0.0, np.pi, 0.0])
    return (0.6 * np.sin(2.0 * np.pi * 1.4 * t + phases)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, default=None,
                        help="run directory whose live/actor.pt should be followed")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="explicit actor checkpoint (overrides --run-dir)")
    parser.add_argument("--stage", type=int, default=0,
                        help="index into CORE3_STAGES for the default preference")
    parser.add_argument("--preference", default=None,
                        help="comma separated five numbers, e.g. 0.5,0,0,0.5,0")
    parser.add_argument("--policy", choices=["auto", "sin", "random", "zero"], default="auto",
                        help="scripted policy used when no checkpoint is loaded")
    parser.add_argument("--seconds", type=float, default=0.0,
                        help="simulated seconds; 0 runs until the window is closed")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reload-seconds", type=float, default=1.0)
    args = parser.parse_args()

    import mujoco
    import mujoco.viewer

    env = MOHopperEnv(seed=args.seed)
    rng = np.random.default_rng(args.seed)

    checkpoint = args.checkpoint
    if checkpoint is None and args.run_dir is not None:
        checkpoint = args.run_dir / "live" / "actor.pt"

    if args.preference is not None:
        preference = np.array([float(v) for v in args.preference.split(",")], dtype=np.float32)
        if preference.shape != (5,):
            parser.error("--preference needs five comma separated numbers")
    else:
        preference = preference_vector(CORE3_STAGES[args.stage])

    obs = env.reset()
    actor = None
    actor_mtime = None
    actor_step = None
    last_reload = 0.0
    last_report = 0.0
    episode_rewards = np.zeros(env.num_objectives, dtype=np.float64)
    episode_steps = 0
    episodes = 0
    total_steps = 0
    t_sim = 0.0
    start = time.time()

    def try_reload(now: float) -> None:
        nonlocal actor, actor_mtime, actor_step, last_reload
        if checkpoint is None or now - last_reload < args.reload_seconds:
            return
        last_reload = now
        try:
            mtime = checkpoint.stat().st_mtime
        except FileNotFoundError:
            return
        if mtime == actor_mtime:
            return
        try:
            new_actor, payload = load_live_actor(checkpoint)
        except Exception as error:  # a trainer may be mid-write; retry later
            print(f"[viewer] could not load {checkpoint}: {error}")
            return
        actor = new_actor
        actor_mtime = mtime
        actor_step = payload.get("step")
        print(f"[viewer] loaded actor from {checkpoint} (step={actor_step})")

    print(f"opening MuJoCo viewer for MO-Hopper; checkpoint={checkpoint}")
    try:
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            while viewer.is_running():
                now = time.time()
                if args.seconds > 0 and now - start >= args.seconds:
                    break
                try_reload(now)

                if actor is not None:
                    with torch.no_grad():
                        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                        pref_t = torch.as_tensor(preference, dtype=torch.float32).unsqueeze(0)
                        action = actor(obs_t, pref_t).squeeze(0).numpy()
                else:
                    action = _scripted_action(env, rng, t_sim, "sin" if args.policy == "auto" else args.policy)

                obs, rewards, terminated, truncated, _ = env.step(action)
                episode_rewards += rewards
                episode_steps += 1
                total_steps += 1
                t_sim += env.dt
                viewer.sync()

                if terminated or truncated:
                    episodes += 1
                    if now - last_report >= 2.0:
                        summary = " ".join(
                            f"{name}={value:+.2f}" for name, value in zip(OBJECTIVES, episode_rewards)
                        )
                        print(f"[viewer] episode {episodes} steps={episode_steps} {summary}")
                        last_report = now
                    obs = env.reset()
                    episode_rewards[:] = 0.0
                    episode_steps = 0

                # roughly real time
                lag = total_steps * env.dt - (time.time() - start)
                if lag > 0:
                    time.sleep(min(lag, 0.01))
    except RuntimeError as error:
        if "mjpython" in str(error):
            print("launch_passive requires mjpython on macOS: run with .venv/bin/mjpython")
            raise SystemExit(1) from error
        raise
    print(f"viewer closed after {total_steps} steps ({total_steps * env.dt:.1f}s of sim time)")


if __name__ == "__main__":
    main()
