#!/usr/bin/env python3
"""Preview the CORE3 MuJoCo environments (MO-Ant and MO-Hopper).

Two modes are supported:

* ``render`` (default): render an offscreen GIF or PNG with ``mujoco.Renderer``.
  This works under the normal ``uv run --locked python`` interpreter.
* ``viewer``: open MuJoCo's interactive viewer so the robot can be inspected
  with the mouse.  On macOS the passive viewer must be started with
  ``mujoco``'s ``mjpython`` launcher (``.venv/bin/mjpython``).

The models come from the frozen CORE3 snapshot
``17473bc2b31eebdc7ae1a1c709597c0ad23f3859`` and were saved under the ignored
``runs/assets`` directory.  ``hopper_converted.xml`` is the CORE3
``hopper.xml`` re-saved with MuJoCo 2.3.3 because modern MuJoCo no longer
accepts ``coordinate="global"``.

Examples
--------
Render the Ant preview::

    uv run --locked python scripts/mujoco_preview.py --task ant \
        --mode render --output runs/mujoco-preview-20261221/ant.gif

Open an interactive Ant window::

    .venv/bin/mjpython scripts/mujoco_preview.py --task ant --mode viewer
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "runs" / "assets" / "core3-mujoco-17473bc2-20261221"

TASKS = {
    "ant": {
        "model": ASSET_DIR / "ant.xml",
        "frame_skip": 5,
        "clip": (-1.0, 1.0),
    },
    "hopper": {
        "model": ASSET_DIR / "hopper_converted.xml",
        "frame_skip": 5,
        "clip": None,  # [2, 2, 4] per actuated hinge, applied per joint below
    },
}


def _clip_action(task: str, action: np.ndarray) -> np.ndarray:
    if task == "ant":
        return np.clip(action, -1.0, 1.0)
    if task == "hopper":
        # CORE3 HopperEnv clips to [-2, -2, -4] .. [2, 2, 4].
        return np.clip(action, [-2.0, -2.0, -4.0], [2.0, 2.0, 4.0])
    raise ValueError(f"unknown task: {task}")


def _action(rng: np.random.Generator, task: str, t: float, policy: str) -> np.ndarray:
    size = 8 if task == "ant" else 3
    if policy == "zero":
        return np.zeros(size, dtype=np.float32)
    if policy == "random":
        return rng.uniform(-1.0, 1.0, size=size).astype(np.float32)
    if policy == "sin":
        # A simple periodic gait; leg pairs get opposite phases so the robot
        # steps instead of freezing in one pose.
        freq = 1.4
        base = 2.0 * math.pi * freq * t
        if task == "ant":
            phases = np.array([0.0, math.pi, math.pi, 0.0, 0.0, math.pi, math.pi, 0.0])
            return (0.6 * np.sin(base + phases)).astype(np.float32)
        phases = np.array([0.0, math.pi, 0.0])
        return (0.6 * np.sin(base + phases)).astype(np.float32)
    raise ValueError(f"unknown policy: {policy}")


def _render(task: str, output: Path, seconds: float, fps: int, policy: str, seed: int,
            width: int, height: int, camera: str | None) -> None:
    import imageio.v3 as iio  # noqa: F401  (import check only; PIL is used below)
    import mujoco
    from PIL import Image

    spec = TASKS[task]
    model = mujoco.MjModel.from_xml_path(str(spec["model"]))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)

    if camera is not None:
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if cam_id < 0:
            raise ValueError(f"camera not found: {camera}")
    else:
        cam_id = -1

    renderer = mujoco.Renderer(model, height=height, width=width)
    renderer.update_scene(data, camera=cam_id)

    dt = model.opt.timestep * spec["frame_skip"]
    frames = []
    total_steps = int(round(seconds / dt))
    for step in range(total_steps):
        data.ctrl[:] = _clip_action(task, _action(rng, task, step * dt, policy))
        mujoco.mj_step(model, data, spec["frame_skip"])
        if not np.isfinite(data.qpos).all():
            data = mujoco.MjData(model)
        if step % max(1, int(round(1.0 / (fps * dt)))) == 0:
            renderer.update_scene(data, camera=cam_id)
            frames.append(Image.fromarray(renderer.render()))
    renderer.close()

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".png":
        frames[-1].save(output)
    else:
        frames[0].save(output, save_all=True, append_images=frames[1:],
                       duration=1000 // fps, loop=0, optimize=True)
    torso = data.subtree_com[model.body("torso").id]
    print(f"{task}: {len(frames)} frames / {seconds:.1f}s -> {output}")
    print(f"final torso position x={torso[0]:.3f} y={torso[1]:.3f} z={torso[2]:.3f}")


def _viewer(task: str, seconds: float, policy: str, seed: int) -> None:
    import mujoco
    import mujoco.viewer

    spec = TASKS[task]
    model = mujoco.MjModel.from_xml_path(str(spec["model"]))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    dt = model.opt.timestep * spec["frame_skip"]

    print(f"opening MuJoCo viewer: {task} ({spec['model'].name}), policy={policy}")
    print("drag with the mouse to rotate, scroll to zoom, Esc closes")
    start = time.time()
    steps = 0
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            elapsed = time.time() - start
            if seconds > 0 and elapsed >= seconds:
                break
            data.ctrl[:] = _clip_action(task, _action(rng, task, steps * dt, policy))
            mujoco.mj_step(model, data, spec["frame_skip"])
            steps += 1
            viewer.sync()
            # keep the viewer roughly real-time
            lag = steps * dt - (time.time() - start)
            if lag > 0:
                time.sleep(min(lag, 0.01))
    print(f"viewer closed after {steps} steps ({steps * dt:.1f}s of sim time)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=sorted(TASKS), default="ant")
    parser.add_argument("--mode", choices=["render", "viewer"], default="render")
    parser.add_argument("--output", type=Path, default=None,
                        help="rendered GIF/PNG path (render mode); required for render")
    parser.add_argument("--seconds", type=float, default=6.0,
                        help="simulated seconds; 0 means run until the viewer is closed")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--policy", choices=["sin", "random", "zero"], default="sin")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--camera", default=None, help="named camera in the model")
    args = parser.parse_args()

    if args.mode == "render":
        if args.output is None:
            parser.error("render mode requires --output")
        _render(args.task, args.output, args.seconds, args.fps, args.policy, args.seed,
                args.width, args.height, args.camera)
    else:
        _viewer(args.task, args.seconds, args.policy, args.seed)


if __name__ == "__main__":
    main()
