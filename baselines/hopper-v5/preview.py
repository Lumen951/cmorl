"""Render trusted Phase 2A best/final models side by side, without training.

Run in the pinned baseline project. Episodes stop at the original termination;
the terminated panel then holds its last frame and is explicitly labelled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import ExitStack, closing
from pathlib import Path

from analyze import audit_panels, require, verify_inputs


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algo', choices=('sac', 'td3'), default='sac')
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=12100)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    require(args.out.resolve().parent == (root / 'runs').resolve(), 'use a fresh directory under runs/')
    require(not args.out.exists(), 'destination exists')
    manifest, cfg = verify_inputs(args.run, args.algo)
    _, checks = audit_panels(args.run, manifest, cfg)
    require(args.seed in checks['final'], 'choose a recorded check seed')

    import gymnasium as gym
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFont
    from stable_baselines3 import SAC, TD3

    torch.set_num_threads(1)
    cls = SAC if args.algo == 'sac' else TD3
    states, frames, initial_hashes = [], [], []
    width, height, stride = 480, 320, 5
    font_path = Path('/System/Library/Fonts/Supplemental/Arial.ttf')
    font = ImageFont.truetype(str(font_path), 16) if font_path.exists() else ImageFont.load_default()
    with ExitStack() as stack:
        for panel in ('best', 'final'):
            expected = checks[panel][args.seed]
            step = int(expected['step'])
            env = stack.enter_context(closing(gym.make('Hopper-v5', render_mode='rgb_array',
                                                       width=width, height=height)))
            require(abs(env.unwrapped.dt - .008) < 1e-12, 'unexpected control timestep')
            obs, info = env.reset(seed=args.seed)
            state = np.concatenate((env.unwrapped.data.qpos.copy(), env.unwrapped.data.qvel.copy()))
            initial_hashes.append(hashlib.sha256(state.tobytes()).hexdigest())
            model = cls.load(args.run / f'snapshots/step_{step}.zip', device='cpu')
            states.append(dict(env=env, model=model, obs=obs, panel=panel, training_step=step,
                               expected=expected, start=float(info['x_position']), length=0,
                               score=0., effort=0., done=False, terminated=False, truncated=False))
        require(len(set(initial_hashes)) == 1, 'initial states differ')

        def frame():
            image = Image.new('RGB', (2 * width, height + 90), '#f7f7f7')
            draw = ImageDraw.Draw(image)
            for i, s in enumerate(states):
                image.paste(Image.fromarray(s['env'].render()), (i * width, 58))
                z = float(s['env'].unwrapped.data.qpos[1])
                x = float(s['env'].unwrapped.data.qpos[0]) - s['start']
                status = 'TERMINATED - last frame held' if s['terminated'] else ('TIME LIMIT' if s['truncated'] else 'running')
                draw.text((i * width + 12, 7),
                          f"{args.algo.upper()} {s['panel']} | {s['training_step'] // 1000}k | reset {args.seed}",
                          fill='#191919', font=font)
                draw.text((i * width + 12, 30),
                          f"t={s['length'] * .008:.3f}s  height={z:.3f}m  distance={x:.2f}m",
                          fill='#191919', font=font)
                draw.text((i * width + 12, height + 65), status, fill='#191919', font=font)
            return image

        frames.append(frame())
        for t in range(1, 1001):
            for s in states:
                if s['done']:
                    continue
                action = s['model'].predict(s['obs'], deterministic=True)[0]
                require(s['env'].action_space.contains(action), 'invalid action')
                s['obs'], reward, term, trunc, _ = s['env'].step(action)
                s.update(length=t, score=s['score'] + float(reward), effort=s['effort'] + float(action @ action),
                         done=bool(term or trunc), terminated=bool(term), truncated=bool(trunc))
            if t % stride == 0:
                frames.append(frame())
            if all(s['done'] for s in states):
                if t % stride:
                    frames.append(frame())
                break
        panels = []
        for s in states:
            row = s['expected']
            distance = float(s['env'].unwrapped.data.qpos[0]) - s['start']
            require(s['length'] == int(row['length']) and str(s['terminated']) == row['terminated']
                    and str(s['truncated']) == row['truncated'] and abs(s['score'] - float(row['score'])) < 1e-6
                    and abs(distance - float(row['distance_m'])) < 1e-7
                    and abs(s['effort'] - float(row['effort'])) < 1e-6, 'rendered replay differs from log')
            panels.append({k: s[k] for k in ('panel', 'training_step', 'length', 'score', 'terminated', 'truncated')})
    result = dict(source=str(args.run), seed=args.seed, training_steps_added=0,
                  environment_steps=sum(s['length'] for s in states), panels=panels,
                  initial_state_sha256=initial_hashes[0], fps=25, frames=len(frames),
                  frozen_after_termination=True, code_sha256=sha(Path(__file__)),
                  inputs={str(args.run / 'manifest.json'): sha(args.run / 'manifest.json')})
    args.out.mkdir(exist_ok=False)
    frames[0].save(args.out / 'best-vs-final.gif', save_all=True, append_images=frames[1:],
                   duration=40, loop=0, optimize=True)
    frames[min(75, len(frames) - 1)].save(args.out / 'comparison-still.png')
    with (args.out / 'summary.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
