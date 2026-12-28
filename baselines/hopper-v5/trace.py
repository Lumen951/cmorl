"""Read-only SAC best/final trajectories in the pinned Phase 2A environment.

Use the smallest failed and smallest successful final check seed, not a search
for a striking trajectory. This is a descriptive replay, not an intervention.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from contextlib import closing
from pathlib import Path

from analyze import audit_panels, require, verify_inputs


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    require(args.out.resolve().parent == (root / 'runs').resolve(), 'use a new directory under runs/')
    require(not args.out.exists(), 'destination exists')
    manifest, cfg = verify_inputs(args.run, 'sac')
    _, checks = audit_panels(args.run, manifest, cfg)
    chosen = {}
    for label, terminated in [('failed_final', 'True'), ('successful_final', 'False')]:
        seeds = [seed for seed, row in checks['final'].items() if row['terminated'] == terminated]
        require(bool(seeds), label)
        chosen[label] = min(seeds)

    import gymnasium as gym
    import numpy as np
    import torch
    from stable_baselines3 import SAC

    torch.set_num_threads(1)
    records, panels, initial_hashes = [], [], {}
    with closing(gym.make('Hopper-v5')) as env:
        for panel in ('best', 'final'):
            step = int(next(iter(checks[panel].values()))['step'])
            model = SAC.load(args.run / f'snapshots/step_{step}.zip', device='cpu')
            for case, seed in chosen.items():
                row = checks[panel][seed]
                obs, info = env.reset(seed=seed)
                state = np.concatenate((env.unwrapped.data.qpos.copy(), env.unwrapped.data.qvel.copy()))
                initial_hash = hashlib.sha256(state.tobytes()).hexdigest()
                if seed in initial_hashes:
                    require(initial_hashes[seed] == initial_hash, 'initial states differ')
                initial_hashes[seed] = initial_hash
                start = float(info['x_position'])
                total = effort = 0.0
                heights = []
                for t in range(1001):
                    z, angle = map(float, env.unwrapped.data.qpos[1:3])
                    heights.append(z)
                    records.append(dict(case=case, seed=seed, panel=panel, training_step=step,
                                        episode_step=t, time_s=t * env.unwrapped.dt, height_m=z,
                                        angle_rad=angle, distance_m=float(env.unwrapped.data.qpos[0]) - start,
                                        cumulative_score=total, cumulative_effort=effort))
                    if t == 1000:
                        break
                    action = model.predict(obs, deterministic=True)[0]
                    require(env.action_space.contains(action), 'invalid action')
                    obs, reward, term, trunc, info = env.step(action)
                    total += float(reward)
                    effort += float(action @ action)
                    if term or trunc:
                        t += 1
                        z, angle = map(float, env.unwrapped.data.qpos[1:3])
                        heights.append(z)
                        records.append(dict(case=case, seed=seed, panel=panel, training_step=step,
                                            episode_step=t, time_s=t * env.unwrapped.dt, height_m=z,
                                            angle_rad=angle, distance_m=float(info['x_position']) - start,
                                            cumulative_score=total, cumulative_effort=effort))
                        break
                require(t == int(row['length']) and str(bool(term)) == row['terminated']
                        and str(bool(trunc)) == row['truncated'], 'termination mismatch')
                require(abs(total - float(row['score'])) < 1e-6
                        and abs(effort - float(row['effort'])) < 1e-6
                        and abs(records[-1]['distance_m'] - float(row['distance_m'])) < 1e-7,
                        'trajectory does not reproduce original evaluation')
                panels.append(dict(case=case, seed=seed, panel=panel, training_step=step,
                                   length=t, score=total, terminated=bool(term), truncated=bool(trunc),
                                   final_height_m=z, final_angle_rad=angle, min_height_m=min(heights),
                                   initial_state_sha256=initial_hash))
    result = dict(source=str(args.run), selection_rule='minimum final seed per termination class',
                  chosen=chosen, episodes=len(panels), environment_steps=sum(p['length'] for p in panels),
                  training_steps_added=0, panels=panels,
                  inputs={str(args.run / name): sha(args.run / name) for name in
                          ('manifest.json', 'evaluation/episodes.csv',
                           f"snapshots/step_{manifest['best']['step']}.zip", 'snapshots/step_1000000.zip')},
                  code_sha256=sha(Path(__file__)),
                  limitations=['same initial state; later visited states can differ',
                               'post-hoc illustrative cases, not independent training replicates',
                               'sampled once per control step; no substep contact diagnosis'])
    args.out.mkdir(exist_ok=False)
    with (args.out / 'trajectories.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    with (args.out / 'summary.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
