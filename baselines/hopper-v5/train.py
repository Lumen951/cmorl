"""SPEC-027 Phase 2A. Run one independent SB3 baseline from the repository root."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import tomllib
from importlib.metadata import version
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = ROOT / 'configs/hopper-v5-phase2a.toml'


def resolve(algo, smoke=False):
    cfg = tomllib.loads(CONFIG.read_text())
    kwargs = cfg.pop('common') | cfg[algo]
    del cfg['sac'], cfg['td3']
    for key in ('source', 'n_envs'):
        cfg[key] = kwargs.pop(key)
    cfg.update(algo=algo, smoke=smoke, threads=1, kwargs=kwargs,
               noise_std=kwargs.pop('normal_noise_std', None))
    if smoke:
        cfg.update(eval_interval=20, check_at=20, total_steps=60, dev_count=2, check_count=2)
        kwargs.update(learning_starts=10, buffer_size=1000, batch_size=8)
    for split in ('dev', 'check'):
        first = cfg.pop(split + '_start')
        cfg[split] = list(range(first, first + cfg.pop(split + '_count')))
    if set(cfg['dev']) & set(cfg['check']):
        raise ValueError('evaluation sets overlap')
    if (cfg['eval_interval'] % cfg['n_envs'] or cfg['check_at'] % cfg['eval_interval']
            or cfg['total_steps'] % cfg['check_at']):
        raise ValueError('unaligned evaluation or checkpoint')
    return cfg


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    with tmp.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
    tmp.replace(path)


def append(path, rows):
    new = not path.exists()
    with path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def evaluate(env, model, seeds, label, step, out):
    import numpy as np

    rows = []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        start = float(info['x_position'])
        score = effort = 0.0
        for length in range(1, env.spec.max_episode_steps + 1):
            action = (np.zeros(env.action_space.shape, dtype=np.float32) if model is None
                      else model.predict(obs, deterministic=True)[0])
            if not env.action_space.contains(action):
                raise ValueError('invalid evaluation action')
            obs, reward, terminated, truncated, info = env.step(action)
            score += float(reward)
            effort += float(action @ action)
            if terminated or truncated:
                break
        if not (terminated or truncated):
            raise ValueError('time limit missing')
        distance = float(info['x_position']) - start
        speed = distance / (length * env.unwrapped.dt)
        if not np.isfinite([score, speed, effort]).all():
            raise ValueError('nonfinite evaluation')
        rows.append(dict(panel=label, step=step, seed=seed, score=score, length=length,
                         terminated=bool(terminated), truncated=bool(truncated),
                         distance_m=distance, speed_mps=float(speed), effort=effort))
    append(out / 'evaluation' / 'episodes.csv', rows)
    summary = dict(panel=label, step=step, episodes=len(rows),
                   **{key: mean(r[key] for r in rows) for key in ('score', 'length', 'distance_m', 'speed_mps')},
                   full_forward=sum(not r['terminated'] and r['truncated'] and r['distance_m'] > 0 for r in rows))
    append(out / 'evaluation' / 'scalars.csv', [summary])
    return summary


def train(cfg, out, state):
    from contextlib import ExitStack, closing
    import gymnasium as gym
    import numpy as np
    import torch
    from stable_baselines3 import SAC, TD3
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.noise import NormalActionNoise
    from stable_baselines3.common.vec_env import VecCheckNan

    torch.set_num_threads(cfg['threads'])
    torch.set_num_interop_threads(1)
    kwargs = dict(cfg['kwargs'])
    n = cfg['n_envs']
    algo = SAC if cfg['algo'] == 'sac' else TD3
    with ExitStack() as stack:
        env = stack.enter_context(closing(gym.make(cfg['env_id'])))
        if (env.spec.max_episode_steps != 1000 or not np.isclose(env.unwrapped.dt, .008)
                or env.action_space.shape != (3,) or not np.all(env.action_space.low == -1)
                or not np.all(env.action_space.high == 1)):
            raise ValueError('unexpected Hopper-v5 dynamics or action space')
        vec = make_vec_env(cfg['env_id'], n_envs=n, seed=kwargs['seed'],
                           monitor_dir=str(out / 'train'), env_kwargs={'render_mode': None})
        stack.callback(vec.close)
        if cfg['noise_std'] is not None:
            kwargs['action_noise'] = NormalActionNoise(np.zeros(3), np.full(3, cfg['noise_std']))
        model = algo(env=VecCheckNan(vec, raise_exception=True), **kwargs)
        zero = evaluate(env, None, cfg['check'], 'zero', 0, out)
        state['zero'] = zero
        print('zero', zero, flush=True)
        start = time.monotonic()
        best = None
        interval = cfg['eval_interval']
        for step in range(interval, cfg['total_steps'] + 1, interval):
            model.learn(total_timesteps=interval, reset_num_timesteps=(step == interval))
            expected = max(0, step - kwargs['learning_starts']) // n
            replay = model.replay_buffer.size() * n
            if (model.num_timesteps != step or model._n_updates != expected
                    or replay != min(step, kwargs['buffer_size'])):
                raise RuntimeError('step, update or replay count mismatch')
            if not all(torch.isfinite(p).all().item() for p in model.policy.parameters()):
                raise FloatingPointError('nonfinite policy parameters')
            row = dict(step=step, critic_updates=model._n_updates,
                       actor_updates=model._n_updates // kwargs.get('policy_delay', 1),
                       replay=replay, elapsed_s=round(time.monotonic() - start, 2))
            append(out / 'train' / 'scalars.csv', [row])
            dev = evaluate(env, model, cfg['dev'], 'dev', step, out)
            improved = best is None or dev['score'] > best['score']
            if improved:
                best = dev
            if improved or step % cfg['check_at'] == 0:
                model.save(out / 'snapshots' / f'step_{step}.zip')
            state.update(progress=row, best=best)
            if step in (cfg['check_at'], cfg['total_steps']):
                key = 'check' if step == cfg['check_at'] else 'final'
                state[key] = evaluate(env, model, cfg['check'], key, step, out)
                if key == 'check':
                    model.save_replay_buffer(out / 'snapshots' / 'check_replay.pkl')
                    if not cfg['smoke'] and (state[key]['score'] <= zero['score'] or state[key]['distance_m'] <= 0):
                        state['status'] = 'needs_review'
            write_json(out / 'manifest.json', state)
            print(cfg['algo'], row, dev, state['status'], flush=True)
            if state['status'] == 'needs_review':
                return
        selected = algo.load(out / 'snapshots' / f"step_{best['step']}.zip", device='cpu')
        state['best_check'] = evaluate(env, selected, cfg['check'], 'best', best['step'], out)
        state['status'] = 'completed'
        state['zero'] = zero
        state['above_zero'] = state['final']['score'] > zero['score']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algo', choices=('sac', 'td3'), required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cfg = resolve(args.algo, args.smoke)
    out = args.out.resolve()
    if out.parent != (ROOT / 'runs').resolve():
        parser.error('use a fresh directory immediately under runs/')
    files = [Path(__file__).resolve(), CONFIG, HERE / 'pyproject.toml', HERE / 'uv.lock']
    state = dict(status='running', pid=os.getpid(), git=git('rev-parse', 'HEAD'),
                 dirty=bool(git('status', '--porcelain')), started=time.time(),
                 code={str(p.relative_to(ROOT)): digest(p) for p in files},
                 versions={p: version(p) for p in ('gymnasium','mujoco','torch','stable-baselines3','numpy')})
    out.mkdir(exist_ok=False)
    for sub in ('train', 'evaluation', 'snapshots'):
        (out / sub).mkdir()
    write_json(out / 'config.resolved.json', cfg)
    write_json(out / 'manifest.json', state)
    try:
        train(cfg, out, state)
    except BaseException as exc:
        state.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=repr(exc))
        raise
    finally:
        state['ended'] = time.time()
        state['artifacts'] = {str(p.relative_to(out)): digest(p) for p in out.rglob('*')
                              if p.is_file() and p.name != 'manifest.json'}
        write_json(out / 'manifest.json', state)
    write_json(out / 'summary.json', state)
    if state['status'] != 'completed':
        raise SystemExit('check failed; review before continuing')


if __name__ == '__main__':
    main()
