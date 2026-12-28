"""Read-only Phase 2B figures, critic checks and saved-checkpoint movies.

Uses trusted local snapshots only. No trainer is constructed and no optimizer
is stepped. Movies are deterministic replays, not recordings of training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from cmorl.hopper_phase2b import load_actor_from_snapshot, evaluate_request
from cmorl.hopper_trainer import VectorCritic
from cmorl.mo_hopper_v2 import MOHopperV2Env, RewardV2Config, task_preference
from scripts.plot_hopper_phase2a import THEMES, style, axis, save

ROOT = Path(__file__).resolve().parents[1]
TASKS = ('A', 'B', 'C')


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def audit(path):
    manifest = json.loads((path / 'manifest.json').read_text())
    require(manifest['status'] == 'completed', f'incomplete: {path}')
    for name, info in manifest['artifacts'].items():
        require(sha(path / name) == info['sha256'], f'artifact mismatch: {path / name}')
    for name, fingerprint in manifest['code_sha256'].items():
        require(sha(ROOT / name) == fingerprint, f'source changed: {name}')
    require(sha(Path(manifest['config']['model_xml'])) == manifest['model_xml_sha256'], 'XML changed')
    for name in ('torch', 'numpy', 'mujoco'):
        module = {'torch': torch, 'numpy': np, 'mujoco': mujoco}[name]
        require(str(module.__version__) == manifest['versions'][name], f'version mismatch: {name}')
    require(manifest['seed'] == 202, 'expected development training seed 202')
    return manifest


def finish(fig, title, note):
    fig.suptitle(title, x=.075, y=.985, ha='left', fontsize=15, fontweight='bold')
    fig.text(.075, .025, note, fontsize=9)
    single_row = len(fig.axes) == 3
    fig.subplots_adjust(left=.075, right=.96, top=.80 if single_row else .90,
                        bottom=.27 if single_row else .14, hspace=.50, wspace=.30)


def curves_figure(curves, theme, experts=False):
    tasks = ('A', 'B', 'C', 'J') if experts else TASKS
    fig, axes = plt.subplots(2, len(tasks), figsize=(13, 6.8), squeeze=False)
    for col, task in enumerate(tasks):
        rows = curves[task] if experts else [r for r in curves['shared'] if r['request'] == task]
        x = [int(r['env_step']) / 1000 for r in rows]
        ax = axes[0, col]
        axis(ax, task + (' | jump + energy' if task == 'J' else ' | request'))
        for i, (key, label) in enumerate((('success_count', 'Base success'), ('healthy_full_count', 'Healthy full'))):
            ax.plot(x, [int(r[key]) for r in rows], color=theme['colors'][i], lw=1.5,
                    ls=('-' if i == 0 else '--'), label=label)
        ax.axhline(26, color=theme['muted'], ls=':', lw=.8)
        ax.set_ylim(-1, 34)
        ax.set_ylabel('Episodes / 32')
        ax.legend(frameon=False, fontsize=8, loc='lower right')
        ax = axes[1, col]
        if task == 'J':
            axis(ax, 'Complete jumps on panel')
            key = 'jump_event_count_total'
            ax.set_ylabel('Total events / 32 episodes')
        else:
            axis(ax, 'Speed tracking error')
            key = 'mean_abs_speed_error_mps'
            ax.axhline(.3, color=theme['muted'], ls=':', lw=.8)
            ax.set_ylabel('Mean episode MAE (m/s)')
        ax.plot(x, [float(r[key]) for r in rows], color=theme['colors'][0], lw=1.5)
        ax.set_ylim(bottom=0)
        for a in axes[:, col]:
            a.set_xlabel('Environment steps (thousands)')
            if not experts:
                a.axvline(925, color=theme['muted'], ls=':', lw=.8)
    finish(fig, 'Native Hopper | ' + ('Four independent experts, 500k each' if experts else 'Shared policy, complete 1.5M history'),
           'Training seed 202; same 32 development resets, not 32 training seeds. Raw observations every 25k; no smoothing.\n'
           'C base success omits the separate height-gap gate. Dotted: 26 episodes / 0.3 m/s.' +
           (' Shared vertical: 925k.' if not experts else ' J requires two jumps per successful episode.'))
    return fig


def diagnostics_figure(rows, theme):
    metrics = [('critic_td_abs', 'Mean absolute TD error'), ('critic_q_abs', 'Mean absolute vector Q'),
               ('critic_grad_norm', 'Critic gradient norm (before clipping)'),
               ('actor_grad_norm', 'Actor gradient norm (before clipping)'),
               ('episode_length', 'Mean completed training episode length'),
               ('replay_age_mean', 'Mean sampled replay age (steps)')]
    fig, axes = plt.subplots(3, 2, figsize=(12, 8.5))
    for ax, (key, title) in zip(axes.flat, metrics):
        axis(ax, title)
        selected = [r for r in rows if r[key] and np.isfinite(float(r[key]))]
        ax.plot([int(r['env_steps']) / 1000 for r in selected], [float(r[key]) for r in selected],
                color=theme['colors'][0], lw=1.5)
        ax.axvline(925, color=theme['muted'], ls=':', lw=.8)
        ax.set_xlabel('Environment steps (thousands)')
        ax.set_ylim(bottom=0)
    finish(fig, 'Shared policy | Training diagnostics',
           'Each point averages the preceding 5k-step logging window. Q and TD are vector-head metrics, not scalar returns.\n'
           'Episode length averages completed episodes in that window; replay age averages sampled transitions. No causal attribution.')
    return fig


def coverage_figure(rows, curves, theme):
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.8))
    for col, task in enumerate(TASKS):
        axis(axes[0, col], f'{task} | real interaction share')
        axes[0, col].plot([int(r['env_steps']) / 1000 for r in rows],
                          [100 * float(r[f'behavior_fraction_{task}']) for r in rows], color=theme['colors'][0], lw=1.5)
        axes[0, col].axhline(100 / 3, color=theme['muted'], ls=':', lw=.8)
        axes[0, col].set_ylim(0, 100)
        axes[0, col].set_ylabel('Environment steps (%)')
        selected = [r for r in curves if r['request'] == task]
        axis(axes[1, col], f'{task} | mean torso height')
        axes[1, col].plot([int(r['env_step']) / 1000 for r in selected],
                          [float(r['mean_torso_height_m']) for r in selected], color=theme['colors'][0], lw=1.5)
        axes[1, col].set_ylabel('Metres')
        for ax in axes[:, col]:
            ax.axvline(925, color=theme['muted'], ls=':', lw=.8)
            ax.set_xlabel('Environment steps (thousands)')
    finish(fig, 'Shared policy | Coverage and posture',
           'Top: exact real-step share in each preceding 5k window; episodes cycle A/B/C, batches resample requests uniformly.\n'
           'Bottom: 32-reset development means (short episodes included). Height alone does not establish successful low walking.')
    return fig


def critic_check(path, label, seeds):
    actor, payload = load_actor_from_snapshot(path)
    config = payload['config']
    critics = [VectorCritic(11, 3, 5, 5, config['hidden_dim'], config['layers']) for _ in range(2)]
    for net, key in zip(critics, ('q1', 'q2')):
        net.load_state_dict(payload['models'][key])
        net.eval()
    cfg = RewardV2Config(**payload['reward_config'])
    rows = []
    for task in TASKS:
        pref = task_preference(task)
        pref_t = torch.as_tensor(pref).unsqueeze(0)
        env = MOHopperV2Env(reward=cfg)
        for seed in seeds:
            obs = env.reset(seed=seed)
            with torch.no_grad():
                obs_t = torch.as_tensor(obs).unsqueeze(0)
                action = actor(obs_t, pref_t)
                qs = [float((net(obs_t, action, pref_t) * pref_t).sum()) for net in critics]
            ret, length = 0., 0
            while True:
                with torch.no_grad():
                    action = actor(torch.as_tensor(obs).unsqueeze(0), pref_t).squeeze(0).numpy()
                obs, reward, term, trunc, info = env.step(action)
                scalar = float(reward @ pref)
                require(scalar <= 1 + 1e-6, 'shared reward bound violated')
                ret += config['gamma'] ** length * scalar
                length += 1
                if term or trunc:
                    break
            rows.append(dict(snapshot=label, step=payload['stats']['env_steps'], task=task, seed=seed,
                             q1=qs[0], q2=qs[1], discounted_return_500=ret, q1_minus_return=qs[0] - ret,
                             length=length, terminated=term, truncated=trunc,
                             universal_q_upper_bound=1 / (1 - config['gamma']),
                             omitted_tail_upper_bound=0 if term else config['gamma'] ** length / (1 - config['gamma'])))
        env.close()
    return actor, payload, rows


def q_figure(rows, theme):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.8))
    for ax, task in zip(axes, TASKS):
        axis(ax, f'{task} | prediction and realised return')
        steps = sorted({r['step'] for r in rows})
        for i, (key, label) in enumerate((('q1', 'Q1 at own initial action'), ('discounted_return_500', 'Own deterministic rollout'))):
            means = [np.mean([r[key] for r in rows if r['step'] == step and r['task'] == task]) for step in steps]
            ax.plot(np.array(steps) / 1000, means, color=theme['colors'][i], ls='-' if i == 0 else '--',
                    marker='o' if i == 0 else 's', ms=5, lw=1.5, label=label)
        ax.axhline(100, color=theme['muted'], ls=':', lw=1)
        ax.text(.02, .92, 'Any-policy Q upper bound = 100', transform=ax.transAxes, fontsize=8)
        ax.set_xlabel('Saved training step (thousands)')
        ax.set_ylabel('Discounted scalar value')
        ax.legend(frameon=False, fontsize=8, loc='lower left')
    finish(fig, 'Shared policy | Critic plausibility at saved checkpoints',
           'Means over 16 fixed development resets. Online Q1 compared with its own online deterministic actor (not smoothed target actor).\n'
           '500-step truncations omit bootstrap tail; maximum positive tail is 0.657. Q > 100 is impossible for every policy under these rewards.')
    return fig


def render_episode(actor, payload, task, seed, expected, output_rows):
    """100 Hz controls, sampled at 20 fps; post-termination frames are held later."""
    env = MOHopperV2Env(reward=RewardV2Config(**payload['reward_config']))
    renderer = mujoco.Renderer(env.model, height=240, width=320)
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 3., 90., -12.
    pref = torch.as_tensor(task_preference(task)).unsqueeze(0)
    obs = env.reset(seed=seed)
    initial_hash = hashlib.sha256(env.data.qpos.tobytes() + env.data.qvel.tobytes()).hexdigest()
    initial_x = float(env.data.qpos[0])
    frames = []
    speeds, heights = [], []
    returns = np.zeros(5)
    def capture(step, done=False):
        camera.lookat[:] = [float(env.data.qpos[0]), 0., .9]
        renderer.update_scene(env.data, camera=camera)
        frames.append((Image.fromarray(renderer.render()), step, done))
    capture(0)
    term = trunc = False
    try:
        for step in range(1, 501):
            with torch.no_grad():
                action = actor(torch.as_tensor(obs).unsqueeze(0), pref).squeeze(0).numpy()
            obs, reward, term, trunc, info = env.step(action)
            returns += reward
            speeds.append(info['speed'])
            heights.append(info['height'])
            output_rows.append(dict(step=payload['stats']['env_steps'], task=task, seed=seed, control_step=step,
                                    time_s=step * env.dt, height_m=info['height'], speed_mps=info['speed'],
                                    distance_m=float(env.data.qpos[0]) - initial_x,
                                    max_abs_joint_angle_rad=float(np.abs(env.data.qpos[2:6]).max()),
                                    terminated=term, truncated=trunc))
            # Off-grid terminal frames are included at the next 50 ms display slot.
            if step % 5 == 0 or term or trunc:
                capture(step, bool(term or trunc))
            if term or trunc:
                break
        distance = float(env.data.qpos[0]) - initial_x
        require(step == int(expected['length']), 'replay length changed')
        require(np.isclose(distance, float(expected['distance_m']), atol=1e-8, rtol=0), 'replay distance changed')
        require(np.isclose(float(returns @ task_preference(task)), float(expected['weighted_return']), atol=1e-6, rtol=0), 'replay reward changed')
        require(term == (str(expected['terminated']).lower() == 'true'), 'termination changed')
        return frames, dict(task=task, seed=seed, step=payload['stats']['env_steps'], length=step,
                            initial_state_sha256=initial_hash, distance_m=distance,
                            mean_abs_speed_error_mps=float(expected['mean_abs_speed_error_mps']) if task != 'J' else None,
                            cause=expected['termination_cause'], base_success=str(expected['base_success']).lower() == 'true',
                            jump_events=int(expected['jump_events']), matched_original_episode=True)
    finally:
        renderer.close()
        env.close()


def composite(clips, summaries, heading):
    font_path = '/System/Library/Fonts/Supplemental/Arial.ttf'
    font = ImageFont.truetype(font_path, 15) if Path(font_path).exists() else ImageFont.load_default()
    frames = []
    for tick in range(101):
        canvas = Image.new('RGB', (320 * len(clips), 340), '#ffffff')
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 5), heading + f' | display {tick / 20:.2f}s', fill='#191919', font=font)
        for col, (clip, summary) in enumerate(zip(clips, summaries)):
            # Find the latest rendered control state no later than this display time.
            available = [f for f in clip if f[1] <= tick * 5]
            image, control_step, done = available[-1] if available else clip[0]
            canvas.paste(image, (320 * col, 80))
            x = 320 * col + 8
            draw.text((x, 28), f"{summary['task']} | trained {summary['step'] / 1000:g}k | reset {summary['seed']}", fill='#191919', font=font)
            draw.text((x, 48), f"{summary['cause']} | {summary['length']} steps | success {summary['base_success']}", fill='#191919', font=font)
            if done and summary['cause'] != 'time_limit':
                draw.text((x, 320), f'STOPPED {control_step * .01:.2f}s - last frame held', fill='#191919', font=font)
            else:
                draw.text((x, 320), f"Final: {summary['distance_m']:.2f} m | jumps {summary['jump_events']}", fill='#191919', font=font)
        frames.append(canvas.convert('P', palette=Image.Palette.ADAPTIVE, colors=128))
    return frames


def movie(path, frames):
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=50, loop=0, optimize=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    require(out.parent == ROOT / 'runs' and not out.exists(), 'output must be a new direct runs subdirectory')
    torch.set_num_threads(1)
    manifests, curves, scalars, paths = {}, {}, {}, {}
    for name in (*TASKS, 'J', 'shared'):
        suffix = 'shared' if name == 'shared' else 'expert-' + name.lower()
        path = ROOT / 'runs' / f'hopper-phase2b-{suffix}-s202-20261227'
        paths[name] = path
        manifests[name] = audit(path)
        curves[name] = read_csv(path / 'evaluation/dev_curve.csv')
        scalars[name] = read_csv(path / 'train/scalars.csv')
        expected_steps = range(25000, manifests[name]['config']['steps'] + 1, 25000)
        requests = TASKS if name == 'shared' else (name,)
        require([(int(r['env_step']), r['request']) for r in curves[name]] ==
                [(step, task) for step in expected_steps for task in requests], 'missing or duplicate evaluation rows')
    out.mkdir()
    write_csv(out / 'dev-curves.csv', [dict(run=name, **r) for name, rows in curves.items() for r in rows])
    write_csv(out / 'shared-training.csv', scalars['shared'])
    checkpoints = sorted((paths['shared'] / 'snapshots').glob('*.pt'))
    loaded = []
    q_rows = []
    for path in checkpoints:
        actor, payload, rows = critic_check(path, path.stem, range(10000, 10016))
        loaded.append((payload['stats']['env_steps'], path, actor, payload))
        q_rows.extend(rows)
    loaded.sort(key=lambda item: item[0])
    write_csv(out / 'critic-check.csv', q_rows)
    q_summary = []
    for step in sorted({r['step'] for r in q_rows}):
        for task in TASKS:
            rows = [r for r in q_rows if r['step'] == step and r['task'] == task]
            q_summary.append(dict(step=step, task=task, episodes=len(rows),
                                  **{key: float(np.mean([r[key] for r in rows])) for key in
                                     ('q1', 'q2', 'discounted_return_500', 'q1_minus_return')},
                                  q1_above_universal_bound=sum(r['q1'] > r['universal_q_upper_bound'] for r in rows)))
    write_csv(out / 'critic-summary.csv', q_summary)
    gates = []
    for step in sorted({int(r['env_step']) for r in curves['shared']}):
        rows = {r['request']: r for r in curves['shared'] if int(r['env_step']) == step}
        speed_gap = float(rows['B']['mean_speed_mps']) - float(rows['A']['mean_speed_mps'])
        height_gap = float(rows['C']['mean_torso_height_m']) - float(rows['A']['mean_torso_height_m'])
        gates.append(dict(step=step, **{task: int(rows[task]['success_count']) for task in TASKS},
                          speed_gap_B_minus_A_mps=speed_gap, height_gap_C_minus_A_m=height_gap,
                          passed=all(int(rows[task]['success_count']) >= 26 for task in TASKS)
                          and speed_gap >= .5 and height_gap <= -.1))
    write_csv(out / 'shared-gates.csv', gates)
    for mode, theme in THEMES.items():
        style(theme)
        for stem, fig in (
            ('shared-history', curves_figure(curves, theme)),
            ('expert-history', curves_figure(curves, theme, experts=True)),
            ('training-diagnostics', diagnostics_figure(scalars['shared'], theme)),
            ('coverage-posture', coverage_figure(scalars['shared'], curves['shared'], theme)),
            ('critic-check', q_figure(q_rows, theme)),
        ):
            save(fig, out, stem, mode)
    replay_summaries, trace_rows, timeline = [], [], []
    if args.render:
        seed = 10000  # Smallest development reset, fixed before replay; not selected by outcome.
        original = read_csv(paths['shared'] / 'evaluation/dev_episodes.csv')
        for step, path, actor, payload in loaded:
            clips, summaries = [], []
            for task in TASKS:
                expected = next(r for r in original if int(r['env_step']) == step and r['task'] == task and int(r['reset_seed']) == seed)
                clip, summary = render_episode(actor, payload, task, seed, expected, trace_rows)
                clips.append(clip)
                summaries.append(summary)
            stage = composite(clips, summaries, 'Shared policy | saved-checkpoint replay')
            movie(out / f'shared-{step:07d}.gif', stage)
            stage[60].save(out / f'shared-{step:07d}-at-3s.png')
            timeline.extend(stage)
            replay_summaries.extend(summaries)
            print(f'replayed shared checkpoint {step}: ' + str([(r['task'], r['length'], r['cause']) for r in summaries]), flush=True)
        movie(out / 'shared-timeline.gif', timeline)
        del timeline
        clips, summaries = [], []
        for task in (*TASKS, 'J'):
            actor, payload = load_actor_from_snapshot(paths[task] / 'snapshots/final.pt')
            expected = next(r for r in read_csv(paths[task] / 'evaluation/dev_episodes.csv')
                            if int(r['env_step']) == 500000 and r['task'] == task and int(r['reset_seed']) == seed)
            clip, summary = render_episode(actor, payload, task, seed, expected, trace_rows)
            clips.append(clip)
            summaries.append(dict(run='expert-' + task, **summary))
        movie(out / 'expert-final.gif', composite(clips, summaries, 'Independent experts | final 500k | replay'))
        replay_summaries.extend(summaries)
        write_csv(out / 'rendered-trajectories.csv', trace_rows)
        require(len({r['initial_state_sha256'] for r in replay_summaries}) == 1, 'initial states differ')
    summary = dict(training_updates_added=0, critic_check_episodes=len(q_rows),
                   critic_check_control_steps=sum(r['length'] for r in q_rows),
                   rendered_episodes=len(replay_summaries), rendered_control_steps=len(trace_rows),
                   replay=replay_summaries, script_sha256=sha(Path(__file__)),
                   source_manifests={name: sha(paths[name] / 'manifest.json') for name in paths},
                   imported_critic_source_sha256=sha(ROOT / 'src/cmorl/hopper_trainer.py'),
                   limitations=['single development training seed', 'panels previously used in pilots',
                                'Q probe uses own online actor, not smoothed lagged target policy',
                                'snapshots omit replay; movies do not reconstruct intermediate weights'])
    (out / 'provenance.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'replay'}, indent=2))


if __name__ == '__main__':
    main()
