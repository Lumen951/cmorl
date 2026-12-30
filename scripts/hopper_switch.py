"""Development pair AA/AB. One invocation runs both fixed-budget branches."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from cmorl.hopper_phase2b import evaluate_request, load_actor_from_snapshot, summarize_episodes
from cmorl.hopper_switch import (Anchor, DROP, EARLY, EPISODES, Fork, INTERVAL, PANELS,
                                 SEEDS, SHORT, STEPS, trajectory)
from cmorl.mo_hopper import DEFAULT_MODEL
from cmorl.mo_hopper_v2 import REWARD_VERSION
from scripts.hopper_update_audit import append_csv, digest, git_info, utc_now, write_json_atomic
from scripts.visualize_hopper_phase2b import ROOT, audit, require

PARENT = ROOT / 'runs/hopper-phase2b-expert-a-s202-20261227'
PARENT_SHA = '671c4f5c96332e2aa30b13110b465c30dff3dad17d677eed864ac0c784219aa2'
SNAP = PARENT / 'snapshots/final.pt'
LOG = 5000
ANCHORS = 256


def inputs():
    require(digest(PARENT / 'manifest.json') == PARENT_SHA, 'unexpected parent')
    m = audit(PARENT)
    require(m['task'] == 'A' and m['config']['reward_version'] == REWARD_VERSION
            and digest(DEFAULT_MODEL) == m['model_xml_sha256']
            and m['config']['dev_seeds'] == list(SEEDS), 'parent mismatch')
    branches = {}
    for task in 'AB':
        # Fresh deserialization prevents the optimizers from sharing tensor storage.
        _, state = load_actor_from_snapshot(SNAP)
        require(state['config'] == m['config']['trainer'] and state['stats']['env_steps'] == STEPS
                and state['stats']['actor_updates'] == 49000 and state['stats']['critic_updates'] == 490000,
                'unexpected schedule')
        branches[task] = Fork.from_parent(state, task)
    return m, branches


def files(path):
    return {str(p.relative_to(path)): digest(p) for p in sorted(path.rglob('*'))
            if p.is_file() and p.name != 'manifest.json'}


def metrics(rows):
    return {key: dict(zip(('median', 'p95', 'p99', 'max'),
                          map(float, np.quantile([r[key] for r in rows if r[key] is not None],
                                                 [.5, .95, .99, 1]))))
            for key in ('action_rms', 'parameter_l2', 'sensitivity', 'actor_grad')
            if any(r[key] is not None for r in rows)}


class Branch:
    def __init__(self, root, t, config):
        self.t = t
        self.name = 'A' + t.config.task
        self.path = root / self.name
        self.path.mkdir()
        self.rows, self.buffer = [], []
        self.count, self.steps = 0, 0
        self.reference = None
        self.start = time.monotonic()
        self.info = dict(status='running', branch=self.name, config_sha256=digest(root / 'config.resolved.json'),
                         git=config['git'], started=utc_now(), stage_steps=0, episodes=0, control_steps=0)
        self.progress()

    def progress(self):
        s = self.t.stats
        self.info.update(stage_steps=s.env_steps, cumulative_steps=STEPS+s.env_steps,
                         actor_updates=s.actor_updates, critic_updates=s.critic_updates,
                         cumulative_actor_updates=49000+s.actor_updates,
                         cumulative_critic_updates=490000+s.critic_updates,
                         training_episodes=s.episodes, replay_added=self.t.replay.added,
                         episodes=self.count, control_steps=self.steps,
                         elapsed_s=time.monotonic()-self.start, updated=utc_now())
        write_json_atomic(self.path / 'manifest.json', self.info)

    def evaluate(self, early=False):
        seeds = SHORT if early else SEEDS
        t = self.t
        step = t.stats.env_steps
        meta = dict(step=step, cumulative_step=STEPS+step, update=t.stats.actor_updates,
                    panel='early' if early else 'full')
        t.save_snapshot(self.path / f'snapshots/step_{step:06d}.pt')
        by_task = {}
        for task in 'AB':
            require(self.count + len(seeds) <= EPISODES and self.steps + 500*len(seeds) <= EPISODES*500,
                    'evaluation budget')
            episodes = evaluate_request(t.actor, task, seeds, t.reward_config, policy_label=self.name)
            require(tuple(r['reset_seed'] for r in episodes) == tuple(seeds), 'panel mismatch')
            self.count += len(episodes)
            self.steps += sum(r['length'] for r in episodes)
            append_csv(self.path / 'evaluation/episodes.csv', [{**meta, **r} for r in episodes])
            summary = summarize_episodes(episodes, task)
            for key in ('jump_failure_totals', 'termination_causes'):
                summary[key] = json.dumps(summary[key], sort_keys=True)
            by_task[task] = {**meta, **summary}
        gap = by_task['B']['mean_speed_mps'] - by_task['A']['mean_speed_mps']
        joint = None if early else (gap >= .5 and min(r['success_count'] for r in by_task.values()) >= 26)
        for r in by_task.values():
            r.update(speed_gap=gap, joint_pass=joint)
            self.rows.append(r)
        append_csv(self.path / 'evaluation/curve.csv', list(by_task.values()))
        hits = {k: r['success_count'] for k, r in by_task.items()}
        self.info['latest'] = dict(**meta, successes=hits, n=len(seeds), joint_pass=joint)
        self.progress()
        print(self.name, step, meta['panel'], f"A={hits['A']}/{len(seeds)} B={hits['B']}/{len(seeds)}",
              f'gap={gap:.3f} joint={joint}', flush=True)
        return by_task

    def updated(self, t, before):
        self.buffer.append(self.reference.step(t, before))
        if t.stats.actor_updates in EARLY:
            self.evaluate(early=True)

    def log(self, t, values, on_ready):
        step = t.stats.env_steps
        if self.reference is None:
            require(self.name == 'AA' and step == LOG and not t.stats.critic_updates, 'anchor timing')
            obs = torch.as_tensor(t.replay.obs[np.arange(ANCHORS) * LOG // ANCHORS]).clone()
            torch.save(obs, self.path.parent / 'aa_training_obs.pt')
            self.reference = Anchor(t, obs)
            on_ready(obs)
        require(t.stats.actor_updates == max(0, step-10000)//10 and
                t.stats.critic_updates == max(0, step-10000), 'training clock')
        if step <= 10000:
            require(torch.equal(t.actor(self.reference.obs, self.reference.pref).detach(),
                                self.reference.initial), 'warmup changed actor')
        row, units = self.reference.inspect(t)
        append_csv(self.path / 'train/units.csv', units)
        append_csv(self.path / 'train/diagnostics.csv', [row])
        values = {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in values.items()}
        append_csv(self.path / 'train/scalars.csv', [values])
        if self.buffer:
            append_csv(self.path / 'train/updates.csv', self.buffer)
            self.info['last_window'] = metrics(self.buffer)
            self.buffer.clear()
        if step % INTERVAL == 0:
            self.evaluate()
        self.progress()

    def train(self, obs=None, on_ready=None):
        t = self.t
        try:
            torch.set_num_threads(1)
            if obs is not None:
                self.reference = Anchor(t, obs)
            t.observer = self.updated
            t.learn(STEPS, log_every=LOG, on_log=lambda trainer, values: self.log(trainer, values, on_ready))
            require(self.count == EPISODES and self.steps <= 500*EPISODES and t.replay.added == STEPS
                    and len(self.rows) == 2*(PANELS+len(EARLY)) and t.stats.actor_updates == 49000
                    and t.stats.critic_updates == 490000, 'incomplete branch')
            require(np.all(t.replay.visible[:STEPS] == t.visible_mask)
                    and not np.any(t.replay.rewards[:STEPS, ~t.visible_mask]), 'reward leak')
            result = {k: trajectory([r for r in self.rows if r['task'] == k]) for k in 'AB'}
            result['joint_steps'] = [r['step'] for r in self.rows if r['task'] == 'A' and r['joint_pass']]
            self.info.update(results=result, outputs=files(self.path), status='completed')
            self.progress()
            print(self.name, 'completed', result, flush=True)
            return result
        except BaseException as exc:
            self.info.update(status='failed', error=repr(exc))
            self.progress()
            raise


def run(root):
    root = root.resolve()
    require(root.parent == (ROOT / 'runs').resolve() and not root.exists(), 'need a fresh runs child')
    torch.set_num_threads(1)
    m, trainers = inputs()
    code = set(m['code_sha256']) | {'scripts/hopper_switch.py', 'src/cmorl/hopper_switch.py',
            'scripts/hopper_update_audit.py', 'scripts/visualize_hopper_phase2b.py',
            'src/cmorl/hopper_activation_map.py', 'src/cmorl/hopper_trainer.py',
            'src/cmorl/hopper_update_audit.py', 'src/cmorl/hopper_update_audit_trainer.py'}
    config = dict(git=git_info(), purpose='exploratory fixed-width AA vs AB; not Phase 3',
                  code_sha256={p:digest(ROOT/p) for p in sorted(code)},
                  parent=str(PARENT.relative_to(ROOT)), parent_sha256=PARENT_SHA,
                  snapshot_sha256=digest(SNAP), model_xml_sha256=digest(DEFAULT_MODEL),
                  reward=m['config']['reward'], versions=m['versions'], torch_threads=1,
                  branches={'A'+k: t.config.to_dict() for k,t in trainers.items()},
                  reset='inherit model/target/Adam/RNG; new episode, replay empty; parent + noise warmup',
                  steps_per_branch=STEPS, seeds=SEEDS, early_updates=EARLY, early_seeds=SHORT,
                  interval=INTERVAL, log_interval=LOG, anchors=ANCHORS, drop_warning=DROP,
                  anchor_rule='AA first 5000 training obs at floor(i*5000/256); diagnosis only',
                  max_episodes=2*EPISODES, max_control_steps=2*EPISODES*500)
    root.mkdir()
    write_json_atomic(root/'config.resolved.json', config)
    info = dict(status='running', started=utc_now(), config=config)
    write_json_atomic(root/'manifest.json', info)
    try:
        aa, ab = (Branch(root, trainers[k], config) for k in 'AB')
        baseline = aa.evaluate()
        require(baseline == ab.evaluate() and baseline['A']['success_count'] == 32, 'start mismatch')
        # Only launch AB after AA supplies its training-side anchor observations.
        with ThreadPoolExecutor(max_workers=1) as pool:
            futures = []
            aa_result = aa.train(on_ready=lambda x: futures.append(pool.submit(ab.train, x)))
            ab_result = futures[0].result()
        require(digest(SNAP) == config['snapshot_sha256'], 'parent changed')
        info.update(status='completed', AA=aa_result, AB=ab_result, episodes=aa.count+ab.count,
                    control_steps=aa.steps+ab.steps, train_steps=2*STEPS,
                    outputs={k:digest(root/k) for k in ('AA/manifest.json', 'AB/manifest.json',
                                                         'config.resolved.json', 'aa_training_obs.pt')})
    except BaseException as exc:
        info.update(status='failed', error=repr(exc))
        raise
    finally:
        for t in trainers.values():
            t.env.close()
        info.update(ended=utc_now())
        write_json_atomic(root/'manifest.json', info)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)
