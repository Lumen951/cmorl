"""Two 500k growth arms; independent 10-update reconstruction and freeze control."""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from cmorl.hopper_growth import CHECKS, GROW_SEED, GrowthAnchor, GrowthFork, SCHEDULE
from cmorl.hopper_phase2b import load_actor_from_snapshot
from cmorl.hopper_switch import EARLY, EPISODES, SEEDS, SHORT, STEPS
from scripts.hopper_switch import (Branch, ROOT, SNAP, LOG, inputs, files, append_csv, digest,
                                   git_info, require, utc_now, write_json_atomic)

BASE = ROOT/'runs/hopper-switch-s202-20261230'
BASE_SHA = '6c776f0175cdbc81938f4203d70ad9d891d54d63544bb215d252375d86dde234'
ARMS = ('Direct', 'AGN')
PREFIX = ('AA', 'AB', 'Frozen8')


def baseline():
    require(digest(BASE/'manifest.json') == BASE_SHA, 'unexpected baseline')
    m = json.loads((BASE/'manifest.json').read_text())
    for file, sha in m['outputs'].items():
        require(digest(BASE/file) == sha, file)
    for file, sha in m['config']['code_sha256'].items():
        require(digest(ROOT/file) == sha, file)
    for k in ('AA','AB'):
        branch = json.loads((BASE/k/'manifest.json').read_text())
        require(branch['status']=='completed', k)
        for file, sha in branch['outputs'].items():
            require(digest(BASE/k/file) == sha, file)
    return m['config'], torch.load(BASE/'aa_training_obs.pt', weights_only=True)


def record(path, t):
    path.mkdir(exist_ok=True)
    torch.save(dict(meta=t.actor.meta, actor=t.actor.state_dict(),
                    grads=[p.grad for p in t.actor.parameters()], update=t.stats.actor_updates,
                    step=t.stats.env_steps), path/f'{t.stats.actor_updates}.pt')


class GrowthBranch(Branch):
    def __init__(self, root, t, config, name):
        # Branch uses A + task to name the folder; isolate otherwise identical B forks.
        folder = root/name
        super().__init__(folder, t, config)
        self.name = name
        self.info['branch'] = name
        self.births = []
        self.progress()

    def updated(self, t, before):
        super().updated(t, before)
        if t.stats.actor_updates <= 10:
            record(self.path/'micro', t)
        for birth in self.births:
            if t.stats.actor_updates-birth['update'] in CHECKS or t.stats.env_steps == STEPS:
                append_csv(self.path/'train/cohorts.csv', [self.reference.cohort(t, birth)])

    def log(self, t, values, on_ready):
        if self.reference is None:
            self.reference = GrowthAnchor(t, self.obs)
        super().log(t, values, on_ready)
        step = t.stats.env_steps
        if step in SCHEDULE[self.name]:
            birth = self.reference.expand(t, SCHEDULE[self.name][step])
            self.births.append(birth)
            append_csv(self.path/'train/growth.csv', [birth])
            append_csv(self.path/'train/cohorts.csv', [self.reference.cohort(t, birth)])
            if step == 10000:
                record(self.path/'micro', t)
            print(self.name, birth, flush=True)
        if step == STEPS:
            require(t.actor.meta['hidden_dim']==288 and len(self.births)==len(SCHEDULE[self.name]), 'growth schedule')


def prefix(root, name, t, obs):
    path = root/name
    path.mkdir()
    ref = GrowthAnchor(t, obs)
    t.learn(10000, log_every=LOG, on_log=lambda t, values: None)
    if name == 'Frozen8':
        birth = ref.expand(t, 8, frozen=True)
        append_csv(path/'growth.csv', [birth])
    record(path/'micro', t)
    rows = []
    def observer(active, before):
        rows.append(ref.step(active, before))
        record(path/'micro', active)
    t.observer = observer
    t.learn(10100)
    require(len(rows)==10 and t.stats.critic_updates==100, 'short clock')
    if name != 'Frozen8':
        with (BASE/name/'train/updates.csv').open() as f:
            reader = csv.DictReader(f)
            for row in rows:
                expected = next(reader)
                require(all(float(expected[k]) == v for k,v in row.items()), 'update replay mismatch')
        for n in (1,10):
            actor, _ = load_actor_from_snapshot(BASE/name/f'snapshots/step_{10000+10*n:06d}.pt')
            replay = torch.load(path/f'micro/{n}.pt', weights_only=True)['actor']
            require(all(torch.equal(v, replay[k]) for k,v in actor.state_dict().items()), 'actor replay mismatch')
    append_csv(path/'updates.csv', rows)
    print(name, 'prefix verified', rows[-1], flush=True)


def run(root, short):
    root = root.resolve()
    require(root.parent==(ROOT/'runs').resolve() and not root.exists(), 'need fresh runs child')
    torch.set_num_threads(1)
    parent, obs = baseline()
    _, checked = inputs()
    for t in checked.values():
        t.env.close()
    del checked
    names = PREFIX if short else ARMS
    trainers = {k: GrowthFork.from_parent(load_actor_from_snapshot(SNAP)[1], 'A' if k=='AA' else 'B') for k in names}
    config = dict(parent, git=git_info(), purpose='development: micro replay/freeze' if short else 'development: Direct vs AGN',
                  baseline_sha256=BASE_SHA, branches={k:t.config.to_dict() for k,t in trainers.items()},
                  growth_seed_base=GROW_SEED, growth={k:SCHEDULE.get(k,{}) for k in names},
                  clock='after warmup or post-panel; inherit tensor step; zero added moments; Frozen8 masks old block and clears its moments',
                  steps_per_branch=10100 if short else STEPS, max_episodes=0 if short else 2*EPISODES,
                  max_control_steps=0 if short else 2*EPISODES*500)
    for file in ('scripts/hopper_growth.py', 'src/cmorl/hopper_growth.py'):
        config['code_sha256'][file] = digest(ROOT/file)
    root.mkdir()
    write_json_atomic(root/'config.resolved.json', config)
    m = dict(status='running', started=utc_now(), config=config)
    write_json_atomic(root/'manifest.json',m)
    try:
        if short:
            for k,t in trainers.items():
                prefix(root,k,t,obs)
            m.update(train_steps=30300, outputs=files(root))
        else:
            pair = []
            for k,t in trainers.items():
                (root/k).mkdir()
                write_json_atomic(root/k/'config.resolved.json',config)
                branch = GrowthBranch(root,t,config,k)
                branch.obs = obs
                start = branch.evaluate()
                require([start[x]['success_count'] for x in 'AB']==[32,0], 'parent scores')
                pair.append(branch)
            with ThreadPoolExecutor(max_workers=1) as pool:
                other = pool.submit(pair[1].train)
                pair[0].train()
                other.result()
            m.update(train_steps=2*STEPS, episodes=sum(x.count for x in pair), control_steps=sum(x.steps for x in pair),
                     outputs={str(p.relative_to(root)):digest(p) for p in [root/'config.resolved.json',
                            *(x.path/'manifest.json' for x in pair), *(x.path.parent/'config.resolved.json' for x in pair)]})
        require(digest(SNAP)==config['snapshot_sha256'], 'parent changed')
        m.update(status='completed')
    except BaseException as exc:
        m.update(status='failed',error=repr(exc))
        raise
    finally:
        for t in trainers.values():
            t.env.close()
        write_json_atomic(root/'manifest.json',dict(m,ended=utc_now()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('prefix','train'), required=True)
    args = parser.parse_args()
    run(args.output, args.mode=='prefix')
