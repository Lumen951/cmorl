"""Offline D3 diagnostics on trusted local snapshots. No policy training or checkpoint writes."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from cmorl.hopper_trainer import HopperTrainer, HopperTrainerConfig, resolve_stage
from cmorl.mo_hopper import DEFAULT_MODEL, preference_vector

PAIRS = ('forward_energy', 'energy_low', 'low_forward')
SEEDS = range(9200, 9216)
TEACHERS = (41, 42, 43)
CHECKS = (0, 1, 5, 10, 25, 50, 100, 200)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save_csv(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def discounted(rewards, gamma):
    # A truncated trajectory gives only a finite-horizon reference.
    total = np.zeros(rewards.shape[1], dtype=np.float64)
    for reward in rewards[::-1]:
        total = reward + gamma * total
    return total


@torch.no_grad()
def episode(trainer, stage, pair, seed):
    env = type(trainer.env)(seed=seed)
    obs = env.reset()
    pref = preference_vector(resolve_stage(pair))
    states, actions, rewards = [], [], []
    while True:
        action = trainer.act(obs, pref, explore=False)
        states.append(obs.copy())
        actions.append(action.copy())
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        if terminated or truncated:
            break
    env.close()
    states, actions, rewards = map(np.stack, (states, actions, rewards))
    inputs = (torch.from_numpy(states), torch.from_numpy(actions),
              torch.from_numpy(pref).expand(len(states), -1))
    q1, q2 = (model(*inputs).numpy() for model in (trainer.q1, trainer.q2))
    ret = discounted(rewards, trainer.config.gamma)
    row = dict(stage=stage, pair=pair, reset_seed=seed, length=len(states),
               terminated=terminated, truncated=truncated, mean_abs_action=np.abs(actions).mean(),
               forward=rewards[:, 0].sum(dtype=float), energy=rewards[:, 3].sum(dtype=float),
               low=rewards[:, 4].sum(dtype=float), q1_w=q1[0] @ pref, q2_w=q2[0] @ pref,
               realized_w=ret @ pref, q1_low=q1[0, 4], q2_low=q2[0, 4], realized_low=ret[4],
               last_q1_low=q1[-1, 4] if terminated else None,
               last_q2_low=q2[-1, 4] if terminated else None,
               terminal_low=rewards[-1, 4] if terminated else None)
    # Weight each episode equally, irrespective of survival. Use no reward labels.
    indices = np.linspace(0, len(states) - 1, 16, dtype=int)
    return row, torch.cat(inputs[:2], dim=1)[indices]


def panel_teacher(data, n_train, seed):
    """Same smooth random increment for all networks, calibrated on training rows only."""
    gen = torch.Generator().manual_seed(seed)
    train = data[:n_train]
    x = (data - train.mean(0)) / train.std(0).clamp_min(0.01)
    features = torch.tanh(x @ torch.randn(x.shape[1], 32, generator=gen) / x.shape[1]**0.5)
    signal = features @ torch.randn(32, generator=gen)
    return (signal - signal[:n_train].mean()) / signal[:n_train].std().clamp_min(1e-6)


def fit_probe(trainer, name, data, n_train, objective, teacher, scale, mode, lr_factor):
    # The actor uses Q1. A joint optimizer copy keeps its state bound to the copied Q1.
    if mode == 'retain':
        model, optimizer = copy.deepcopy((trainer.q1, trainer.critic_optimizer))
    else:
        model = copy.deepcopy(trainer.q1)
        optimizer = torch.optim.Adam(model.parameters(), lr=trainer.config.critic_lr)
    for group in optimizer.param_groups:
        group['lr'] = trainer.config.critic_lr * lr_factor
    col = {'energy': 3, 'low': 4, 'jump': 1}[objective]
    pair = (3, 1) if objective == 'jump' else (3, 4)
    pref = torch.from_numpy(preference_vector(pair)).expand(len(data), -1)
    delta = scale * panel_teacher(data, n_train, teacher)
    gen = torch.Generator().manual_seed(1200 + teacher)

    def predict(idx):
        return model(data[idx, :11], data[idx, 11:], pref[idx])[:, col]

    with torch.no_grad():
        base = predict(slice(None)).clone()
    rows = []
    for update in range(CHECKS[-1] + 1):
        if update:
            idx = torch.randint(n_train, (trainer.config.batch_size,), generator=gen)
            loss = ((predict(idx) - base[idx] - delta[idx]) ** 2).mean()
            if not torch.isfinite(loss):
                raise ValueError('nonfinite probe loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if trainer.config.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), trainer.config.grad_clip_norm)
            optimizer.step()
        if update in CHECKS:
            with torch.no_grad():
                err = (predict(slice(None)) - base - delta).square()
                metrics = {}
                for split, subset in [('fit', slice(n_train)), ('held', slice(n_train, None))]:
                    metrics[split + '_mse'] = err[subset].mean().item()
                    metrics[split + '_ratio'] = (err[subset].mean() / delta[subset].square().mean()).item()
            rows.append(dict(stage=name, objective=objective, optimizer=mode, teacher=teacher,
                             scale=scale, update=update, lr_factor=lr_factor, **metrics))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='trusted local D3 history only')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--lr-factor', type=float, default=1.0)
    args = parser.parse_args()
    if not np.isfinite(args.lr_factor) or args.lr_factor <= 0:
        parser.error('--lr-factor must be positive and finite')
    start = perf_counter()
    torch.set_num_threads(1)
    manifest = json.loads((args.run / 'manifest.json').read_text())
    if manifest['status'] != 'completed':
        raise ValueError('history is not complete')
    checksums = {r['path']: r['sha256'] for r in manifest['artifacts']}
    files = [f'snapshots/stage_{i}_{p}.pt' for i, p in enumerate(PAIRS, 1)]
    for path in files:
        if digest(args.run / path) != checksums[path]:
            raise ValueError(f'checksum mismatch for {path}')
    if args.out.resolve().is_relative_to(args.run.resolve()):
        raise ValueError('keep the source run immutable')
    args.out.mkdir(parents=True, exist_ok=False)
    episodes, train, held = [], [], []
    for i, path in enumerate(files, 1):
        trainer = HopperTrainer.from_snapshot(args.run / path)
        if (trainer.stage_index != i - 1 or trainer.visible_objectives != resolve_stage(PAIRS[i - 1])
                or (i > 1 and trainer.config != config)):
            raise ValueError('expected matched D3 snapshots')
        config = trainer.config
        for pair in (PAIRS[:1] if i == 1 else PAIRS):
            for seed in SEEDS:
                row, panel = episode(trainer, f'H{i}', pair, seed)
                episodes.append(row)
                (train if seed < 9212 else held).append(panel)
        del trainer
    save_csv(args.out / 'episodes.csv', episodes)
    data = torch.cat(train + held)
    n_train = sum(map(len, train))
    rows = []
    for i, path in enumerate([None, *files]):
        trainer = (HopperTrainer.from_snapshot(args.run / path) if path else
                   HopperTrainer(HopperTrainerConfig(**config.to_dict())))
        for mode in (('reset',) if i == 0 else ('reset', 'retain')):
            for objective in ('low', 'energy'):
                for teacher in TEACHERS:
                    for scale in (1, 10):
                        rows.extend(fit_probe(trainer, f'H{i}', data, n_train, objective, teacher,
                                              scale, mode, args.lr_factor))
        del trainer
    save_csv(args.out / 'probe.csv', rows)
    metadata = dict(source=str(args.run), manifest=digest(args.run / 'manifest.json'),
                    snapshots={p: checksums[p] for p in files}, script=digest(Path(__file__)),
                    xml=digest(DEFAULT_MODEL), torch=str(torch.__version__), numpy=np.__version__,
                    history_seed=config.seed, fit_rows=n_train, held_rows=len(data)-n_train,
                    panel_sha256=hashlib.sha256(data.numpy().tobytes()).hexdigest(),
                    eval_steps=sum(r['length'] for r in episodes), curves=len(rows)//len(CHECKS),
                    seconds=perf_counter()-start)
    (args.out / 'audit.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata)


if __name__ == '__main__':
    main()
