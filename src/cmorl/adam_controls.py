"""Isolated zero-head Adam state controls shared by checkpoint diagnostics."""
import torch

from .ftn_attribution import prepare_branch


CONTROLS = ('keep', 'fresh', 'v_step', 'step_only', 'other_v_step', 'frozen')
PERMUTATIONS = {'shuffle_1': 72401, 'shuffle_2': 72402}


def permute_second_moment(q, opt, seed):
    import random
    rng = random.Random(seed)
    for key, p in q.named_parameters():
        if key.startswith('heads.'):
            continue
        v = opt.state[p]['exp_avg_sq']
        indices = list(range(v.numel()))
        rng.shuffle(indices)
        v.copy_(v.reshape(-1)[indices].reshape(v.shape))


def intervention(agent, other, name):
    if name in PERMUTATIONS:
        q, opt = intervention(agent, other, 'v_step')
        permute_second_moment(q, opt, PERMUTATIONS[name])
        return q, opt
    if name not in CONTROLS:
        raise ValueError(name)
    q, opt = prepare_branch(agent, 'zero_reset_all' if name in ('fresh', 'frozen')
                           else 'zero_keep_backbone_adam')
    donor = dict(other.q.named_parameters())
    for key, p in q.named_parameters():
        if key.startswith('heads.'):
            if p in opt.state or torch.count_nonzero(p):
                raise ValueError('Expected freshly zeroed heads')
            continue
        if name == 'frozen':
            p.requires_grad_(False)
        if name in ('v_step', 'step_only', 'other_v_step'):
            s = opt.state[p]
            if set(s) != {'step', 'exp_avg', 'exp_avg_sq'}:
                raise ValueError('Expected standard Adam state')
            s['exp_avg'].zero_()
            if name == 'step_only':
                s['exp_avg_sq'].zero_()
            if name == 'other_v_step':
                v = other.q_optimizer.state[donor[key]]['exp_avg_sq']
                if v.shape != p.shape:
                    raise ValueError('Mismatched donor parameter')
                s['exp_avg_sq'].copy_(v)
    return q, opt
