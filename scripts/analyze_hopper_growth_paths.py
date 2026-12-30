"""Offline intervention on saved actors. No rollout, learning, or evaluation-based selection."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import torch

from cmorl.hopper_activation_map import precompute
from cmorl.hopper_growth import region
from cmorl.hopper_policy import PreferenceActor
from cmorl.hopper_switch import rms
from scripts.hopper_growth import BASE, ROOT, baseline, digest, require, append_csv, files, write_json_atomic, git_info
from scripts.probe_hopper_growth import (BRANCHES, ARMS, LONG_RUN, SHORT_RUN, branch,
                                         mix, read_micro)

PINS = {SHORT_RUN: '2fc53bc315bbaa7442877af03ff26732c69f56faf75e4512a188a31b25ea509c',
        LONG_RUN: 'dafb0c65c2cbe8758de96cdd766eabe11953cb4630bdf9257ecc06cdec480b57'}


def verify(folder, sha):
    require(digest(folder/'manifest.json') == sha, 'manifest changed')
    m = json.loads((folder/'manifest.json').read_text())
    require(m['status']=='completed', 'incomplete input')
    for name, h in m['outputs'].items():
        require(digest(folder/name)==h, name)
    return m


def checkpoint(k,step):
    folder = branch(k) if k in ARMS else BASE/k
    state = torch.load(folder/f'snapshots/step_{step:06d}.pt',map_location='cpu',weights_only=False)
    require(state['stats']['env_steps']==step,'snapshot step')
    a = PreferenceActor(**state.get('actor_meta',dict(hidden_dim=256,layers=2)))
    a.load_state_dict(state['models']['actor'])
    return a.eval()


def cos(x,y):
    x,y = x.double().flatten(),y.double().flatten()
    den = float(x.norm()*y.norm())
    return float(x@y)/den if den>1e-15 else None


def old_step(current,prev,base):
    return torch.cat([(x[region(b)]-y[region(b)]).flatten()
                      for x,y,b in zip(current.parameters(),prev.parameters(),base.parameters(),strict=True)])


@torch.no_grad()
def intervene(current,base):
    """Swap old/added blocks, preserving shape for controlled forward comparisons."""
    old = base.meta['hidden_dim']
    width = current.meta['hidden_dim']
    require(width >= old,'actor narrower than parent')
    require(current.meta['layers']==base.meta['layers']==2,'expected two-layer actor')
    restored = copy.deepcopy(current)
    for dst,src in zip(restored.parameters(),base.parameters(),strict=True):
        dst[region(src)] = src
    trimmed = copy.deepcopy(current)
    for layer, take in ((0, lambda m: (m.weight[:old], m.bias[:old])),
                        (2, lambda m: (m.weight[:old, :old], m.bias[:old])),
                        (4, lambda m: (m.weight[:, :old], m.bias))):
        weight, bias = take(trimmed.net[layer])
        trimmed.net[layer].weight = torch.nn.Parameter(weight.detach().clone(), requires_grad=False)
        trimmed.net[layer].bias = torch.nn.Parameter(bias.detach().clone(), requires_grad=False)
        trimmed.net[layer].in_features = old
        if layer < 4:
            trimmed.net[layer].out_features = old
    trimmed.meta['hidden_dim'] = old
    for p in trimmed.parameters():
        p.grad = None
    neither = copy.deepcopy(restored)
    neither.net[2].weight[:, old:] = 0
    neither.net[4].weight[:, old:] = 0
    return {'both':current,'old_only':trimmed,'added_only':restored,'neither':neither}


@torch.no_grad()
def probe(current,base,obs):
    prefs = [torch.from_numpy(mix(w)).repeat(len(obs),1) for w in (0.,1.)]
    widths = base.action_high-base.action_low
    def actions(a):
        return torch.stack([a(obs,p) for p in prefs])/widths
    z = {name:actions(a) for name,a in intervene(current,base).items()}
    origin = z['neither']
    require(float((origin-actions(base)).abs().max()) < 2e-5,'old block reconstruction')
    out = {}
    for name,a in z.items():
        out[name+'_A_drift'] = rms(a[0]-origin[0])
        out[name+'_gap'] = rms(a[0]-a[1])
    added = z['both']-z['old_only']
    old = z['old_only']-origin
    out.update(added_effect_A=rms(added[0]),added_effect_B=rms(added[1]),
               added_AB_cos=cos(added[0],added[1]),added_vs_old_A_cos=cos(added[0],old[0]),
               interaction_A=rms(added[0]-(z['added_only']-origin)[0]),
               old_AB_cos=cos(old[0],old[1]))
    # Separate changes in the hidden response to preference from output saturation.
    a,b = [precompute(current,obs,p) for p in prefs]
    for key in ('h1','h2','raw'):
        out[key+'_gap'] = rms(a[key]-b[key])
    out['A_saturated'] = float((a['raw'].tanh().abs()>.95).float().mean())
    # Per-state, per-joint midpoint and signed difference before the final tanh.
    # Recombine them only on the fixed panel, never as an executable policy.
    start_a,start_b = [precompute(base,obs,p)['raw'] for p in prefs]
    mid0,half0 = (start_a+start_b)/2,(start_b-start_a)/2
    mid,half = (a['raw']+b['raw'])/2,(b['raw']-a['raw'])/2
    def gap(center,delta):
        return rms(((center+delta).tanh()-(center-delta).tanh())/2)
    require(abs(gap(mid,half)-out['both_gap'])<1e-6 and
            abs(gap(mid0,half0)-out['neither_gap'])<1e-6,'readout reconstruction')
    out.update(parent_mid_current_diff=gap(mid0,half),current_mid_parent_diff=gap(mid,half0),
               midpoint_shift=rms(mid-mid0),raw_difference_cos=cos(half,half0))
    return out


@torch.no_grad()
def run(out):
    out = out.resolve()
    require(out.parent==(ROOT/'runs').resolve() and not out.exists(),'fresh runs child required')
    torch.set_num_threads(1)
    _,obs = baseline()
    for root,sha in PINS.items():
        m=verify(root,sha)
        if root==LONG_RUN:
            for k in ARMS:
                verify(branch(k),m['outputs'][f'{k}/AB/manifest.json'])
    base,_ = read_micro('AB',0)
    early,late=[],[]
    prev={k:read_micro(k,0)[0] for k in BRANCHES}
    for n in range(11):
        batch={k:read_micro(k,n)[0] for k in BRANCHES}
        ab=old_step(batch['AB'],prev['AB'],base)
        for k,a in batch.items():
            x=old_step(a,prev[k],base)
            d=probe(a,base,obs)
            if k=='Frozen8':
                require(float(x.norm())==0 and d['old_only_A_drift']==0,'old weights changed')
            if k in ('AA','AB'):
                require(d['added_effect_A']==d['added_effect_B']==0,'spurious growth')
            if n==0:
                require(d['both_A_drift']==0,'birth changed output')
            early.append(dict(branch=k,update=n,old_step=float(x.norm()),cos_with_AB=cos(x,ab),**d))
        prev=batch
    for k in BRANCHES[:-1]:
        for step in range(25000,500001,25000):
            late.append(dict(branch=k,step=step,**probe(checkpoint(k,step),base,obs)))
    require(len(early)==55 and len(late)==80 and all(math.isfinite(v) for r in early+late
            for v in r.values() if isinstance(v,float)),'coverage or nonfinite metric')
    out.mkdir()
    append_csv(out/'early.csv',early)
    append_csv(out/'long.csv',late)
    write_json_atomic(out/'audit.json',dict(git=git_info(),code=digest(Path(__file__)),
                      inputs={p.name:h for p,h in PINS.items()},baseline=digest(BASE/'manifest.json'),
                      rows=[len(early),len(late)],states=len(obs),env_steps=0,updates=0,outputs=files(out)))
    print('verified 55 early and 80 long snapshot interventions')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
