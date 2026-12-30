"""Paired, read-only early rollouts, neuron rollback, and preference interpolation."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from cmorl.hopper_activation_map import precompute, decode
from cmorl.hopper_phase2b import evaluate_request, load_actor_from_snapshot
from cmorl.hopper_policy import PreferenceActor
from cmorl.hopper_switch import SHORT, SEEDS, rms, layer_distances
from cmorl.mo_hopper_v2 import RewardV2Config, task_preference
from scripts.hopper_growth import (BASE, ROOT, ARMS, PREFIX, baseline, append_csv, digest, files,
                                   require, utc_now, write_json_atomic, git_info)

SHORT_RUN = ROOT/'runs/hopper-growth-prefix-s202-20261230'
LONG_RUN = ROOT/'runs/hopper-growth-s202-20261230'
BRANCHES = ('AA','AB','Direct','AGN','Frozen8')
RANDOM = (11,22,33)
GRID = tuple(i/8 for i in range(9))


def branch(k):
    return SHORT_RUN/k if k in PREFIX else LONG_RUN/k/'AB'


def read_micro(k,n):
    s = torch.load(branch(k)/f'micro/{n}.pt', map_location='cpu', weights_only=True)
    require(s['update']==n and s['step']==10000+10*n, 'micro clock')
    actor = PreferenceActor(**s['meta'])
    actor.load_state_dict(s['actor'])
    return actor.eval(), s['grads']


def mix(a):
    return (1-a)*task_preference('A') + a*task_preference('B')


@torch.no_grad()
def rollout(actor,a,seeds):
    # Use the same environment/physics as the endpoint evaluator; discard the A gate for mixtures.
    pref = torch.as_tensor(mix(a),dtype=torch.float32)[None]
    task = 'B' if a==1 else 'A'
    rows = evaluate_request(lambda x,_: actor(x,pref),task,seeds,RewardV2Config())
    return [dict(seed=r['reset_seed'], weight_B=a, length=r['length'], healthy=int(r['healthy_full']),
                 success=int(r['base_success']) if a in (0,1) else None, speed=r['mean_speed_mps'],
                 effort=r['effort_per_step'], cause=r['termination_cause'],
                 utility=.5*((1-a)*r['return_track_slow']+a*r['return_track_fast']+r['return_energy']),
                 slow=r['return_track_slow'],fast=r['return_track_fast'],energy=r['return_energy']) for r in rows]


@torch.no_grad()
def revert(current, ref, layer, units=None):
    result = copy.deepcopy(current)
    ix = slice(None) if units is None else units
    if layer == 'added':
        result.net[2].weight[:256,256:] = 0
        result.net[4].weight[:,256:] = 0
    else:
        src, dst = ref.net[2*(layer-1)], result.net[2*(layer-1)]
        dst.weight[ix] = src.weight[ix]
        dst.bias[ix] = src.bias[ix]
    return result


@torch.no_grad()
def neurons(actor,prev,grads,obs,pref,ref,k,n):
    """Change one incoming row + bias, leave all downstream weights at current values."""
    now = precompute(actor,obs,pref)
    a = decode(actor,now['raw'])
    width = actor.action_high-actor.action_low
    target = ref(obs,pref)
    mse = float((((a-target)/width)**2).mean())
    rows = []
    for i in (1,2):
        j = 2*(i-1)
        h = now[f'h{i}']
        src = torch.cat((obs,pref),dim=1) if i==1 else now['h1']
        h_ref = torch.relu(ref.net[j](src))
        dw = actor.net[j].weight - prev.net[j].weight
        db = actor.net[j].bias - prev.net[j].bias
        delta = (dw.square().sum(1)+db.square()).sqrt()
        grad = (grads[j].square().sum(1)+grads[j+1].square()).sqrt()
        out_delta = (actor.net[j+2].weight-prev.net[j+2].weight).norm(dim=0)
        for u in range(len(delta)):
            shift = (h_ref[:,u:u+1]-h[:,u:u+1]) * actor.net[j+2].weight[:,u]
            raw = actor.net[4](torch.relu(now['pre2']+shift)) if i==1 else now['raw']+shift
            changed = decode(actor,raw)
            rows.append(dict(branch=k,update=n,layer=i,unit=u,added=int(u>=256),
                             in_delta=float(delta[u]),out_delta=float(out_delta[u]),grad=float(grad[u]),
                             active=float((h[:,u]>0).float().mean()),rollback_rms=rms((changed-a)/width),
                             mse_reduction=mse-float((((changed-target)/width)**2).mean())))
    return rows


def candidates(rows,width):
    yield 'unchanged',None,None
    for i in (1,2,3):
        yield f'layer{i}',i,None
    for i in (1,2):
        group = sorted((r for r in rows if r['layer']==i),key=lambda r:(-r['mse_reduction'],r['unit']))
        for size in (8,32):
            yield f'top{i}_{size}',i,[r['unit'] for r in group[:size]]
        for seed in RANDOM:
            yield f'random{i}_{seed}',i,np.random.default_rng(seed).permutation(width)[:32].tolist()
    if width>256:
        yield 'added_off','added',None


def early(out,obs):
    pref = torch.from_numpy(mix(0.)).repeat(len(obs),1)
    fast = torch.from_numpy(mix(1.)).repeat(len(obs),1)
    trials, rollbacks, totals, cliff = [], [], [], []
    for k in BRANCHES:
        start,_ = read_micro(k,0)
        ref,_ = read_micro(k,1)
        prev = start
        kpath = branch(k) if k in ARMS else BASE/k
        original = {}
        if k!='Frozen8':
            with (kpath/'evaluation/episodes.csv').open() as f:
                original = {(int(r['update']),r['task'],int(r['reset_seed'])):r for r in csv.DictReader(f)
                            if int(r['update']) in (0,1,10)}
        for n in range(11):
            actor,grads = read_micro(k,n)
            shifts = layer_distances(actor,list(prev.parameters()))
            a = actor(obs,pref)
            widths = actor.action_high-actor.action_low
            units = neurons(actor,prev,grads,obs,pref,ref if n>1 else start,k,n) if n else []
            append_csv(out/'units.csv',units)
            details = dict(branch=k,update=n,parameter_l2=math.hypot(*shifts),l1_delta=shifts[0],l2_delta=shifts[1],
                           out_delta=shifts[2],drift_rms=rms((a-start(obs,pref))/widths),
                           preference_gap=rms((a-actor(obs,fast))/widths))
            for i in (1,2):
                group = [r for r in units if r['layer']==i]
                for field in ('in_delta','out_delta','grad'):
                    details[f'h{i}_{field}'] = sum(r[field]>0 for r in group)
                details[f'h{i}_momentum_only'] = sum(r['in_delta']>0 and not r['grad'] for r in group)
            for weight,task in enumerate('AB'):
                batch = rollout(actor,weight,SHORT)
                # Main step 0 precedes widening; micro step 0 follows it. A changed
                # GEMV reduction order can change a whole closed-loop trajectory.
                if original and (n in (1,10) or (n==0 and k in ('AA','AB'))):
                    for r in batch:
                        old = original[n,task,r['seed']]
                        require(abs(float(old['weighted_return'])-r['utility'])<1e-6 and
                                (old['base_success']=='True')==bool(r['success']), 'endpoint mismatch')
                trials.extend(dict(branch=k,update=n,**r) for r in batch)
                details[task+'_hits'] = sum(r['success'] for r in batch)
                details[task+'_full'] = sum(r['healthy'] for r in batch)
                details[task+'_return'] = mean(r['utility'] for r in batch)
                details[task+'_speed'] = mean(r['speed'] for r in batch)
            totals.append(details)
            prev = actor
        print(k, 'A successes:', [r['A_hits'] for r in totals if r['branch']==k], flush=True)
        if k=='AA':
            continue
        groups = list(candidates(units,actor.meta['hidden_dim']))
        write_json_atomic(out/f'{k}-selection.json',dict(groups=groups))
        for label,i,ids in groups:
            changed = actor if i is None else revert(actor,ref,i,ids)
            for w in (0,1):
                batch = rollout(changed,w,SHORT)
                rollbacks.extend(dict(branch=k,variant=label,**r) for r in batch)
                print(k,label,w,sum(r['success'] for r in batch),round(mean(r['utility'] for r in batch),2),flush=True)
        # Post-hoc: original AB first fails at update 4. Isolate 3 -> 4 on all three B arms.
        if k in ('AB','Direct','AGN'):
            pre,_ = read_micro(k,3)
            post,g = read_micro(k,4)
            ranking = neurons(post,pre,g,obs,pref,pre,k,4)
            groups = list(candidates(ranking,post.meta['hidden_dim']))
            write_json_atomic(out/f'{k}-four.json',dict(groups=groups))
            for label,i,ids in groups:
                changed = post if i is None else revert(post,pre,i,ids)
                cliff.extend(dict(branch=k,variant=label,**r) for r in rollout(changed,0,SHORT))
    require(len(trials)==880 and len(rollbacks)==(14*4+3)*16 and len(cliff)==44*8,'early budget')
    append_csv(out/'four.csv',cliff)
    append_csv(out/'early.csv',totals)
    append_csv(out/'episodes.csv',trials)
    append_csv(out/'rollback.csv',rollbacks)
    return trials+rollbacks+cliff


def grid(out,final):
    trials = []
    for k in (BRANCHES[:-1] if final else BRANCHES):
        if final:
            run = branch(k) if k in ARMS else BASE/k
            m = json.loads((run/'manifest.json').read_text())
            require(m['status']=='completed','grid requires completed branches')
            file = 'snapshots/step_500000.pt'
            require(digest(run/file)==m['outputs'][file],'unverified endpoint')
            if k in ARMS:
                s = torch.load(run/file, map_location='cpu',weights_only=False)
                actor = PreferenceActor(**s['actor_meta'])
                actor.load_state_dict(s['models']['actor'])
            else:
                actor,_ = load_actor_from_snapshot(run/file)
        else:
            actor,_ = read_micro(k,10)
        for w in GRID:
            rows = rollout(actor,w,SEEDS if final else SHORT)
            trials.extend(dict(branch=k,**r) for r in rows)
            print(k,w,'speed',round(mean(r['speed'] for r in rows),3),'healthy',sum(r['healthy'] for r in rows))
    append_csv(out/'grid.csv',trials)
    return trials


@torch.no_grad()
def run(out,mode):
    torch.set_num_threads(1)
    out = out.resolve()
    require(out.parent==(ROOT/'runs').resolve() and not out.exists(),'use fresh runs child')
    _,obs = baseline()
    checked = {}
    for source in (SHORT_RUN,LONG_RUN):
        cfg = json.loads((source/'config.resolved.json').read_text())
        require(all(digest(ROOT/file)==v for file,v in cfg['code_sha256'].items()),'source changed')
        checked[str(source.name)] = digest(source/'config.resolved.json')
    m = json.loads((SHORT_RUN/'manifest.json').read_text())
    require(m['status']=='completed' and all(digest(SHORT_RUN/file)==v for file,v in m['outputs'].items()),'short inputs')
    if mode=='final':
        m = json.loads((LONG_RUN/'manifest.json').read_text())
        require(m['status']=='completed' and all(digest(LONG_RUN/file)==v for file,v in m['outputs'].items()),'long inputs')
    else:
        for k in BRANCHES:
            for n in range(11):
                file = branch(k)/f'micro/{n}.pt'
                checked[str(file.relative_to(ROOT))]=digest(file)
    count = {'early':2176,'grid':360,'final':1152}[mode]
    out.mkdir()
    lock = dict(mode=mode,git=git_info(),inputs=checked,started=utc_now(),code=digest(Path(__file__)),
                max_episodes=count,max_steps=500*count,grid=GRID,random=RANDOM,
                rule='incoming rows + bias to update 1; rank by fixed-state A MSE reduction from u10; no training')
    write_json_atomic(out/'lock.json',lock)
    rows = early(out,obs) if mode=='early' else grid(out,mode=='final')
    steps = sum(r['length'] for r in rows)
    require(len(rows)==count and steps<=500*count,'budget')
    write_json_atomic(out/'manifest.json',dict(status='completed',episodes=count,steps=steps,outputs=files(out),ended=utc_now()))
    print('verified',count,'episodes',steps,'steps')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode',choices=('early','grid','final'),required=True)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    run(args.output,args.mode)
