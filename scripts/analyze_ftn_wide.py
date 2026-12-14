"""Audit FTN runs, average teachers inside each seed, and export plot-ready tables."""
import argparse
import csv
import json
import math
import tomllib
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

from cmorl.analysis import write_table
from cmorl.ftn_attribution import BRANCHES, RESIDUAL_BRANCHES
from cmorl.tracking import config_digest


TIMES = (0, 20, 100, 500, 1000)
TEACHERS = (271828, 271829, 271830)
REFERENCE = {'zero_reset_all': 'zero_heads_new_adam', 'original': 'old_weights_original_adam',
             'reset_all_adam': 'old_weights_new_adam'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit(root):
    manifest = json.loads((root/'manifest.json').read_text())
    config = tomllib.loads((root/'config.resolved.toml').read_text())
    require(manifest['status'] == 'completed' and config_digest(config) == manifest['config_sha256'], str(root))
    for item in manifest['artifacts']:
        with (root/item['path']).open('rb') as f:
            require(sha256_file(f) == item['sha256'], str(root/item['path']))
    return manifest, config


def sha256_file(f):
    h = sha256()
    for chunk in iter(lambda: f.read(1024 * 1024), b''):
        h.update(chunk)
    return h.hexdigest()


def records(root):
    with (root/'evaluation/diagnostics.jsonl').open() as f:
        return [json.loads(line) for line in f]


def summarize(b):
    curve = [b['initial_loss'], *b['per_update_loss']]
    require(len(curve) == 1001 and all(math.isfinite(x) and x >= 0 for x in curve), 'Bad MSE series')
    windows = {f'area_{l}_{r}': sum((a+z)/2 for a,z in zip(curve[l:r],curve[l+1:r+1]))/1000
               for l,r in zip(TIMES,TIMES[1:])}
    require(math.isclose(sum(windows.values()),b['time_average_loss'],rel_tol=1e-10), 'AUC mismatch')
    return dict(initial=curve[0],average=sum(windows.values()),late=2*windows['area_500_1000'],
                final=curve[-1], **windows)


def analyze(parent, seeds, out, *, alignment=False):
    policies, fits, boundary, curves, layers, provenance = [], [], [], [], [], []
    settings = sources = None
    panels = {}
    for seed in seeds:
        base = parent/f'ftn7-wide-20261214-none-s{seed}'
        m,c = audit(base)
        require(c['seed']==seed and c['width']==512 and c['recycling']['method']=='none', 'Wrong training run')
        signature = {k:v for k,v in c.items() if k!='seed'}
        if settings is None:
            settings, sources = signature, m['source_files']
        require(signature==settings and m['source_files']==sources, 'Unmatched training setup')
        require(m['progress']['environment_step']==500010 and m['progress']['update']==499695,'Incomplete training')
        checkpoints = {a['path']:a['sha256'] for a in m['artifacts']}
        base_data = records(base)
        require(all(f'checkpoints/stage-{i:02}.pt' in checkpoints for i in range(5)), 'Missing checkpoint')
        results = [v for v in base_data if v.get('type') == 'avalanche_fitting']
        require([v['environment_step'] for v in results] == [100002*i for i in range(6)], 'Bad fitting boundaries')
        refs = {i:v['result'] for i,v in enumerate(results)}
        require(refs[0]['panel'] == panels.setdefault(TEACHERS[0], refs[0]['panel']), 'Changed reference task')
        for stage, v in refs.items():
            require(v['panel']==refs[0]['panel'] and v['preference_sequence_length']==2, 'Changed panel')
            for name,b in v['branches'].items():
                boundary.append(dict(seed=seed,stage=stage,branch=name,**summarize(b)))
            for layer in range(4):
                p = f'layer_{layer}/'
                layers.append(dict(seed=seed,stage=stage,layer=layer+1,
                                   **{k[len(p):]:x for k,x in v['representation'].items() if k.startswith(p)}))
        scalars = defaultdict(dict)
        with (base/'evaluation/scalars.csv').open() as f:
            for row in csv.DictReader(f):
                scalars[int(row['stage_index'])+1,int(row['stage_step'])][row['metric']]=float(row['value'])
        for stage in range(1,6):
            steps=sorted(u for s,u in scalars if s==stage)
            require(steps==[i*10010 for i in range(10)]+[100002], 'Evaluation steps differ')
            for u in steps:
                d=scalars[stage,u]
                require(d['diagnostics/avalanche/max_regret_difference']<1e-5,'Regret disagreement')
                policies.append(dict(seed=seed,stage=stage,u=u,step=(stage-1)*100002+u,
                                     current=d[f'phase-{stage}/mean_regret'],old=d['phase-1/mean_regret'],
                                     all_seen=d['all_seen/mean_regret'],q_mse=d['diagnostics/fixed_probe/optimal_q_mse'],
                                     min_coverage=min(v for k,v in d.items() if k.endswith('/terminal_coverage'))))
        provenance.append(dict(run=base.name,seconds=m['wall_seconds'],**m['code']))
        raw = {}
        experiments = [('attribution', BRANCHES), ('increment', RESIDUAL_BRANCHES),
                       ('adam', ('keep', 'fresh', 'v_step', 'step_only', 'other_v_step', 'frozen'))]
        if alignment:
            experiments.append(('alignment', ('v_step', 'shuffle_1', 'shuffle_2')))
        for mode, names in experiments:
            is_adam = mode in ('adam', 'alignment')
            root = parent/f'ftn7-wide-{mode}-20261214-s{seed}'
            rm,rc = audit(root)
            provenance.append(dict(run=root.name,seconds=rm['wall_seconds'],**rm['code']))
            spec = rc.pop('adam_probe' if is_adam else 'attribution')
            if mode == 'alignment':
                require(spec['permutations'] == {'shuffle_1': 72401, 'shuffle_2': 72402}, 'Wrong permutations')
            expected = dict(c, recording=dict(c['recording'], checkpoints=False, tensorboard=False))
            require(rc == expected and spec['source'] == m['run_id'] and spec['source_config'] == m['config_sha256'],
                    'Wrong refit configuration or source')
            require(spec['teachers'] == list(TEACHERS) and spec['stages'] == [1, 5], 'Wrong refit design')
            if is_adam:
                require(spec['source_manifest'] == sha256((base/'manifest.json').read_bytes()).hexdigest()
                        and set(spec['conditions']) == set(names), 'Wrong Adam controls or manifest')
            else:
                require(spec['residual'] == (mode == 'increment') and set(spec['branches']) == set(names),
                        'Wrong attribution design')
            seen=set()
            for rec in records(root):
                s,t=rec['stage_index']+1,rec['teacher']
                require((s,t) not in seen and rec['panel']==panels.setdefault(t,rec['panel']), 'Unmatched task')
                seen.add((s,t))
                require(rec['checkpoint_sha256']==checkpoints[f'checkpoints/stage-{s-1:02}.pt'],'Checkpoint mismatch')
                require(set(rec['branches'])==set(names),'Missing branches')
                if is_adam:
                    require(rec['betas'] == [0.9, 0.999], 'Changed Adam decay')
                    require(rec['other_checkpoint_sha256']==checkpoints[f'checkpoints/stage-{5-s:02}.pt'], 'Wrong donor')
                for name,b in rec['branches'].items():
                    if mode=='attribution':
                        raw[s,t,name]=b
                        if t==TEACHERS[0] and name in REFERENCE:
                            require(b['per_update_loss']==refs[s]['branches'][REFERENCE[name]]['per_update_loss'], 'Reference mismatch')
                    else:
                        zero=raw[s,t,'zero_reset_all']
                        require(b['initial_loss']==zero['initial_loss'], 'Zero start mismatch')
                        if mode=='increment':
                            require(all(b[k]==raw[s,t,name][k] for k in ('initial_weights_sha256','initial_optimizer_sha256')), 'State mismatch')
                        else:
                            require(b['initial_weights_sha256']==zero['initial_weights_sha256'],'Changed weights')
                            if name == 'v_step':
                                control = raw.setdefault((s,t,name), b)
                                require(b['per_update_loss'] == control['per_update_loss'] and
                                        b['initial_optimizer_sha256'] == control['initial_optimizer_sha256'],
                                        'Second moment reference mismatch')
                            if name in ('keep','fresh'):
                                control=raw[s,t,'zero_keep_backbone_adam'] if name=='keep' else zero
                                require(b['per_update_loss']==control['per_update_loss'],'Control failed to reproduce')
                    meta=dict(seed=seed,stage=s,teacher=t,mode=mode,branch=name)
                    fits.append(dict(**meta,**summarize(b),drift=b.get('first_backbone_change_l2',0)))
                    if mode=='adam':
                        for u,val in enumerate([b['initial_loss'],*b['per_update_loss']]):
                            curves.append(dict(**meta,u=u,mse=val))
            require(seen=={(s,t) for s in (1,5) for t in TEACHERS},'Missing repeat')
    pairs=[]
    for mode,branch in dict.fromkeys((r['mode'],r['branch']) for r in fits):
        for seed in seeds:
            rows=[r for r in fits if (r['mode'],r['branch'],r['seed'])==(mode,branch,seed)]
            row = dict(seed=seed,mode=mode,branch=branch)
            for field in ('initial','average','late','final','drift',*(f'area_{l}_{r}' for l,r in zip(TIMES,TIMES[1:]))):
                a,z=(mean(r[field] for r in rows if r['stage']==s) for s in (1,5))
                row.update({f'early_{field}':a,f'late_{field}':z,f'delta_{field}':z-a})
            pairs.append(row)
    out.mkdir(parents=True,exist_ok=False)
    for name, rows in [('policies',policies),('fits',fits),('paired',pairs),('layers',layers),('curves',curves),('boundaries',boundary),('provenance',provenance)]:
        write_table(out/f'{name}.csv',rows)
    print('Verified',len(provenance),'runs and',len(fits),'fits. Training seeds:',seeds)
    for mode,branch in dict.fromkeys((r['mode'],r['branch']) for r in pairs):
        items=[r for r in pairs if (r['mode'],r['branch'])==(mode,branch)]
        a,z=(mean(r[k] for r in items) for k in ('early_average','late_average'))
        print(f'{mode}/{branch} {a:.7f} -> {z:.7f} {(z/a-1):+.1%}',[round(r['delta_average'],7) for r in items])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,default=Path('runs'))
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--seeds',type=int,nargs='+',default=[1,2,3])
    parser.add_argument('--alignment', action='store_true', help='Audit the additional v permutation runs')
    args=parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds):
        parser.error('Use unique seeds')
    analyze(args.parent,args.seeds,args.output,alignment=args.alignment)
