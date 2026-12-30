"""Check paired AA/AB logs; optionally compare trusted snapshots without simulation."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from cmorl.hopper_switch import EARLY, EPISODES, INTERVAL, SEEDS, SHORT, STEPS, trajectory
from scripts.plot_hopper_phase2a import THEMES, plt, read_csv, require, sha, style, write_csv
from scripts.plot_hopper_update_audit import header


def paired(path, limit, final):
    m = json.loads((path/'manifest.json').read_text())
    if final:
        require(m['status'] == 'completed', 'incomplete branch')
        for name, digest in m['outputs'].items():
            require(sha(path/name) == digest, name)
    rows = read_csv(path/'evaluation/episodes.csv')
    curve = read_csv(path/'evaluation/curve.csv')
    if final:
        require(len(rows) == EPISODES and sum(int(r['length']) for r in rows) == m['control_steps']
                and m['control_steps'] <= EPISODES*500 and len(curve) == 50, 'episode budget mismatch')
        require(m['actor_updates'] == 49000 and m['critic_updates'] == 490000
                and m['stage_steps'] == m['replay_added'] == STEPS, 'training budget mismatch')
    schedule = sorted([*range(0,limit+1,INTERVAL), *(10000+10*u for u in EARLY)])
    selected = [r for r in curve if int(r['step']) in schedule]
    require([(int(r['step']),r['task']) for r in selected] == [(s,k) for s in schedule for k in 'AB'],
            'incomplete evaluation schedule')
    prev, out = {}, []
    for r in selected:
        step, task = int(r['step']), r['task']
        seeds = SEEDS if step % INTERVAL == 0 else SHORT
        batch = [x for x in rows if int(x['step']) == step and x['task'] == task]
        require(tuple(int(x['reset_seed']) for x in batch) == seeds, 'reset seeds')
        require(r['panel'] == ('full' if seeds == SEEDS else 'early'), 'panel name')
        for x in batch:
            healthy = (x['terminated']=='False' and x['truncated']=='True' and int(x['length'])==500)
            success = (healthy and float(x['mean_abs_speed_error_mps']) <= .3
                       and float(x['distance_m']) >= (3.75 if task=='A' else 7.5))
            require(str(healthy) == x['healthy_full'] and str(success) == x['base_success'], 'task gate mismatch')
        hits = {int(x['reset_seed']) for x in batch if x['base_success']=='True'}
        ret = mean(float(x['weighted_return']) for x in batch)
        require(len(hits) == int(r['success_count']) and abs(ret-float(r['mean_weighted_return'])) < 1e-7,
                'episode aggregation mismatch')
        key = (r['panel'],task)
        old = prev.get(key, hits)
        if not step:
            prev['early',task] = hits.intersection(SHORT)
        out.append(dict(branch=path.name, **r, lost=len(old-hits), gained=len(hits-old),
                        delta=len(hits)-len(old)))
        prev[key] = hits
    for a,b in zip(out[::2], out[1::2]):
        gap = float(b['mean_speed_mps']) - float(a['mean_speed_mps'])
        expected = '' if a['panel']=='early' else str(gap >= .5 and min(int(x['success_count']) for x in (a,b)) >= 26)
        require(a['joint_pass']==b['joint_pass']==expected, 'joint gate mismatch')
    updates = [r for r in read_csv(path/'train/updates.csv') if int(r['step']) <= limit]
    require([int(r['step']) for r in updates] == list(range(10010,limit+1,10)), 'actor update gap')
    diag = [r for r in read_csv(path/'train/diagnostics.csv') if int(r['step']) <= limit]
    require([int(r['step']) for r in diag] == list(range(5000,limit+1,5000)), 'diagnostic gap')
    for r in diag:
        end = int(r['step'])
        window = updates[max(0,(end-15000)//10):max(0,(end-10000)//10)]
        for name in ('action_rms','parameter_l2','sensitivity','actor_grad'):
            valid = [x for x in window if x[name]]
            peak = max(valid,key=lambda x:float(x[name])) if valid else None
            r[name+'_max'] = peak[name] if peak else ''
            r[name+'_peak_step'] = peak['step'] if peak else ''
        r['branch'] = path.name
    if final:
        with (path/'train/units.csv').open() as f:
            count = 0
            for i, unit in enumerate(csv.DictReader(f)):
                require(int(unit['step'])==(i//512+1)*5000 and int(unit['layer'])==i%512//256+1
                        and int(unit['unit'])==i%256, 'unit coverage mismatch')
                count += 1
            require(count == 512*STEPS//5000, 'incomplete unit records')
        for task in 'AB':
            require(trajectory([r for r in out if r['task']==task]) == m['results'][task], 'trajectory mismatch')
    return out, diag


def plot(rows, specs, limit, file, title, subtitle):
    fig, axes = plt.subplots(2,2,figsize=(11,7.5))
    fig.subplots_adjust(left=.08,right=.97,bottom=.09,top=.84,hspace=.47,wspace=.25)
    header(fig, title, subtitle)
    for ax,(task,field,label) in zip(axes.flat,specs):
        for i,b in enumerate(('AA','AB')):
            series = [r for r in rows if r['branch']==b and r.get('task')==task and r[field]!='']
            x = [int(r['step'])/1000 for r in series]
            y = [float(r[field]) for r in series]
            ax.plot(x,y, color=THEMES['light']['colors'][i],lw=1.7,ls='--' if i else '-',
                    marker=('s','o')[i] if task else None,markersize=5 if i else 7,
                    label=f"{b}  {y[-1]:.3g}")
        if field=='success_count':
            ax.axhline(26,ls=':',color='#666666',lw=1)
            ax.set_ylim(-2,34)
            ax.set_yticks([0,8,16,26,32])
        ax.set_title(label,loc='left',fontsize=11,pad=8)
        ax.set_xlim(-limit/50000,limit/980)
        ax.grid(axis='y')
        ax.set_axisbelow(True)
        ax.legend(loc='upper left',bbox_to_anchor=(0,-.105),frameon=False,ncol=2,fontsize=9)
    fig.savefig(file,dpi=125)
    plt.close(fig)


def early_plot(source, output):
    fig, axes = plt.subplots(2,2,figsize=(11,7.5))
    fig.subplots_adjust(left=.08,right=.97,bottom=.09,top=.84,hspace=.47,wspace=.25)
    header(fig, 'The first ten actor updates   /   seed 202',
           'Top: observed at every update. Bottom: only at 0, 1 and 10, on the same eight resets. No interpolation between evaluations.')
    table = []
    specs = [('parameter_l2','Parameter change per update, L2'), ('drift_rms','A action drift from parent, RMS'),
             ('hits','A successes / 8'), ('ret','A mean return')]
    for i,b in enumerate(('AA','AB')):
        with (source/b/'train/updates.csv').open() as f:
            reader = csv.DictReader(f)
            updates = [next(reader) for _ in range(10)]
        episodes = read_csv(source/b/'evaluation/episodes.csv')
        series = []
        for n in range(11):
            batch = [r for r in episodes if int(r['update'])==n and r['task']=='A' and int(r['reset_seed']) in SHORT]
            require(len(batch)==(8 if n in (0,1,10) else 0), 'early observations')
            series.append(dict(branch=b, update=n, parameter_l2=updates[n-1]['parameter_l2'] if n else None,
                               drift_rms=updates[n-1]['drift_rms'] if n else 0.,
                               hits=sum(r['base_success']=='True' for r in batch) if batch else None,
                               ret=mean(float(r['weighted_return']) for r in batch) if batch else None))
        table.extend(series)
        for ax,(key,title) in zip(axes.flat,specs):
            x,y = zip(*[(r['update'],float(r[key])) for r in series if r[key] is not None])
            line = ('--' if i else '-') if key in ('parameter_l2','drift_rms') else 'none'
            ax.plot(x,y,color=THEMES['light']['colors'][i],ls=line,marker='o' if i else 's',
                    lw=1.7,markersize=5 if i else 8,label=f'{b} at 10   {y[-1]:.3g}')
            ax.set_title(title,loc='left',fontsize=11,pad=8)
            ax.set_xticks(range(11))
            ax.set_xlim(-.4,10.4)
            if key=='hits':
                ax.set_ylim(-.6,8.6)
            ax.grid(axis='y')
            ax.legend(loc='upper left',bbox_to_anchor=(0,-.105),frameon=False,ncol=2,fontsize=9)
    fig.savefig(output/'early.png',dpi=125)
    plt.close(fig)
    write_csv(output/'early.csv', table)


def snapshot_table(source, rows):
    import torch
    from cmorl.hopper_phase2b import load_actor_from_snapshot
    from cmorl.mo_hopper_v2 import task_preference
    from cmorl.hopper_switch import layer_distances, rms

    torch.set_num_threads(1)
    obs = torch.load(source/'aa_training_obs.pt', map_location='cpu', weights_only=True)
    require(obs.shape == (256,11), 'unexpected fixed observations')
    prefs = [torch.as_tensor(task_preference(k)).repeat(len(obs),1) for k in 'AB']
    result = []
    origin = None
    with torch.no_grad():
        for r in rows:
            if r['task'] != 'A':
                continue
            step = int(r['step'])
            path = source/r['branch']/'snapshots'/f'step_{step:06d}.pt'
            actor, state = load_actor_from_snapshot(path)
            require(state['stats']['env_steps'] == step and state['tasks'] == [r['branch'][1]], 'snapshot mismatch')
            weights = list(actor.parameters())
            if origin is None:
                origin = weights
                parent_norm = sum(float((x*x).sum()) for x in weights)**.5
                parent_a = actor(obs,prefs[0])
            if not step:
                require(all(torch.equal(x,y) for x,y in zip(weights,origin)), 'different initial actors')
            a,b = [actor(obs,p) for p in prefs]
            widths = actor.action_high - actor.action_low
            distances = layer_distances(actor,origin)
            result.append(dict(branch=r['branch'],step=step,update=r['update'],
                               relative_l2=sum(x*x for x in distances)**.5/parent_norm,
                               hidden1_l2=distances[0], hidden2_l2=distances[1], output_l2=distances[2],
                               A_drift=rms((a-parent_a)/widths),AB_action_gap=rms((a-b)/widths),
                               A_successes=r['success_count'],panel=r['panel']))
    return result


def run(source, output, limit=None, trusted_snapshots=False):
    final = limit is None
    if final:
        limit = STEPS
    require(0 < limit <= STEPS and limit % INTERVAL == 0 and not output.exists(), 'invalid limit or output')
    manifest = json.loads((source/'manifest.json').read_text())
    if final:
        require(manifest['status']=='completed' and manifest['episodes']==2*EPISODES
                and manifest['train_steps']==2*STEPS, 'not a complete pair')
        for name, digest in manifest['outputs'].items():
            require(sha(source/name)==digest, name)
    rows, diag = [], []
    for name in ('AA','AB'):
        r, d = paired(source/name,limit,final)
        rows.extend(r)
        diag.extend(d)
    if trusted_snapshots:
        require(final, 'snapshot inspection requires completed manifests')
        snapshots = snapshot_table(source, rows)
    output.mkdir(parents=True)
    if trusted_snapshots:
        write_csv(output/'snapshots.csv', snapshots)
    write_csv(output/'paired.csv', rows)
    write_csv(output/'windows.csv', diag)
    style(THEMES['light'])
    early_plot(source, output)
    tag = ('Final' if final else 'Interim') + f'   /   {limit//1000}k stage steps   /   seed 202'
    plot([r for r in rows if r['panel']=='full'], [
        ('A','success_count','A    Old skill: successes / 32'),('B','success_count','B    New skill: successes / 32'),
        ('A','mean_weighted_return','A    Mean return'),('B','mean_weighted_return','B    Mean return')],
        limit,output/'behavior.png',tag,
        'Stage steps (thousands). Dotted line: 26 successes. AA continues A; AB switches to B. Legends show latest values.')
    plot(diag,[(None,'parameter_l2_max','Largest actor step, L2'),(None,'action_rms_max','Largest one-step action change, RMS'),
               (None,'drift_rms','Action drift from parent, RMS'),(None,'cancellation','Layer 2 cancellation ratio')],
         limit,output/'stability.png',tag,
         'Stage steps (thousands). 5k windows; actions on 256 fixed A training states, normalized by joint range. Legends show latest values.')
    print('verified',len(rows),'panel rows,',len(diag),'windows;',output)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--through', type=int, help='Interim only. Omit for full hash and budget checks.')
    p.add_argument('--trusted-snapshots', action='store_true', help='Deserialize local trusted Phase 2B snapshots.')
    args = p.parse_args()
    run(args.source,args.output,args.through,args.trusted_snapshots)
