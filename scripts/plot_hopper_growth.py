"""Audit and render the fixed, one-shot and growing A -> B comparison."""
import argparse
import json
from pathlib import Path
from statistics import mean

from scripts.analyze_hopper_switch import paired, plt, read_csv, write_csv, THEMES, style, header, require, sha
from scripts.probe_hopper_growth import BASE, ROOT, LONG_RUN, BRANCHES, ARMS, GRID, branch

EARLY_DIR = ROOT/'runs/hopper-growth-early-v2-s202-20261230'
GRID_DIR = ROOT/'runs/hopper-growth-grid-s202-20261230'
FINAL_DIR = ROOT/'runs/hopper-growth-final-s202-20261230'
COLORS = ['#257de0','#f47230','#00846e','#9747bc','#985019']


def audit(path):
    m = json.loads((path/'manifest.json').read_text())
    require(m['status']=='completed',str(path))
    for file,h in m['outputs'].items():
        require(sha(path/file)==h,file)
    return m


def draw(file, rows, specs, title, subtitle, x='step', names=BRANCHES[:-1]):
    fig,axes = plt.subplots(2,2,figsize=(12,8))
    fig.subplots_adjust(left=.075,right=.97,bottom=.105,top=.84,hspace=.52,wspace=.22)
    header(fig,title,subtitle)
    for ax,(task,key,label) in zip(axes.flat,specs):
        for j,k in enumerate(names):
            series = [r for r in rows if r['branch']==k and r.get('task')==task and r[key] not in (None,'')]
            xs = [float(r[x])/(1000 if x=='step' else 1) for r in series]
            ys = [float(r[key]) for r in series]
            ax.plot(xs,ys,color=COLORS[j],ls=['-','--','-.',':',(0,(4,2,1,2))][j],lw=1.85,
                    marker='so^DX'[j],markersize=[8,7,6,5,6][j],markevery=1 if len(xs)<=25 else 6,
                    markeredgewidth=1,markerfacecolor='none' if j in (0,1,4) else COLORS[j],
                    label=f'{k}   {ys[-1]:.3g}')
        if key=='success_count':
            ax.axhline(26,ls=':',lw=1,color='#666666')
            ax.set_yticks([0,8,16,26,32]); ax.set_ylim(-2,34)
        if key=='A_hits':
            ax.set_ylim(-.65,8.65)
        if x=='update':
            ax.set_xticks(range(11))
        if x=='weight_B':
            ax.set_xticks([0,.25,.5,.75,1])
        ax.grid(axis='y'); ax.set_axisbelow(True)
        ax.set_title(label,loc='left',fontsize=11,pad=8)
        ax.legend(loc='upper left',bbox_to_anchor=(0,-.107),frameon=False,ncol=3 if len(names)>4 else 2,
                  fontsize=8.5,handlelength=2.1,columnspacing=1.45)
    fig.savefig(file,dpi=125)
    plt.close(fig)


def rescore(grid, panels):
    """Hold the scoring preference fixed while varying the policy's input."""
    summary = []
    for k in BRANCHES[:-1]:
        data = [r for r in grid if r['branch']==k]
        by_w = {w:[r for r in data if float(r['weight_B'])==w] for w in GRID}
        for w, batch in by_w.items():
            require([int(r['seed']) for r in batch]==list(range(10000,10032)), 'bad reset pairing')
            if w in (0,1):
                original = [r for r in panels if r['branch']==k and int(r['step'])==500000 and r['task']=='AB'[int(w)]]
                require(len(original)==1 and abs(float(original[0]['mean_weighted_return'])-
                        mean(float(r['utility']) for r in batch))<1e-6,'grid vs main endpoint')
            def score(rows):
                return mean(.5*((1-w)*float(r['slow'])+w*float(r['fast'])+float(r['energy'])) for r in rows)
            actual = score(batch)
            require(abs(actual-mean(float(r['utility']) for r in batch))<1e-6,'utility mismatch')
            summary.append(dict(branch=k,weight_B=w,requested=actual,always_A=score(by_w[0]),
                                always_B=score(by_w[1]),gain_vs_A=actual-score(by_w[0]),
                                gain_vs_B=actual-score(by_w[1])))
    return summary


def run(out,limit):
    require(not out.exists() and 25000<=limit<=500000 and limit%25000==0,'new path, complete 25k interval')
    final = limit==500000
    audit(EARLY_DIR); audit(GRID_DIR)
    if final:
        audit(LONG_RUN); audit(BASE); audit(FINAL_DIR)
    out.mkdir(parents=True)
    style(THEMES['light'])
    rows,diag = [],[]
    for k in BRANCHES[:-1]:
        path = branch(k) if k in ARMS else BASE/k
        # The baseline reader expects a fixed 512 unit rows per window. Audit variable width here.
        m = audit(path) if final else None
        panels,windows = paired(path,limit,False)
        if final:
            require(m['stage_steps']==m['replay_added']==500000 and m['actor_updates']==49000 and
                    m['critic_updates']==490000 and m['episodes']==1408 and len(panels)==50,'budget')
            from cmorl.hopper_switch import trajectory
            for task in 'AB':
                require(trajectory([r for r in panels if r['task']==task])==m['results'][task],'trajectory')
            growth = read_csv(path/'train/growth.csv') if k in ARMS else []
            units = read_csv(path/'train/units.csv')
            expected = [(step,layer,u) for step in range(5000,500001,5000)
                        for layer in (1,2) for u in range(max([256]+[int(r['width']) for r in growth if int(r['step'])<step]))]
            require([(int(r['step']),int(r['layer']),int(r['unit'])) for r in units]==expected,'unit coverage')
            if k in ARMS:
                for n in range(11):
                    file = path/f'micro/{n}.pt'
                    require(sha(file)==json.loads((EARLY_DIR/'lock.json').read_text())['inputs'][str(file.relative_to(ROOT))], 'micro changed')
        for r in panels+windows:
            r['branch']=k
        rows.extend(panels); diag.extend(windows)
    write_csv(out/'paired.csv',rows); write_csv(out/'windows.csv',diag)
    title = ('Final' if final else 'Interim')+f'    /    {limit//1000}k stage steps    /    seed 202'
    draw(out/'behavior.png',[r for r in rows if r['panel']=='full'],[
         ('A','success_count','A    Old skill: successes / 32'),('B','success_count','B    New skill: successes / 32'),
         ('A','mean_weighted_return','A    Mean return'),('B','mean_weighted_return','B    Mean return')],title,
         'Stage steps (thousands). Dotted line at 26 successes. AA keeps A; AB, Direct and AGN train B. Legends show latest values.')
    draw(out/'stability.png',diag,[(None,'parameter_l2_max','Largest actor step, L2'),
         (None,'action_rms_max','Largest one-step action change, RMS'),(None,'drift_rms','Action drift from parent, RMS'),
         (None,'cancellation','Layer 2 cancellation ratio')],title,
         'Stage steps (thousands). 5k windows; 256 fixed A states. Parameter counts differ; action changes use the same joint ranges.')
    early = read_csv(EARLY_DIR/'early.csv')
    require(len(early)==55,'early schedule')
    write_csv(out/'early.csv',early)
    draw(out/'early.png',early,[(None,'parameter_l2','Parameter change per update, L2'),
         (None,'drift_rms','A action drift from parent, RMS'), (None,'A_hits','A successes / 8'),
         (None,'A_return','A mean return')],'The first ten actor updates    /    seed 202',
         'Every integer is measured on the same eight resets. Zero is after any growth. Frozen8 trains only added connections. Legends show update 10.',
         'update',BRANCHES)
    for src,stage,n,names in [(GRID_DIR,'update 10',8,BRANCHES)]+([(FINAL_DIR,'500k',32,BRANCHES[:-1])] if final else []):
        grid = read_csv(src/'grid.csv')
        if n==32:
            write_csv(out/'rescored.csv',rescore(grid,rows))
        table = []
        for k in names:
            for w in GRID:
                group = [r for r in grid if r['branch']==k and float(r['weight_B'])==w]
                require([int(r['seed']) for r in group]==list(range(10000,10000+n)),'grid seeds')
                table.append(dict(branch=k,weight_B=w,**{key:mean(float(r[key]) for r in group)
                                                        for key in ('speed','utility','healthy','effort')}))
        stem = 'preferences' if n==32 else 'preferences-early'
        write_csv(out/f'{stem}.csv',table)
        draw(out/f'{stem}.png',table,[(None,'speed','Mean speed, m/s (all episodes)'),(None,'healthy','Healthy completion fraction'),
             (None,'utility','Mean utility at requested preference'),(None,'effort','Mean squared action cost per step')],
             f'Between A and B    /    {stage}    /    seed 202',f'Horizontal axis: B mixing weight. {n} resets per point. Speed includes short falls; read alongside completion. Legends show B.',
             'weight_B',names)
    print('checked',len(rows),'panel rows,',len(diag),'windows,',len(early),'early points')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--through',type=int,default=500000)
    args=p.parse_args()
    run(args.output,args.through)
