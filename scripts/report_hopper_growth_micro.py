"""Recompute parameter-block steps and matched rollback summaries without simulation."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from scripts.plot_hopper_growth import EARLY_DIR, BRANCHES, audit, read_csv, write_csv, require, sha, ROOT
from scripts.probe_hopper_growth import read_micro


@torch.no_grad()
def run(out):
    torch.set_num_threads(1)
    audit(EARLY_DIR)
    lock = json.loads((EARLY_DIR/'lock.json').read_text())
    for file,h in lock['inputs'].items():
        if file.endswith('.pt'):
            require(sha(ROOT/file)==h,'micro hash')
    base,_ = read_micro('AB',0)
    blocks = []
    for k in BRANCHES:
        prev,_ = read_micro(k,0)
        for n in range(1,11):
            actor,_ = read_micro(k,n)
            old_sq = total_sq = 0.
            for p,q,ref in zip(actor.parameters(),prev.parameters(),base.parameters(),strict=True):
                x = (p-q).double().square()
                old_sq += float(x[tuple(slice(0,size) for size in ref.shape)].sum())
                total_sq += float(x.sum())
            require(k!='Frozen8' or old_sq==0.,'frozen weights changed')
            blocks.append(dict(branch=k,update=n,old_l2=old_sq**.5,added_l2=max(0.,total_sq-old_sq)**.5))
            prev=actor
    table=[]
    for file,n in [('four',4),('rollback',10)]:
        data = read_csv(EARLY_DIR/(file+'.csv'))
        for k in BRANCHES[1:]:
            subset=[r for r in data if r['branch']==k]
            if not subset:
                continue
            selected=json.loads((EARLY_DIR/f"{k}-{'four' if n==4 else 'selection'}.json").read_text())['groups']
            for label,layer,ids in selected:
                for task in ('AB' if n==10 else 'A'):
                    group=[r for r in subset if r['variant']==label and int(r['weight_B'])==int(task=='B')]
                    require([int(r['seed']) for r in group]==list(range(10000,10008)),'paired seeds')
                    table.append(dict(branch=k,update=n,task=task,variant=label,layer=layer,units=ids,
                                      successes=sum(int(r['success']) for r in group),healthy=sum(int(r['healthy']) for r in group),
                                      speed=mean(float(r['speed']) for r in group),utility=mean(float(r['utility']) for r in group)))
    out.mkdir(parents=True)
    write_csv(out/'blocks.csv',blocks)
    write_csv(out/'rollback.csv',table)
    write_csv(out/'units-ab-four.csv',[r for r in read_csv(EARLY_DIR/'units.csv') if r['branch']=='AB' and r['update']=='4'])
    print('verified',len(blocks),'parameter steps and',len(table),'groups')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
