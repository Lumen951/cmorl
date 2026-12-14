"""Audit completed norm controls, export paired tables, and plot observed results."""
import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import tomllib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

from cmorl.analysis import write_table
from cmorl.tracking import config_digest


BRANCHES = ('v_step', 'shuffle_1', 'shuffle_2', 'matched_1', 'matched_2')
INK, MUTED, GRID = '#192737', '#435567', '#dce2e9'
STYLES = (('#146BB1', '-', 'o'), ('#B74719', '--', 's'))


def audit(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    config = tomllib.loads((root / 'config.resolved.toml').read_text())
    assert manifest['status'] == 'completed' and config_digest(config) == manifest['config_sha256']
    for a in manifest['artifacts']:
        with (root / a['path']).open('rb') as handle:
            digest = sha256()
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(chunk)
        assert digest.hexdigest() == a['sha256'], root / a['path']
    return manifest, config


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def analyze(parent, output):
    fits, curves, provenance, errors = [], [], [], []
    source_code = None
    panels = {}
    for seed in (1, 2, 3):
        root = parent / f'ftn7-wide-norm-20261214-s{seed}'
        m, c = audit(root)
        base = parent / f'ftn7-wide-20261214-none-s{seed}'
        bm, bc = audit(base)
        alignment = parent / f'ftn7-wide-alignment-20261214-s{seed}'
        am, ac = audit(alignment)
        spec = c['norm_probe']
        assert not m['code']['dirty'] and c['seed'] == seed
        if source_code is None:
            source_code = m['source_files']
        assert m['source_files'] == source_code
        expected = dict(bc, recording=dict(bc['recording'], checkpoints=False, tensorboard=False))
        assert {k:v for k,v in c.items() if k != 'norm_probe'} == expected
        assert spec['source'] == bm['run_id'] and spec['source_config'] == bm['config_sha256']
        assert spec['source_manifest'] == sha256((base / 'manifest.json').read_bytes()).hexdigest()
        assert spec['conditions'] == list(BRANCHES) and spec['stages'] == [1, 5]
        assert spec['teachers'] == [271828, 271829, 271830]
        assert spec['permutations'] == {'shuffle_1':72401, 'shuffle_2':72402}
        checkpoints = {a['path']:a['sha256'] for a in bm['artifacts']}
        reference = {(r['stage_index']+1,r['teacher']): r for r in
                     map(json.loads,(alignment/'evaluation/diagnostics.jsonl').read_text().splitlines())}
        seen = set()
        for r in map(json.loads, (root / 'evaluation/diagnostics.jsonl').read_text().splitlines()):
            stage, teacher = r['stage_index'] + 1, r['teacher']
            assert (stage,teacher) not in seen
            seen.add((stage,teacher))
            assert r['checkpoint_sha256'] == checkpoints[f'checkpoints/stage-{stage-1:02}.pt']
            assert r['panel'] == panels.setdefault(teacher,r['panel']) == reference[stage,teacher]['panel']
            assert set(r['branches']) == set(BRANCHES)
            assert len({(b['initial_weights_sha256'], b['initial_loss']) for b in r['branches'].values()}) == 1
            for branch,b in r['branches'].items():
                values = [b['initial_loss'], *b['per_update_loss']]
                assert len(values) == 1001 and all(math.isfinite(v) and v >= 0 for v in values)
                average = sum((a+z)/2 for a,z in zip(values,values[1:])) / 1000
                late = sum((a+z)/2 for a,z in zip(values[500:],values[501:])) / 500
                assert math.isclose(average, b['time_average_loss'],rel_tol=1e-12)
                if branch in ('v_step','shuffle_1','shuffle_2'):
                    old = reference[stage,teacher]['branches'][branch]
                    assert all(b[k] == old[k] for k in ('initial_weights_sha256','initial_optimizer_sha256','initial_loss','per_update_loss'))
                fits.append(dict(seed=seed,stage=stage,teacher=teacher,branch=branch,
                                 average=average,late=late,final=values[-1]))
                curves.extend(dict(seed=seed,stage=stage,teacher=teacher,branch=branch,u=u,mse=v)
                              for u,v in enumerate(values))
        assert seen == {(s,t) for s in (1,5) for t in spec['teachers']}
        grouped = defaultdict(list)
        for row in read(root/'evaluation/movements.csv'):
            key = (int(row['stage']),int(row['teacher']),row['branch'],row['group'])
            grouped[key].append(row)
        assert len(grouped) == 60
        for (stage,teacher,branch,group),rs in grouped.items():
            assert branch in ('matched_1','matched_2')
            assert [int(v['update']) for v in rs] == list(range(1,1001))
            for v in rs:
                n,a,e = (float(v[k]) for k in ('native_l2','actual_l2','absolute_error'))
                assert abs(abs(a-n)-e) < 1e-15
                assert e <= spec['atol'] + spec['rtol']*n
            positive = [v for v in rs if float(v['native_l2']) > 0]
            large = [v for v in positive if float(v['native_l2']) >= 1e-5]
            errors.append(dict(seed=seed,stage=stage,teacher=teacher,branch=branch,group=group,
                               max_absolute=max(float(v['absolute_error']) for v in rs),
                               max_relative=max(float(v['absolute_error'])/float(v['native_l2']) for v in positive),
                               max_relative_at_least_1e5=max((float(v['absolute_error'])/float(v['native_l2']) for v in large),default=0),
                               n_relative_over_half_percent=sum(float(v['absolute_error']) > .005*float(v['native_l2']) for v in positive),
                               n_positive=len(positive), n_below_1e5=len(positive)-len(large),
                               mean_proposed_to_native=mean(float(v['proposed_l2'])/float(v['native_l2']) for v in positive)))
        provenance.append(dict(seed=seed,run=root.name,seconds=m['wall_seconds'],**m['code']))
    paired=[]
    for seed in (1,2,3):
        for branch in BRANCHES:
            early = [v for v in fits if (v['seed'],v['stage'],v['branch'])==(seed,1,branch)]
            late = [v for v in fits if (v['seed'],v['stage'],v['branch'])==(seed,5,branch)]
            paired.append(dict(seed=seed,branch=branch,**{f'{age}_{metric}':mean(v[metric] for v in data)
                              for age,data in (('early',early),('late',late)) for metric in ('average','late','final')}))
    output.mkdir(parents=True,exist_ok=False)
    for name,data in (('fits',fits),('curves',curves),('paired',paired),('norm_errors',errors),('provenance',provenance)):
        write_table(output/f'{name}.csv',data)
    return fits,curves,paired


def clean(ax,title,ylabel,xlabel):
    ax.set_title(title,loc='left',pad=12,fontsize=13,color=INK)
    ax.set_ylabel(ylabel,labelpad=8); ax.set_xlabel(xlabel,labelpad=8)
    ax.spines[['right','top','left']].set_visible(False)
    ax.grid(axis='y',color=GRID,lw=.7);ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)


def save(fig,root,name,title,note,labels):
    fig.text(.055,.965,title,fontsize=19,va='top',color=INK)
    fig.text(.055,.90,note,fontsize=10,va='top',color=MUTED)
    handles=[plt.Line2D([0],[0],color=c,ls=ls,marker=mk,ms=8,lw=2.2,mec='white',mew=1.2)
             for c,ls,mk in STYLES]
    fig.legend(handles,labels,ncols=2,loc='lower center',bbox_to_anchor=(.5,.015),frameon=False)
    for ext in ('png','pdf','svg'):
        fig.savefig(root/f'{name}.{ext}',dpi=155,facecolor='white')
    plt.close(fig)


def plot(output,fits,curves,paired):
    for font in ('Hiragino Sans GB','PingFang SC','Noto Sans CJK SC','Microsoft YaHei','STHeiti'):
        if font in {f.name for f in font_manager.fontManager.ttflist}:
            break
    else:
        raise RuntimeError('A Chinese font is required')
    with plt.rc_context({'font.family':[font,'DejaVu Sans'],'font.size':10,'text.color':INK,
                         'axes.labelcolor':MUTED,'xtick.color':MUTED,'ytick.color':MUTED,
                         'axes.edgecolor':GRID,'axes.unicode_minus':False,'svg.fonttype':'path'}):
        fig,axs=plt.subplots(1,2,figsize=(12,6))
        fig.subplots_adjust(left=.08,right=.97,top=.73,bottom=.23,wspace=.35)
        clean(axs[0],'A    全程平均误差','平均 MSE × 1,000 · 越低越好','共享层二阶矩的处理')
        clean(axs[1],'B    匹配组相对原位置组的改善','全程误差降低百分比 · 正值为改善','独立在线训练种子')
        for i,stage in enumerate((1,5)):
            c,ls,mk=STYLES[i]
            for x,branch in enumerate(BRANCHES):
                y=1000*mean(v['average'] for v in fits if v['stage']==stage and v['branch']==branch)
                xx=x+(-.14 if i==0 else .14)
                axs[0].plot([xx,xx],[0,y],color=c,ls=ls,lw=2)
                axs[0].plot(xx,y,color=c,marker=mk,ms=9,mec='white',mew=1.2)
                axs[0].annotate(f'{y:.2f}',(xx,y),xytext=(-2 if i==0 else 2,10),textcoords='offset points',ha='right' if i==0 else 'left',fontsize=9)
            values=[]
            for seed in (1,2,3):
                native=mean(v['average'] for v in fits if (v['seed'],v['stage'],v['branch'])==(seed,stage,'v_step'))
                matched=mean(v['average'] for v in fits if v['seed']==seed and v['stage']==stage and v['branch'].startswith('matched_'))
                values.append(100*(1-matched/native))
            axs[1].plot([seed + (-.07 if i==0 else .07) for seed in (1,2,3)],values,color=c,ls='None',marker=mk,ms=9,mec='white',mew=1.2)
        axs[0].set_xticks(range(5),['原位置','打乱 1','打乱 2','匹配 1','匹配 2'])
        axs[0].set_ylim(0,15);axs[0].set_xlim(-.55,4.55)
        axs[1].axhline(0,color=MUTED,lw=1);axs[1].set_xticks([1,2,3]);axs[1].set_xlim(.7,3.3);axs[1].set_ylim(-10,32)
        save(fig,output,'norm-summary','步幅匹配后，后期仍有拟合收益',
             '宽 512 / 3 个在线训练种子。每个种子先平均三位教师；右图另平均两种排列。\n匹配参照使用当前打乱组的参数和梯度，不是独立原位置组的整条步长序列。',['阶段 1','阶段 5'])
        fig,axs=plt.subplots(3,2,figsize=(12,12))
        fig.subplots_adjust(left=.09,right=.97,top=.82,bottom=.12,hspace=.55,wspace=.3)
        for row,branch in enumerate(('shuffle_1','matched_1','matched_2')):
            for col,stage in enumerate((1,5)):
                ax=axs[row,col]
                label={'shuffle_1':'未匹配 · 排列 1','matched_1':'已匹配 · 排列 1','matched_2':'已匹配 · 排列 2'}[branch]
                clean(ax,f'阶段 {stage} / {label}','MSE（对数轴）' if col==0 else '','拟合更新次数')
                for i,b in enumerate(('v_step',branch)):
                    grouped=defaultdict(list)
                    for v in curves:
                        if (v['stage'],v['branch'])==(stage,b):
                            grouped[v['u']].append(v['mse'])
                    c,ls,mk=STYLES[i]
                    ax.plot(range(1001),[mean(grouped[u]) for u in range(1001)],color=c,ls=ls,marker=mk,ms=8,lw=2.2,mec='white',mew=1.2,markevery=[0,20,100,500,1000])
                ax.set_xscale('symlog',linthresh=20);ax.set_xticks([0,20,100,500,1000],['0','20','100','500','1000'])
                ax.set_xlim(-1,1120);ax.set_yscale('log');ax.set_ylim(1e-6,1)
                ax.set_yticks([1,.01,.0001,.000001],['1','0.01','1e-4','1e-6'])
        save(fig,output,'norm-curves','匹配步幅后，差距出现在学习曲线的哪里？',
             '每条线平均三个训练种子与三位教师。前 20 步横轴线性，之后为对数；面积指标在线性更新坐标上计算。\n每行橙线对应标题中的一种处理。合成目标拟合，不代表新奖励策略表现。',['原位置二阶矩','本行的置换处理'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,default=Path('runs'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    data=analyze(args.parent,args.output)
    plot(args.output,*data)
    print(args.output, 'verified fits:',len(data[0]))
