"""Render static training, adaptation, and Adam figures from analyze_ftn_wide tables."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager


INK, MUTED, GRID = '#192737', '#435567', '#dce2e9'
BLUE, ORANGE = '#146BB1', '#B74719'
STYLES = [(BLUE,'-','o'), (ORANGE,'--','s')]


def read(root, table):
    with (root/f'{table}.csv').open() as f:
        return [{k:float(v) if k not in ('branch','mode') else v for k,v in row.items()} for row in csv.DictReader(f)]


def clean(ax, title, ylabel, xlabel):
    ax.set_title(title, loc='left', pad=12, fontsize=14, color=INK)
    ax.set_ylabel(ylabel, labelpad=8)
    ax.set_xlabel(xlabel, labelpad=8)
    ax.spines[['right','top','left']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=GRID, linewidth=.7)
    ax.tick_params(length=0, pad=6)


def save(fig, root, filename, title, note, labels):
    fig.subplots_adjust(left=.091,right=.972,top=.75,bottom=.21,wspace=.27,hspace=.53)
    fig.text(.045,.948,title,fontsize=19,va='top',color=INK)
    fig.text(.045,.871,note,fontsize=11,va='top',color=MUTED)
    if labels:
        handles=[plt.Line2D([0],[0],color=c,ls=ls,marker=mk,ms=8,mec='white',mew=1.2,lw=2.2) for c,ls,mk in STYLES]
        fig.legend(handles,labels,ncols=2,loc='lower center',bbox_to_anchor=(.5,.012),frameon=False,fontsize=11,handlelength=3.4,columnspacing=4)
    for ext in ('png','pdf','svg'):
        fig.savefig(root/f'{filename}.{ext}',dpi=155,facecolor='white')
    plt.close(fig)


def line(ax, x, y, slot, markevery=1):
    c,ls,mk=STYLES[slot]
    ax.plot(x,y,ls=ls,color=c,lw=2.2,marker=mk,ms=8,mec='white',mew=1.2,markevery=markevery)


def training(root, seeds, prefix):
    rows=read(root,'policies')
    fig,axs=plt.subplots(2,1,figsize=(12,8.7))
    for i,(field,title) in enumerate([('current','A    当前阶段的目标对'),('old','B    始终评价第一对目标 · 蛋白质与碳水')]):
        ax=axs[i]
        clean(ax,title,'平均 regret  ·  越低越好','累计环境步数（万）' if i else '')
        for s in range(1,6):
            rs=[v for v in rows if v['stage']==s]
            x=sorted({v['step'] for v in rs})
            ys=[[v[field] for v in rs if v['step']==u] for u in x]
            xx=[u/1e4 for u in x]
            ax.fill_between(xx,list(map(min,ys)),list(map(max,ys)),color=STYLES[i][0],alpha=.13,linewidth=0)
            line(ax,xx,list(map(mean,ys)),i,markevery=[0,10])
            if s>1:
                ax.axvline(xx[0],color=GRID,lw=1,ls=':')
        ax.set_xticks(range(0,51,10))
        ax.set_xlim(-.6,50.6)
        ax.set_ylim(bottom=0)
    detail = '阴影为种子最小值至最大值。' if len(seeds)>1 else '单种子，不估计误差带。'
    save(fig,root,'training','FTN-7    新目标适应与旧偏好保持',prefix+'   |   各段单独连线，圆点和方块标示切换前后。'+detail,
         ['当前目标对','固定的第一对目标'])


def adam(root,seeds,prefix):
    pairs=[r for r in read(root,'paired') if r['mode']=='adam']
    fig,axs=plt.subplots(1,2,figsize=(12,5.8))
    clean(axs[0],'A    两个阶段的全程平均误差','全程平均 MSE × 1,000','在线训练阶段')
    clean(axs[1],'B    每个种子的阶段变化','阶段 5 减阶段 1，MSE × 1,000','训练种子')
    axs[1].axhline(0,color=MUTED,lw=1)
    for n,b in enumerate(('keep','fresh')):
        rs=sorted([r for r in pairs if r['branch']==b],key=lambda r:r['seed'])
        y=[1000*mean(r[key] for r in rs) for key in ('early_average','late_average')]
        line(axs[0],[1,5],y,n)
        for x,v in zip([1,5],y):
            axs[0].annotate(f'{v:.2f}',(x,v),xytext=(-10 if x==1 else 10,0),textcoords='offset points',ha='right' if x==1 else 'left',va='center',color=INK,fontsize=11)
        c,ls,mk=STYLES[n]
        for r in rs:
            x=r['seed']+(-.1 if n==0 else .1);v=r['delta_average']*1000
            axs[1].plot([x,x],[0,v],color=c,ls=ls,lw=2)
            axs[1].plot(x,v,color=c,marker=mk,ms=9,mec='white',mew=1.2)
            axs[1].annotate(f'{v:+.2f}',(x,v),xytext=(-4 if n==0 else 4,9 if v>=0 else -16),textcoords='offset points',ha='right' if n==0 else 'left',fontsize=10)
    axs[0].set_xlim(-.4,6.4);axs[0].set_xticks([1,5]);axs[0].margins(y=.26)
    axs[1].set_xticks(seeds);axs[1].set_xlim(min(seeds)-.55,max(seeds)+.55);axs[1].margins(y=.26)
    save(fig,root,'adam','清零输出头后，保留共享层 Adam 有什么影响？',prefix+'   |   每个种子先平均三组教师。左图越低越好，右图负值表示后期拟合更快。',
         ['保留共享层 Adam','全部重置 Adam'])


def fitting(root,seeds,prefix):
    rows=read(root,'curves')
    fig,axs=plt.subplots(1,2,figsize=(12,5.8))
    for ax,stage in zip(axs,(1,5)):
        clean(ax,f'阶段 {stage}    清零输出头','平均 MSE（对数轴）' if stage==1 else '','隔离拟合更新次数')
        for i,b in enumerate(('keep','fresh')):
            ys=[[] for _ in range(1001)]
            for r in rows:
                if r['stage']==stage and r['branch']==b:
                    ys[int(r['u'])].append(r['mse'])
            line(ax,range(1001),list(map(mean,ys)),i,markevery=[0,10,20,50,100,200,500,1000])
        ax.set_xscale('symlog',linthresh=20)
        ax.set_xlim(-1,1120); ax.set_xticks([0,10,20,50,100,200,500,1000],['0','10','20','50','100','200','500','1000'])
        ax.set_yscale('log'); ax.set_ylim(1e-6,1)
        ax.set_yticks([10**(-i) for i in range(7)],['1','0.1','0.01','0.001','1e-4','1e-5','1e-6'])
    save(fig,root,'fitting','同样从零出发，拟合差距何时出现？',prefix+'   |   纵轴每格相差 10 倍，横轴在 20 步后按对数展开。面积指标用原始线性坐标计算。',
         ['保留共享层 Adam','全部重置 Adam'])


def controls(root,seeds,prefix):
    rows=read(root,'paired')
    fig,axs=plt.subplots(1,2,figsize=(12,5.8))
    for ax,title,keys,labels in [(axs[0],'A    直接拟合与预测增量',
            [('attribution','original'),('attribution','random_full'),('increment','original'),('increment','random_full')],
            ['原头\n直接','随机头\n直接','原头\n增量','随机头\n增量']),
            (axs[1],'B    清零头后拆开共享层状态',
            [('adam',k) for k in ('keep','v_step','other_v_step','step_only','fresh','frozen')],
            ['全留','去动量','交换\n二阶矩','只留\n计数','全重置','冻结\n共享层'])]:
        clean(ax,title,'全程平均 MSE × 1,000（对数轴）','')
        ax.set_yscale('log')
        for x,(mode,b) in enumerate(keys):
            rs=[r for r in rows if r['mode']==mode and r['branch']==b]
            y=[1000*mean(r[k] for r in rs) for k in ('early_average','late_average')]
            ax.plot([x-.085,x+.085],y,color=MUTED,lw=1.6)
            for i,v in enumerate(y):
                c,_,mk=STYLES[i];ax.plot(x+(-.085 if not i else .085),v,color=c,marker=mk,ms=9,mec='white',mew=1.2)
        ax.set_xticks(range(len(keys)),labels);ax.margins(x=.12,y=.19)
        lo, hi = ax.get_ylim()
        ticks = [v for v in (1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300) if lo <= v <= hi]
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(lambda value, _: f'{value:g}')
        ax.yaxis.set_minor_formatter(lambda value, _: '')
    save(fig,root,'controls','从输出头到优化器状态    快照对照',prefix+'   |   每个点为种子均值。左、右纵轴范围分别设置，同一列内比较阶段变化。',['阶段 1','阶段 5'])


def alignment(root, seeds, prefix):
    rows = read(root, 'paired')
    if not any(r['mode'] == 'alignment' for r in rows):
        return
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.8))
    clean(left, 'A    固定步数，清除旧动量', '全程平均 MSE × 1,000', '共享层二阶矩的处理方式')
    clean(right, 'B    保留全部共享层 Adam 状态', '各区间对全程平均 MSE 的贡献 × 1,000', '拟合更新区间')
    windows = ['area_0_20', 'area_20_100', 'area_100_500', 'area_500_1000']
    keep = [r for r in rows if (r['mode'], r['branch']) == ('adam', 'keep')]
    for i, stage in enumerate(('early', 'late')):
        c, ls, mk = STYLES[i]
        values = [mean(r[stage + '_average'] for r in rows if r['mode'] == 'alignment' and r['branch'] == b)
                  for b in ('v_step', 'shuffle_1', 'shuffle_2')]
        areas = [mean(r[stage + '_' + w] for r in keep) for w in windows]
        for ax, numbers in ((left, values), (right, areas)):
            for j, num in enumerate(numbers):
                x, y = j + (-.15 if i == 0 else .15), num * 1000
                ax.plot([x, x], [0, y], color=c, ls=ls, lw=2)
                ax.plot(x, y, color=c, marker=mk, ms=9, mec='white', mew=1.2)
                ax.annotate(f'{y:.2f}', (x, y), xytext=(-2 if i == 0 else 2, 9),
                            textcoords='offset points', ha='right' if i == 0 else 'left', fontsize=10)
    left.set_xticks(range(3), ['原位置', '打乱 1', '打乱 2'])
    right.set_xticks(range(4), ['0–20', '20–100', '100–500', '500–1,000'])
    for ax, size in ((left, 3), (right, 4)):
        ax.set_xlim(-.55, size-.45)
        ax.set_ylim(0, ax.get_ylim()[1]*1.18)
    save(fig, root, 'alignment', '二阶矩的位置与拟合误差',
         prefix+'   |   左图只打乱每个张量内部的位置。右图各段均除以 1,000，四段之和等于全程均值。', ['阶段 1', '阶段 5'])


def plot(root):
    for name in ('Hiragino Sans GB','PingFang SC','Noto Sans CJK SC','Microsoft YaHei','STHeiti'):
        if name in {font.name for font in font_manager.fontManager.ttflist}:
            break
    else:
        raise RuntimeError('A Chinese font is required')
    seeds=sorted({int(r['seed']) for r in read(root,'paired')})
    prefix=f'宽 512   /   {len(seeds)} 个训练种子'
    with plt.rc_context({'font.family':[name,'DejaVu Sans'],'font.size':10,'text.color':INK,
                         'axes.labelcolor':MUTED,'axes.edgecolor':GRID,'xtick.color':MUTED,
                         'ytick.color':MUTED,'axes.unicode_minus':False,'svg.fonttype':'path'}):
        for figure in (training, adam, fitting, controls, alignment):
            figure(root,seeds,prefix)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    plot(parser.parse_args().directory)
