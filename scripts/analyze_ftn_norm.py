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


def second_step_allocation(grouped, seed, layers, panels):
    """At step two all branches still start at identical weights and gradients."""
    rows = []
    for stage, teacher in sorted(panels):
        for perm in (1, 2):
            for layer in layers:
                joint = grouped[stage, teacher, f'matched_{perm}', layer][1]
                w, b = [grouped[stage, teacher, f'split_{perm}', f'{layer}.{kind}'][1]
                        for kind in ('weight', 'bias')]
                for metric in ('native_l2', 'proposed_l2'):
                    combined = math.hypot(float(w[metric]), float(b[metric]))
                    if not math.isclose(combined, float(joint[metric]), rel_tol=1e-10, abs_tol=1e-15):
                        raise ValueError(f'Different second-step proposal for {layer}, {metric}')
                rows.append(dict(seed=seed, stage=stage, teacher=teacher, permutation=perm, layer=layer,
                                 native_weight=float(w['native_l2']), native_bias=float(b['native_l2']),
                                 joint_weight_before_rounding=float(w['proposed_l2'])*float(joint['scale']),
                                 joint_bias_before_rounding=float(b['proposed_l2'])*float(joint['scale']),
                                 split_weight=float(w['actual_l2']), split_bias=float(b['actual_l2'])))
    return rows


def replay_second_step(base, seed, grouped, records):
    """Independently apply the logged scales to raw Adam steps on trusted copies."""
    import torch
    from cmorl.adam_controls import intervention
    from cmorl.avalanche_diagnostics import _digest, _fitting_panel, _FittingQ
    from cmorl.boundary_checkpoint import read_source, load_stage
    from cmorl.devices import isolated_rng

    manifest, config = read_source(base)
    rows = []
    with isolated_rng('cpu', seed):
        for stage in (1, 5):
            agent, digest = load_stage(base, stage-1, manifest, config)
            for teacher in (271828, 271829, 271830):
                rec = records[stage, teacher]
                x, y, panel = _fitting_panel(teacher, 256, 2, next(agent.q.parameters()).dtype)
                assert rec['checkpoint_sha256'] == digest and rec['panel'] == panel
                starts, heads = set(), set()
                native = None
                for branch in ('v_step','matched_1','matched_2','split_1','split_2'):
                    raw = branch.replace('split_', 'shuffle_').replace('matched_', 'shuffle_')
                    q, opt = intervention(agent, agent, raw)
                    saved = rec['branches'][branch]
                    assert _digest(opt.state_dict()) == saved['initial_optimizer_sha256']
                    model = _FittingQ(q)
                    loss = torch.nn.MSELoss()
                    initial = loss(model(x), y)
                    assert float(initial.detach()) == saved['initial_loss']
                    initial.backward()
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    first = loss(model(x), y)
                    first.backward()
                    params = {k:p for k,p in q.named_parameters() if not k.startswith('heads.')}
                    starts.add(_digest((q.state_dict(), [p.grad for p in q.parameters()])))
                    before = {k:p.detach().clone() for k,p in params.items()}
                    opt.step()
                    heads.add(_digest(q.heads.state_dict()))
                    with torch.no_grad():
                        if branch != 'v_step':
                            for key, p in params.items():
                                layer, param = key.rsplit('.', 1)
                                kind = param.split('_')[0]
                                group = f'{layer}.{kind}' if branch.startswith('split_') else layer
                                scale = float(grouped[stage, teacher, branch, group][1]['scale'])
                                if scale != 1.:
                                    p.copy_(before[key] + scale*(p-before[key]))
                        second = float(loss(model(x), y))
                        assert [float(first), second] == saved['per_update_loss'][:2]
                        delta = {k:(p-before[k]).double() for k,p in params.items()}
                        if native is None:
                            native = delta
                        length = sum(float(v.square().sum()) for v in delta.values())**.5
                        ref_len = sum(float(v.square().sum()) for v in native.values())**.5
                        dot = sum(float((v*native[k]).sum()) for k,v in delta.items())
                        descent = -sum(float((params[k].grad.double()*v).sum()) for k,v in delta.items())
                        rows.append(dict(seed=seed,stage=stage,teacher=teacher,branch=branch,
                                         shared_l2=length, cosine_to_native=dot/(ref_len*length),
                                         shared_linear_decrease=descent, mse_1=float(first), mse_2=second))
                assert len(starts) == len(heads) == 1, 'Unpaired second step'
    return rows


def analyze(parent, output, *, split_bias=False, replay=False):
    if not __debug__:
        raise RuntimeError('This audit requires Python assertions enabled')
    if replay and not split_bias:
        raise ValueError('Second-step replay needs --split-bias')
    replay_rows = []
    mode, reference_mode = ('split', 'norm') if split_bias else ('norm', 'alignment')
    branches = ('v_step', 'matched_1', 'matched_2', 'split_1', 'split_2') if split_bias else BRANCHES
    fits, curves, provenance, errors, allocation = [], [], [], [], []
    source_code = None
    panels = {}
    for seed in (1, 2, 3):
        root = parent / f'ftn7-wide-{mode}-20261214-s{seed}'
        m, c = audit(root)
        base = parent / f'ftn7-wide-20261214-none-s{seed}'
        bm, bc = audit(base)
        reference_root = parent / f'ftn7-wide-{reference_mode}-20261214-s{seed}'
        _, ref_config = audit(reference_root)
        reference_path = reference_root / 'evaluation/diagnostics.jsonl'
        spec = c['norm_probe']
        if split_bias:
            assert spec['reference_diagnostics_sha256'] == sha256(reference_path.read_bytes()).hexdigest()
            assert spec['split_grouping'] == 'weight_and_bias_separately_per_GRU_and_Linear'
            assert ref_config['norm_probe']['conditions'] == list(BRANCHES)
            for key in ('source_manifest', 'native_reference', 'grouping', 'atol', 'rtol', 'permutations'):
                assert spec[key] == ref_config['norm_probe'][key], key
        assert not m['code']['dirty'] and c['seed'] == seed
        if source_code is None:
            source_code = m['source_files']
        assert m['source_files'] == source_code
        expected = dict(bc, recording=dict(bc['recording'], checkpoints=False, tensorboard=False))
        assert {k:v for k,v in c.items() if k != 'norm_probe'} == expected
        assert spec['source'] == bm['run_id'] and spec['source_config'] == bm['config_sha256']
        assert spec['source_manifest'] == sha256((base / 'manifest.json').read_bytes()).hexdigest()
        assert spec['conditions'] == list(branches) and spec['stages'] == [1, 5]
        assert spec['teachers'] == [271828, 271829, 271830]
        assert spec['permutations'] == {'shuffle_1':72401, 'shuffle_2':72402}
        checkpoints = {a['path']:a['sha256'] for a in bm['artifacts']}
        reference = {(r['stage_index']+1,r['teacher']): r for r in
                     map(json.loads,reference_path.read_text().splitlines())}
        records = {}
        table = read(root/'evaluation/norm.csv')
        saved_fits = {(int(v['stage']), int(v['teacher']), v['branch']): v for v in table}
        assert len(saved_fits) == len(table) == 30
        seen = set()
        for r in map(json.loads, (root / 'evaluation/diagnostics.jsonl').read_text().splitlines()):
            stage, teacher = r['stage_index'] + 1, r['teacher']
            assert (stage,teacher) not in seen
            seen.add((stage,teacher))
            records[stage,teacher] = r
            assert r['checkpoint_sha256'] == checkpoints[f'checkpoints/stage-{stage-1:02}.pt']
            assert r['panel'] == panels.setdefault(teacher,r['panel']) == reference[stage,teacher]['panel']
            assert set(r['branches']) == set(branches)
            assert r['checkpoint_sha256'] == reference[stage,teacher]['checkpoint_sha256']
            assert len({(b['initial_weights_sha256'], b['initial_loss']) for b in r['branches'].values()}) == 1
            for branch,b in r['branches'].items():
                values = [b['initial_loss'], *b['per_update_loss']]
                assert len(values) == 1001 and all(math.isfinite(v) and v >= 0 for v in values)
                average = sum((a+z)/2 for a,z in zip(values,values[1:])) / 1000
                late = sum((a+z)/2 for a,z in zip(values[500:],values[501:])) / 500
                assert math.isclose(average, b['time_average_loss'],rel_tol=1e-12)
                row = saved_fits[stage,teacher,branch]
                assert int(row['seed']) == seed and b['evaluation_agrees'] and b['samples_processed'] == 256000
                steps = b['optimizer_steps']
                assert all(steps['final']['per_parameter'][k] - n == 1000
                           for k,n in steps['initial']['per_parameter'].items())
                for field, score in [('initial', values[0]), ('average', average), ('second_half', late), ('final', values[-1])]:
                    assert math.isclose(float(row[field]), score, rel_tol=1e-12), (seed, stage, teacher, branch, field)
                if branch in branches[:3]:
                    old = reference[stage,teacher]['branches'][branch]
                    assert all(b[k] == old[k] for k in ('initial_weights_sha256','initial_optimizer_sha256','initial_loss','per_update_loss'))
                else:
                    paired_branch = r['branches'][branches[1 if branch.endswith('_1') else 2]]
                    assert b['initial_optimizer_sha256'] == paired_branch['initial_optimizer_sha256']
                    assert b['per_update_loss'][0] == paired_branch['per_update_loss'][0]
                first100 = sum((a+z)/2 for a,z in zip(values[:100], values[1:101])) / 1000
                fits.append(dict(seed=seed,stage=stage,teacher=teacher,branch=branch,
                                 average=average,late=late,final=values[-1],area_0_100=first100))
                curves.extend(dict(seed=seed,stage=stage,teacher=teacher,branch=branch,u=u,mse=v)
                              for u,v in enumerate(values))
        assert seen == {(s,t) for s in (1,5) for t in spec['teachers']}
        grouped = defaultdict(list)
        for row in read(root/'evaluation/movements.csv'):
            assert int(row['seed']) == seed
            key = (int(row['stage']),int(row['teacher']),row['branch'],row['group'])
            grouped[key].append(row)
        layers = ['preference_encoder', *(f'shared.layers.{i}' for i in range(4))]
        expected_groups = {(s,t,b,layer + suffix) for s,t in seen for b in branches if b != 'v_step'
                           and not b.startswith('shuffle_') for layer in layers
                           for suffix in (('.weight','.bias') if b.startswith('split_') else ('',))}
        assert set(grouped) == expected_groups
        for (stage,teacher,branch,group),rs in grouped.items():
            assert [int(v['update']) for v in rs] == list(range(1,1001))
            for v in rs:
                n,a,e = (float(v[k]) for k in ('native_l2','actual_l2','absolute_error'))
                assert n >= 0 and a >= 0 and e >= 0
                if v['update'] == '1':
                    assert n == a == 0
                assert abs(abs(a-n)-e) < 1e-15
                assert e <= spec['atol'] + spec['rtol']*n
            positive = [v for v in rs if float(v['native_l2']) > 0]
            large = [v for v in positive if float(v['native_l2']) >= 1e-5]
            errors.append(dict(seed=seed,stage=stage,teacher=teacher,branch=branch,group=group,
                               max_absolute=max(float(v['absolute_error']) for v in rs),
                               max_relative=max((float(v['absolute_error'])/float(v['native_l2']) for v in positive),default=0),
                               max_relative_at_least_1e5=max((float(v['absolute_error'])/float(v['native_l2']) for v in large),default=0),
                               n_relative_over_half_percent=sum(float(v['absolute_error']) > .005*float(v['native_l2']) for v in positive),
                               n_positive=len(positive), n_below_1e5=len(positive)-len(large),
                               n_rounded_to_zero=sum(float(v['actual_l2']) == 0 for v in positive),
                               sum_absolute_error=sum(float(v['absolute_error']) for v in rs),
                               sum_native_l2=sum(float(v['native_l2']) for v in rs),
                               mean_proposed_to_native=mean(float(v['proposed_l2'])/float(v['native_l2']) for v in positive) if positive else None))
        if split_bias:
            allocation.extend(second_step_allocation(grouped, seed, layers, seen))
            if replay:
                replay_rows.extend(replay_second_step(base, seed, grouped, records))
        provenance.append(dict(seed=seed,run=root.name,seconds=m['wall_seconds'],**m['code']))
    paired=[]
    for seed in (1,2,3):
        for branch in branches:
            early = [v for v in fits if (v['seed'],v['stage'],v['branch'])==(seed,1,branch)]
            late = [v for v in fits if (v['seed'],v['stage'],v['branch'])==(seed,5,branch)]
            paired.append(dict(seed=seed,branch=branch,**{f'{age}_{metric}':mean(v[metric] for v in data)
                              for age,data in (('early',early),('late',late)) for metric in ('average','late','final')}))
    comparisons = split_comparisons(fits) if split_bias else []
    output.mkdir(parents=True,exist_ok=False)
    if comparisons:
        write_table(output/'split-comparisons.csv', comparisons)
        write_table(output/'split-summary.csv', split_summary(comparisons))
        write_table(output/'second-step-allocation.csv', allocation)
        if replay:
            write_table(output/'second-step-replay.csv', replay_rows)
    for name,data in (('fits',fits),('curves',curves),('paired',paired),('norm_errors',errors),('provenance',provenance)):
        write_table(output/f'{name}.csv',data)
    return fits,curves,paired


def split_comparisons(fits):
    """Pair on the teacher and permutation before reducing within each seed."""
    panels = defaultdict(dict)
    for r in fits:
        key = r['seed'], r['stage'], r['teacher']
        if r['branch'] in panels[key]:
            raise ValueError('Duplicate control in teacher panel')
        panels[key][r['branch']] = r
    pairs = []
    for (seed, stage, teacher), panel in sorted(panels.items()):
        for permutation in (1, 2):
            joint, split = panel[f'matched_{permutation}'], panel[f'split_{permutation}']
            pairs.append(dict(seed=seed, stage=stage, teacher=teacher, permutation=permutation,
                              native=panel['v_step']['average'], joint=joint['average'], split=split['average'],
                              **{f'delta_{k}': split[k] - joint[k] for k in ('average','area_0_100','late','final')}))
    return pairs


def split_summary(pairs):
    """Average both permutations and all teachers before taking percentage gains."""
    rows = []
    keys = ('native', 'joint', 'split', 'delta_average', 'delta_area_0_100', 'delta_late', 'delta_final')
    for stage in (1, 5):
        by_seed = []
        for seed in (1, 2, 3):
            selected = [r for r in pairs if r['seed'] == seed and r['stage'] == stage]
            if len(selected) != 6:
                raise ValueError('Expected three paired teachers and two permutations per seed')
            by_seed.append(dict(seed=seed, **{k:mean(r[k] for r in selected) for k in keys}))
        overall = dict(seed='all', **{k:mean(r[k] for r in by_seed) for k in keys})
        for r in [*by_seed, overall]:
            rows.append(dict(stage=stage, **r, joint_gain_pct=100*(1-r['joint']/r['native']),
                             split_gain_pct=100*(1-r['split']/r['native'])))
    return rows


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


def plot_split(output, fits):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.subplots_adjust(left=.09, right=.965, top=.738, bottom=.22, wspace=.26)
    pairs = split_comparisons(fits)
    gains = {(r['stage'], r['seed'], group): r[f'{group}_gain_pct']
             for r in split_summary(pairs) for group in ('joint', 'split')}
    low, high = min(0, min(gains.values())), max(0, max(gains.values()))
    margin = max((high - low) * .17, 1)
    for stage, ax in zip((1, 5), axes):
        clean(ax, f'阶段 {stage}    训练 {stage * 100002:,} 步后的快照',
              '相对原位置组的误差降幅（%）' if stage == 1 else '', '')
        ax.set_ylim(low - margin, high + margin)
        ax.set_xlim(-.6, 3.6)
        ax.set_xticks(range(4), ['种子 1', '种子 2', '种子 3', '总体'])
        ax.axhline(0, color=MUTED, lw=1)
        ax.axvline(2.5, color=GRID, ls=':', lw=1)
        for x, seed in enumerate((1, 2, 3, 'all')):
            for i, group in enumerate(('joint', 'split')):
                y = gains[stage, seed, group]
                xx = x + (-.17 if i == 0 else .17)
                c, _, marker = STYLES[i]
                ax.plot(xx, y, ls='None', marker=marker, color=c, ms=10, mec='white', mew=1.2)
                ax.annotate(f'{y:+.1f}', (xx, y), xytext=(3 if i == 0 else -3, 10 if y >= 0 else -17),
                            textcoords='offset points', ha='right' if i == 0 else 'left', fontsize=9, color=INK)
    save(fig, output, 'split-summary', '权重与偏置分开匹配后，拟合误差怎样变化？',
         '两种处理都打乱了 Adam 二阶矩。正数表示比未打乱时的全程平均 MSE 更低。\n每个种子平均三组教师、两种排列。总体用三个种子的平均误差计算降幅。',
         ['每层合并匹配', '权重、偏置分别匹配'])


def cumulative_gain(native, candidate):
    """Each prefix contributes percentage points of the fixed full-budget gain."""
    if len(native) != len(candidate) or len(native) < 2:
        raise ValueError('Expected paired loss curves')
    total = sum((a+b)/2 for a,b in zip(native,native[1:]))
    if total <= 0:
        raise ValueError('Native loss area must be positive')
    delta = [a-b for a,b in zip(native, candidate)]
    result = [0.]
    for a,b in zip(delta, delta[1:]):
        result.append(result[-1] + 50*(a+b)/total)
    return result


def plot_mechanism(output, curves):
    allocation = read(output/'second-step-allocation.csv')
    observed = defaultdict(list)
    for r in curves:
        observed[r['stage'], r['branch'].split('_')[0], r['u']].append(r['mse'])
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.subplots_adjust(left=.09, right=.966, top=.795, bottom=.138, wspace=.24, hspace=.58)
    table = []
    for col, stage in enumerate((1, 5)):
        top, bottom = axes[0,col], axes[1,col]
        clean(top, f'阶段 {stage}    第 2 步的偏置更新长度', '相对原位置组的倍数' if not col else '', '')
        top.axhline(1, color=MUTED, ls=':', lw=1.3)
        top.set_ylim(0, 3.05)
        top.set_xlim(-.55,4.55)
        top.set_xticks(range(5), ['GRU','第 1 层','第 2 层','第 3 层','第 4 层'])
        for j, layer in enumerate(['preference_encoder', *(f'shared.layers.{i}' for i in range(4))]):
            subset = [r for r in allocation if int(r['stage']) == stage and r['layer'] == layer]
            baseline = mean(float(r['native_bias']) for r in subset)
            for i, key in enumerate(('joint_bias_before_rounding', 'split_bias')):
                ratio = mean(float(r[key]) for r in subset) / baseline
                color, _, marker = STYLES[i]
                x = j + (-.11 if i == 0 else .11)
                top.plot(x,ratio,color=color,marker=marker,ms=9,mec='white',mew=1)
                if i == 0:
                    top.annotate(f'{ratio:.2f}', (x,ratio), xytext=(-2,10 if ratio >= .95 else -17),
                                 textcoords='offset points', ha='center', fontsize=9, color=INK)
        clean(bottom, f'阶段 {stage}    到每一步为止，累计少了多少误差',
              '占原位置组全程误差的百分比' if not col else '', '隔离拟合更新次数')
        bottom.set_xscale('symlog', linthresh=20)
        bottom.set_xticks([0,10,20,50,100,500,1000], ['0','10','20','50','100','500','1000'])
        bottom.set_xlim(-1,1150)
        bottom.axhline(0, color=MUTED, lw=1)
        bottom.axvline(100, color=MUTED, ls=':', lw=1)
        def avg_curve(branch):
            return [mean(observed[stage,branch,u]) for u in range(1001)]
        native = avg_curve('v')
        for i, branch in enumerate(('matched','split')):
            gain = cumulative_gain(native, avg_curve(branch))
            color, style, marker = STYLES[i]
            bottom.plot(range(1001),gain,color=color,ls=style,marker=marker,ms=8,lw=2.1,
                        mec='white',mew=1,markevery=[10,50,500] if not i else [20,100,1000])
            table.extend(dict(stage=stage,branch=branch,u=u,cumulative_gain_pct=y) for u,y in enumerate(gain))
            if i:
                bottom.annotate(f'100 步  {gain[100]:+.2f}%', (100,gain[100]), xytext=(-10,12 if col else -23),
                                textcoords='offset points', ha='right', color=INK, fontsize=10)
        bottom.margins(y=.22)
    write_table(output/'cumulative-gain.csv',table)
    save(fig,output,'split-mechanism','拆开权重与偏置，拟合优势何时出现？',
         '上图以原位置组为 1 倍。蓝点是写回前推算的偏置步幅，橙点是拆分后实际步幅。\n下图两条曲线几乎重合。两列纵轴范围不同，横轴从第 20 步起用对数刻度。',
         ['每层合并匹配','权重、偏置分别匹配'])


def plot_replay(output):
    rows = read(output/'second-step-replay.csv')
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.subplots_adjust(left=.09, right=.965, top=.73, bottom=.22, wspace=.30)
    for ax, field, factor, title, label in [
        (axes[0], 'shared_l2', 1000, 'A    实际走了多远', '共享层更新长度 × 1,000'),
        (axes[1], 'shared_linear_decrease', 1e6, 'B    共享层更新预计让损失下降多少', '负梯度与更新的内积 × 1,000,000')]:
        clean(ax, title, label, '')
        ax.set_xticks([0,1], ['阶段 1', '阶段 5'])
        ax.set_xlim(-.5,1.5)
        for x, stage in enumerate(('1','5')):
            for i, branch in enumerate(('v_step','split_')):
                color, ls, marker = STYLES[i]
                subset = [v for v in rows if v['stage'] == stage and v['branch'].startswith(branch)]
                y = factor * mean(float(v[field]) for v in subset)
                xx = x + (-.13 if i == 0 else .13)
                ax.plot([xx,xx], [0,y], color=color, ls=ls, lw=2.2)
                ax.plot(xx,y,marker=marker,ms=10,mec='white',mew=1.2,color=color)
                ax.annotate(f'{y:.2f}',(xx,y),xytext=(0,10),textcoords='offset points',ha='center',color=INK)
        ax.set_ylim(0, ax.get_ylim()[1]*1.18)
    save(fig,output,'split-replay','第 2 步，更新长度相近，沿负梯度的分量不同',
         '在相同参数和梯度上重放。每个阶段平均三个种子、三组教师，拆分组另平均两种排列。\n右图按共享层梯度估算这一步能降低多少误差，实际损失还受输出头更新和非线性影响。',
         ['二阶矩保留原位置','打乱后分别匹配权重和偏置'])


def plot(output,fits,curves,paired, *, split_bias=False):
    for font in ('Hiragino Sans GB','PingFang SC','Noto Sans CJK SC','Microsoft YaHei','STHeiti'):
        if font in {f.name for f in font_manager.fontManager.ttflist}:
            break
    else:
        raise RuntimeError('A Chinese font is required')
    with plt.rc_context({'font.family':[font,'DejaVu Sans'],'font.size':10,'text.color':INK,
                         'axes.labelcolor':MUTED,'xtick.color':MUTED,'ytick.color':MUTED,
                         'axes.edgecolor':GRID,'axes.unicode_minus':False,'svg.fonttype':'path'}):
        if split_bias:
            plot_split(output, fits)
            if (output/'second-step-replay.csv').is_file():
                plot_replay(output)
            return plot_mechanism(output, curves)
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
    p.add_argument('--split-bias', action='store_true', help='Audit the paired weight/bias split experiment')
    p.add_argument('--replay', action='store_true', help='Replay two steps from trusted local checkpoints')
    args=p.parse_args()
    if args.replay:
        import torch
        torch.set_num_threads(1)
    data=analyze(args.parent,args.output,split_bias=args.split_bias,replay=args.replay)
    plot(args.output,*data,split_bias=args.split_bias)
    print(args.output, 'verified fits:',len(data[0]))
