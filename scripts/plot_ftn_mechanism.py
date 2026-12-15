"""Plot measured event recurrence, task-specific forgetting and local factorial curves."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

COLORS = {"none": "#435567", "redo": "#146BB1", "cbp": "#B74719"}
LABELS = {"none": "无回收", "redo": "ReDo", "cbp": "CBP-style"}
ARMS = {"none": ("不改", "#435567", "-", "o"),
        "parameters_only": ("只改参数", "#146BB1", "--", "s"),
        "state_only": ("只清 m/v", "#B74719", ":", "^"),
        "both": ("参数与 m/v 都改", "#725397", "-.", "D")}


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=12, pad=12)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dce2e9", linewidth=.7)
    ax.set_axisbelow(True)


def save(fig, path):
    for extension in ("png", "pdf", "svg"):
        fig.savefig(path.with_suffix("." + extension), dpi=160, facecolor="white")
    plt.close(fig)


def plot(events, factorial, output):
    output.mkdir(parents=True, exist_ok=False)
    retention = read(events / "old-task-retention.csv")
    recurrence = read(events / "event-recurrence.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8))
    style(axes[0], "A   第 3 对目标：学完时与训练结束时", "平均 regret · 越低越好")
    for offset, method in enumerate(("none", "redo", "cbp")):
        rows = [r for r in retention if r["method"] == method and r["stage"] == "5" and r["old_task"] == "3"]
        y = [mean(float(r[k]) for r in rows) for k in ("own_stage_endpoint", "regret")]
        low = [y[i]-min(float(r[k]) for r in rows) for i,k in enumerate(("own_stage_endpoint", "regret"))]
        high = [max(float(r[k]) for r in rows)-y[i] for i,k in enumerate(("own_stage_endpoint", "regret"))]
        x = [0 + (offset-1)*.035, 1 + (offset-1)*.035]
        axes[0].errorbar(x, y, yerr=[low, high], color=COLORS[method], marker=("o","s","^")[offset],
                         linestyle=("-","--",":")[offset], capsize=4, markersize=8,
                         linewidth=2, label=LABELS[method])
    axes[0].set_xticks([0, 1], ["阶段 3 学完", "阶段 5 学完"])
    axes[0].set_xlim(-.25, 1.25)
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    style(axes[1], "B   阶段 5：同一单元是否很快再次被选", "重复间隔不超过 25 次更新的比例")
    for i,method in enumerate(("redo", "cbp")):
        vals=[]
        for layer in range(1,5):
            rs=[r for r in recurrence if r["method"]==method and r["stage"]=="5" and r["layer"]==str(layer)]
            vals.append(mean(float(r["fraction_intervals_le25"]) for r in rs))
        axes[1].plot(range(1,5),vals,color=COLORS[method],marker=("s","^")[i],
                     linestyle=("--",":")[i],markersize=8,linewidth=2,label=LABELS[method])
    axes[1].set_xticks(range(1,5), ["第 1 层", "第 2 层", "第 3 层", "第 4 层"])
    axes[1].set_ylim(0,1.1)
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle("已有数据的新证据：学得好、保得住与重复回收分别测量", x=.05, ha="left", fontsize=16)
    fig.text(.05,.885,"每方法 3 个训练种子；左图须线是种子范围。右图先按 run 算比例，再等权平均种子。",fontsize=10)
    fig.text(.05,.025,"CBP 的重复间隔中位数为 21 次更新，紧贴 maturity=20；该现象与遗忘并存，尚不能证明因果关系。",fontsize=9)
    fig.subplots_adjust(left=.075,right=.98,top=.78,bottom=.16,wspace=.28)
    save(fig,output/"retention-recurrence")

    curves=read(factorial/"curves.csv")
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.8))
    for ax,stage in zip(axes,(4,5)):
        style(ax,f"阶段 {stage} 末快照 · 单次操作后固定标签拟合", "留出 Bellman 目标 MSE")
        steps = sorted({int(r["fit_update"]) for r in curves if r["stage"] == str(stage)})
        if not steps or steps != list(range(steps[-1] + 1)):
            raise ValueError(f"Missing fitting updates for stage {stage}")
        for arm,(label,color,ls,mk) in ARMS.items():
            y = []
            for step in steps:
                rows = [r for r in curves if r["stage"] == str(stage)
                        and r["arm"] == arm and int(r["fit_update"]) == step]
                if len(rows) != 3 or {r["seed"] for r in rows} != {"1", "2", "3"}:
                    raise ValueError(f"Incomplete paired curves: stage={stage}, arm={arm}, step={step}")
                y.append(mean(float(r["heldout_mse"]) for r in rows))
            marks = sorted({0, min(20, len(steps) - 1), len(steps) - 1})
            ax.plot(steps,y,label=label,color=color,linestyle=ls,marker=mk,markevery=marks,markersize=7,linewidth=2)
        ax.set_xlabel("固定全批更新次数")
        ax.set_ylim(bottom=0)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.055),ncols=4,frameon=False,fontsize=10)
    fig.suptitle("局部拆分结果：拟合样本上的改善没有转为留出误差下降",x=.05,ha="left",fontsize=16)
    fig.text(.05,.885,"3 个训练种子 · 每个快照只有一次相同回收事件 · 256 条拟合、256 条留出 · 保留旧头与 Adam 计数",fontsize=10)
    fig.text(.05,.02,"这不是未见目标测试：标签由原 target Q 与合法奖励补齐后冻结；结果暴露小面板过拟合，不能据此给长期方法排名。",fontsize=9)
    fig.subplots_adjust(left=.075,right=.98,top=.78,bottom=.22,wspace=.26)
    save(fig,output/"factorial-heldout")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events",type=Path,required=True)
    parser.add_argument("--factorial",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    for name in ("Hiragino Sans GB","PingFang SC","Noto Sans CJK SC","Microsoft YaHei","STHeiti"):
        if name in {f.name for f in font_manager.fontManager.ttflist}:
            break
    else:
        raise RuntimeError("A Chinese font is required")
    with plt.rc_context({"font.family":[name,"DejaVu Sans"],"font.size":10,"axes.unicode_minus":False,
                         "svg.fonttype":"path","text.color":"#192737"}):
        plot(args.events,args.factorial,args.output)


if __name__ == "__main__":
    main()
