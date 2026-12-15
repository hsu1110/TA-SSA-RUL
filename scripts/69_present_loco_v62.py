"""Offline report and plots for the v6.2 source folds."""
from importlib import import_module
from functools import partial

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import pandas as pd

old = import_module("48_present_loco_v53")
v61 = import_module("65_present_loco_v61")
OUT = import_module("68_score_loco_v62").OUT
LABEL = {"Source-Only":"Source-Only","v6":"v6","v61":"v6.1","v62":"v6.2",
         "drift_relief":"只用漂移放寬","trend_relief":"只用連跌放寬",**v61.LABEL}
COLORS = {"Source-Only":"#6b7482","v6":"#835bb4","v61":"#c26025","v62":"#00765e"}
TITLE = "振動漂移與來源連續下降"


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def diagnostic(ax,g,i):
    if i==2:
        ax.plot(g.file,g.drift_score,color="#356a9e",label="漂移 D")
        ax.plot(g.file,g.trend_score,color="#9563b4",ls="--",label="連跌 T")
        ax.plot(g.file,g.joint_score62,color="#00765e",label="聯合 D × T")
    else:
        for m in ("v61","v62"):
            ax.plot(g.file,g["weight_"+m],color=COLORS[m],label=LABEL[m]+" 下修權重")
        ax.set_xlabel("檔號")
    ax.set_ylim(-.04,1.04)


def compact(summary,per):
    labels = {k:LABEL[k] for k in ("Source-Only","v6","v61","v62")}
    def table(frame):
        return old.table(frame[frame.method.isin(labels)],True,labels)
    md = ["# Task A　v6.2 與三個主要對照","[研究報告](REPORT.md) · [含消融表](SCORES.md) · [離線圖表](viewer.html)",
          "三個 seed 等權平均。誤差依視窗計算，跳幅取相鄰檔平均預測差的絕對值，十檔由停更首跳起算。高估相關指標只計退化期。"]
    for fold,name in old.ui.FOLDS.items():
        md.extend(["## "+name,table(summary[summary.fold==fold])])
    for b,g in per.groupby("bearing",sort=False):
        md.extend([f"## [{b}]({b}.png)",table(g)])
    (OUT/"COMPARISON.md").write_text("\n\n".join(md)+"\n",encoding="utf-8")


def cases(curves):
    fig = Figure(figsize=(13.6,7.7))
    fig.subplots_adjust(left=.08,right=.98,top=.78,bottom=.16,hspace=.25,wspace=.21)
    fig.text(.044,.917,"連續下降有兩種結果，左圖提早低估壽命，右圖減少退化初期的高估",size=17,weight="bold")
    fig.text(.044,.858,"淡色區標示關鍵檔次。左圖仍在健康期，右圖已過離線退化起點。兩圖的壽命刻度不同。")
    axes = fig.subplots(2,2)
    for j,(b,seed,lo,hi,start,end) in enumerate([("Bearing2_3",123,65,77,71,71),("Bearing1_5",2026,27,40,34,35)]):
        g = curves[(curves.seed==seed)&(curves.bearing==b)&curves.file.between(lo,hi)]
        top,bot = axes[:,j]
        h,k = int(g.fpt.iloc[0]),int(g.first_skip.iloc[0])
        top.set_title(f"{b}    /    seed {seed}    /    FPT {h}    /    首次停更 {k}",size=11.5)
        for ax in (top,bot):
            ax.set_xlim(lo,hi)
            ax.axvspan(start-.4,end+.4,color="#dfeeea")
            ax.grid(axis="y",color=old.ui.plots.GRID,lw=.65)
            ax.xaxis.set_major_locator(MaxNLocator(8,integer=True))
            for u,ls,color in [(h,":","#d97705"),(k,"-.","#33455a")]:
                if lo<=u<=hi:
                    ax.axvline(u,color=color,ls=ls,lw=1.6)
        top.plot(g.file,g.truth,color="#213c58",ls="--",label="參考 RUL")
        for m,weight in [("v61","weight_v61"),("v62","weight_v62")]:
            top.plot(g.file,g[m],".-",color=COLORS[m],lw=2,label=LABEL[m])
            bot.plot(g.file,g[weight],".-",color=COLORS[m],lw=2)
        bot.set_ylim(-.04,1.05)
        bot.set_xlabel("檔號")
    axes[0,0].set_ylabel("檔均 RUL")
    axes[1,0].set_ylabel("下修權重")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.055),ncol=3,frameon=False)
    fig.text(.045,.028,"橘色點線為離線 FPT，深色點畫線為首次停更。左圖第 72 檔來源預測回升。右圖第 35 檔下修接近完全放寬，仍有高估。")
    fig.savefig(OUT/"cases.png",dpi=130)


def main():
    old.ui.plots.configure()
    curves,raw,per,summary = map(read,["curves","per_seed","per_bearing","summary"])
    old.summary_plot(read("paired_bearing"),reference="v61",out=OUT,
                     title="放寬小降幅保護後，退化期的改善集中在 Bearing1_5",
                     subtitle="三個 seed 平均後的 v6.2 減 v6.1。綠色向左表示下降，橘色向右表示上升。各欄橫軸刻度不同。")
    cases(curves)
    compact(summary,per)
    plot = partial(old.draw,out=OUT,colors=COLORS,labels_map=LABEL,version="v62",
                   axis_labels=["全期 RUL","停更附近 RUL","放寬訊號","下修權重"],
                   heading="TA-SSA v6.2    /    "+TITLE,diagnostic=diagnostic)
    old.render(OUT,curves,raw,per,summary,LABEL,plot,"v6.2",TITLE,"cases",
               "相對 v6.1，連跌與漂移一起放寬下修，改善集中在 Bearing1_5。"
               "六項通過四項，暫不鎖定。工況 3 未參與。綠底為 v6.2，橘底為 v6.1。",
               note="第三列顯示兩個訊號和乘積，第四列為實際下修權重。下兩列顯示至回切第十檔。")


if __name__=="__main__":
    main()
