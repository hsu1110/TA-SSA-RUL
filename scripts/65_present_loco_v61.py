"""Offline report and plots for the v6.1 source folds."""
from importlib import import_module
from functools import partial

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import pandas as pd

old = import_module("48_present_loco_v53")
v6 = import_module("60_present_loco_v6")
OUT = import_module("64_score_loco_v61").OUT
LABEL = {"Source-Only":"Source-Only","v54":"v5.4","v55":"v5.5","v6":"v6","v61":"v6.1",
         "reset_only":"只清除殘留","weak_only":"只保護小降幅",**v6.LABEL}
COLORS = {"Source-Only":"#6b7482","v54":"#835bb4","v6":"#c26025","v61":"#00765e"}
TITLE = "下修訊號消失與來源預測小幅下降"


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def diagnostic(ax,g,i):
    if i==2:
        ax.plot(g.file,g.lower_weight,color=COLORS["v6"],label="v6 下修權重")
        ax.plot(g.file,g.weight_v61,color=COLORS["v61"],label="v6.1 下修權重")
        ax.plot(g.file,g.raise_weight,color="#5476b4",ls="--",label="共用上修權重")
        ax.set_ylim(-.04,1.04)
    else:
        ax.axhline(0,color="#8496aa",lw=.75)
        ax.plot(g.file,g.v61-g.v6,color="#00765e",label="v6.1 減 v6（檔均 RUL）")
        ax.set_xlabel("檔號")


def compact(summary,per):
    labels = {k:LABEL[k] for k in ("Source-Only","v54","v55","v6","v61")}
    def table(frame):
        return old.table(frame[frame.method.isin(labels)],True,labels)
    md = ["# Task A　v6.1 與四個主要對照","[研究報告](REPORT.md) · [含消融表](SCORES.md) · [離線圖表](viewer.html)",
          "三個 seed 等權平均。誤差依視窗計算，跳幅取相鄰檔平均預測差的絕對值，十檔由停更首跳起算。高估相關指標只計退化期。"]
    for fold,name in old.ui.FOLDS.items():
        md.extend(["## "+name,table(summary[summary.fold==fold])])
    for b,g in per.groupby("bearing",sort=False):
        md.extend([f"## [{b}]({b}.png)",table(g)])
    (OUT/"COMPARISON.md").write_text("\n\n".join(md)+"\n",encoding="utf-8")


def cases(curves):
    fig = Figure(figsize=(13.6,7.7))
    fig.subplots_adjust(left=.08,right=.98,top=.78,bottom=.16,hspace=.25,wspace=.21)
    fig.text(.044,.917,"同樣減少下修，在健康期有幫助，退化初期卻可能放大高估",size=17,weight="bold")
    fig.text(.044,.858,"同為 seed 2026。淡色區標示關鍵檔次。左圖仍在健康期，右圖已過離線退化起點。兩圖的壽命刻度不同。")
    axes = fig.subplots(2,2)
    for j,(b,lo,hi,start,end) in enumerate([("Bearing2_3",23,37,30,31),("Bearing1_5",27,40,34,35)]):
        g = curves[(curves.seed==2026)&(curves.bearing==b)&curves.file.between(lo,hi)]
        top,bot = axes[:,j]
        h,k = int(g.fpt.iloc[0]),int(g.first_skip.iloc[0])
        top.set_title(f"{b}    /    FPT {h}    /    首次停更 {k}",size=11.5)
        for ax in (top,bot):
            ax.set_xlim(lo,hi)
            ax.axvspan(start-.4,end+.4,color="#dfeeea")
            ax.grid(axis="y",color=old.ui.plots.GRID,lw=.65)
            ax.xaxis.set_major_locator(MaxNLocator(8,integer=True))
            for u,ls,color in [(h,":","#d97705"),(k,"-.","#33455a")]:
                if lo<=u<=hi:
                    ax.axvline(u,color=color,ls=ls,lw=1.6)
        top.plot(g.file,g.truth,color="#213c58",ls="--",label="參考 RUL")
        for m,weight in [("v6","lower_weight"),("v61","weight_v61")]:
            top.plot(g.file,g[m],".-",color=COLORS[m],lw=2,label=LABEL[m])
            bot.plot(g.file,g[weight],".-",color=COLORS[m],lw=2)
        bot.set_ylim(-.04,1.05)
        bot.set_xlabel("檔號")
    axes[0,0].set_ylabel("檔均 RUL")
    axes[1,0].set_ylabel("下修權重")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.055),ncol=3,frameon=False)
    fig.text(.045,.028,"橘色點線為離線 FPT，深色點畫線為首次停更。右圖第 35 檔下修權重由 0.588 降至 0.131，第 36 檔恢復至 0.688。")
    fig.savefig(OUT/"cases.png",dpi=130)


def main():
    old.ui.plots.configure()
    curves,raw,per,summary = map(read,["curves","per_seed","per_bearing","summary"])
    old.summary_plot(read("paired_bearing"),reference="v6",out=OUT,
                     title="十顆軸承的健康誤差都下降，Bearing1_5 的退化誤差與跳幅增加",
                     subtitle="三個 seed 平均後的 v6.1 減 v6。綠色向左表示下降，橘色向右表示上升。各欄橫軸刻度不同。")
    cases(curves)
    compact(summary,per)
    plot = partial(old.draw,out=OUT,colors=COLORS,labels_map=LABEL,version="v61",
                   axis_labels=["全期 RUL","停更附近 RUL","修正權重","檔均預測變動"],
                   heading="TA-SSA v6.1    /    "+TITLE,diagnostic=diagnostic)
    old.render(OUT,curves,raw,per,summary,LABEL,plot,"v6.1",TITLE,"cases",
               "相對 v6，有害下修由 810 降至 233 個檔次，但工況 2 → 1 退化 RMSE 升至 0.240773。"
               "六項通過四項，暫不鎖定。工況 3 未參與。綠底為 v6.1，橘底為 v6。",
               note="第三列顯示下修及上修權重，第四列為實際檔均 RUL 變化。下兩列顯示至回切第十檔。")


if __name__=="__main__":
    main()
