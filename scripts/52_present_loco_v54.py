"""Render source-only diagnostics for the two v5.4 mechanisms."""
from functools import partial
from importlib import import_module

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

old = import_module("48_present_loco_v53")
OUT = import_module("51_score_loco_v54").OUT
LABEL = {"Source-Only":"Source-Only","v4_10":"v4-10","v51":"v5.1","v52":"v5.2","v53":"v5.3",
         "v54":"v5.4","decay":"只衰減","fast":"只加速","v5":"v5","v2":"v2","v4_1":"立即回切"}
COLORS = {"Source-Only":"#667186","v4_10":"#8061b3","v51":"#357bc0","v53":"#cc6523","v54":"#007560"}
TITLE = "基準衰減與退化快速反應"


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def diagnostic(ax,part,i):
    if i==2:
        ax.plot(part.file,part.mean_z.clip(-1,5),color="#647d9f",lw=1,label="三檔漂移（顯示 -1 至 5）")
        ax.plot(part.file,part.offset,color=COLORS["v53"],lw=1.6,label="原基準")
        ax.plot(part.file,part.effective_offset,color=COLORS["v54"],lw=1.6,label="當檔基準")
        ax.set_ylim(-1.2,5.2)
    else:
        ax.fill_between(part.file,0,part.pressure,color="#c9daef",label="反應強度 p")
        for m in ("v53","v54"):
            ax.plot(part.file,part["weight_"+m],color=COLORS[m],lw=1.6,label=LABEL[m]+" 限制權重")
        ax.set_xlabel("檔號")
        ax.set_ylim(-.05,1.06)


def cases(curves):
    fig = Figure(figsize=(13.4,7.6))
    fig.subplots_adjust(left=.084,right=.977,top=.78,bottom=.14,hspace=.26,wspace=.2)
    fig.text(.045,.92,"漂移上升時，降低預測值有何代價？",size=17,weight="bold")
    fig.text(.045,.864,"同為 seed 42。左圖仍在健康期，右圖已跨過 FPT。灰藍底表示反應強度，垂直虛線標出離線 FPT 與首次停更。")
    axes = fig.subplots(2,2)
    for col,(name,lo,hi,t,desc) in enumerate([
            ("Bearing2_5",89,108,97,"健康期低估加深"),
            ("Bearing1_5",26,38,34,"退化初期高估減少")]):
        g = curves[(curves.seed==42)&(curves.bearing==name)&curves.file.between(lo,hi)]
        h,k = int(g.fpt.iloc[0]),int(g.first_skip.iloc[0])
        top,bot = axes[:,col]
        top.set_title(f"{name}    /    {desc}    /    FPT {h}，停更 {k}",size=11.5)
        for ax in (top,bot):
            ax.set_xlim(lo,hi)
            ax.xaxis.set_major_locator(MaxNLocator(7,integer=True))
            for u,ls,color in [(h,":","#d97600"),(k,"-.","#33455a")]:
                if lo<=u<=hi:
                    ax.axvline(u,color=color,ls=ls,lw=1.6)
            ax.grid(axis="y",color=old.ui.plots.GRID,lw=.65)
        top.plot(g.file,g.truth,color="#2e455d",ls="--",label="參考 RUL")
        bot.fill_between(g.file,0,g.pressure,color="#c9daef",label="反應強度 p")
        for m in ["v53","v54"]:
            top.plot(g.file,g[m],".-",lw=2,color=COLORS[m],label=LABEL[m])
            bot.plot(g.file,g["weight_"+m],".-",lw=2,color=COLORS[m],label=LABEL[m]+" 限制權重")
            row = g[g.file==t].iloc[0]
            top.scatter(t,row[m],s=68,facecolor="white",edgecolor=COLORS[m],lw=2,zorder=6)
        bot.set_ylim(-.04,1.06)
        bot.set_xlabel("檔號")
        top.legend(loc="lower left" if col else "lower right",ncol=3,fontsize=9)
        bot.legend(loc="upper left",ncol=3,fontsize=9)
    axes[0,0].set_ylabel("檔均 RUL")
    axes[1,0].set_ylabel("反應強度與限制權重")
    fig.text(.045,.036,"空心點標示第 97 檔與第 34 檔。兩欄的 RUL 刻度不同。停更後兩版本共用回切規則，輸出相同。")
    fig.savefig(OUT/"cases.png",dpi=130)


def main():
    old.ui.plots.configure()
    curves,raw,per,summary = map(read,["curves","per_seed","per_bearing","summary"])
    old.summary_plot(read("paired_bearing"),reference="v53",out=OUT,
                     title="退化誤差改善集中在 Bearing1_5，十顆的停更前最大跳幅均上升",
                     subtitle="三個 seed 平均後的 v5.4 減 v5.3。綠色向左表示下降，橘色向右表示上升。各欄橫軸刻度不同。")
    cases(curves)
    plot = partial(old.draw,out=OUT,colors=COLORS,labels_map=LABEL,version="v54",
                   heading="TA-SSA v5.4    /    "+TITLE,diagnostic=diagnostic)
    old.render(OUT,curves,raw,per,summary,LABEL,plot,"v5.4",TITLE,"cases",
               "相對 v5.3，工況 2 → 1 的退化 RMSE 由 0.242583 降至 0.241909，仍高於 Source-Only 的 0.239835。"
               "兩方向的健康 MAE 及停更前最大跳幅均上升。六項條件通過四項，暫不鎖定。工況 3 未參與。"
               "綠底為 v5.4，橘底為 v5.3。")


if __name__=="__main__":
    main()
