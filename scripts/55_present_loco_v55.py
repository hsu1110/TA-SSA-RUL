"""Compare source-fold post-stop clocks and their impact on predicted RUL."""
from functools import partial
from importlib import import_module

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

old = import_module("48_present_loco_v53")
OUT = import_module("54_score_loco_v55").OUT
LABEL = {"Source-Only":"Source-Only","v4_10":"v4-10","v51":"v5.1","v52":"v5.2","v53":"v5.3",
         "v54":"v5.4","v55":"v5.5","no_level":"新增項不乘水準權重","pos_now":"正差立即回切",
         "v5":"v5","v2":"v2","v4_1":"立即回切"}
COLORS = {"Source-Only":"#667186","v4_10":"#8061b3","pos_now":"#357bc0","v54":"#cc6523","v55":"#007560"}
TITLE = "正向預測差與停更後回切"


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def diagnostic(ax,part,i):
    if i==2:
        ax.axhline(0,color="#879db1",lw=.8)
        ax.plot(part.file,part.signed_gap,".-",color="#466ca6",label="適應減來源（裁切前）")
        ax.plot(part.file,part.v55-part.v54,".-",color="#8357ae",label="v5.5 減 v5.4（檔均）")
    else:
        for key,clock,color in [("v54","clock",COLORS["v54"]),("no_level","clock_no_level","#3761a1"),
                                ("v55","clock_v55",COLORS["v55"])]:
            ax.plot(part.file,part[clock],".-",color=color,lw=1.7,label=LABEL[key])
        ax.set_xlabel("檔號")
        ax.set_ylim(-.05,1.06)


def cases(curves):
    fig = Figure(figsize=(13.6,7.8))
    fig.subplots_adjust(left=.08,right=.98,top=.78,bottom=.14,hspace=.27,wspace=.19)
    fig.text(.045,.922,"適應預測都比來源高，加快回切卻帶來相反效果",size=17,weight="bold")
    fig.text(.045,.86,"兩圖皆為 seed 2026。第一列看壽命估計與真值的相對位置，第二列看同一檔的絕對誤差如何改變。")
    axes = fig.subplots(2,2,gridspec_kw={"height_ratios":[1.3,1]})
    for j,(b,lo,hi,desc) in enumerate([("Bearing2_4",29,40,"低估加深"),("Bearing1_5",29,44,"高估減少")]):
        g = curves[(curves.seed==2026)&(curves.bearing==b)&curves.file.between(lo,hi)]
        top,bot = axes[:,j]
        h,k = int(g.fpt.iloc[0]),int(g.first_skip.iloc[0])
        top.set_title(f"{b}    /    {desc}    /    FPT {h}，停更 {k}",size=11.5)
        for ax in (top,bot):
            ax.grid(axis="y",color=old.ui.plots.GRID,lw=.65)
            ax.set_axisbelow(True)
            ax.xaxis.set_major_locator(MaxNLocator(7,integer=True))
            ax.set_xlim(lo-.5,hi+.5)
            ax.axvline(h,color="#d97705",ls=":",lw=2)
            ax.axvline(k,color="#33455a",ls="-.",lw=1.2)
        top.plot(g.file,g.truth,color="#213c58",ls="--",label="參考 RUL")
        for m in ("Source-Only","v54","v55"):
            top.plot(g.file,g[m],".-",color=COLORS[m],lw=1.8,label=LABEL[m])
        diff = (g.v55-g.truth).abs()-(g.v54-g.truth).abs()
        bot.bar(g.file,diff,color=["#007965" if d<0 else "#c86735" for d in diff],width=.65)
        bot.axhline(0,color="#3a5267",lw=.8)
        bot.set_ylim(-.019,.019)
        bot.set_xlabel("檔號")
    axes[0,0].set_ylabel("檔均 RUL")
    axes[1,0].set_ylabel("檔均預測的絕對誤差差值")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.032),ncol=4,frameon=False)
    fig.text(.05,.018,"橘色點線為離線 FPT，深色點畫線為首次停更。下圖為 v5.5 減 v5.4，橘色向上為誤差增加，綠色向下為減少。左右圖的 RUL 刻度不同。",size=9.6)
    fig.savefig(OUT/"cases.png",dpi=130)


def main():
    old.ui.plots.configure()
    curves,raw,per,summary = map(read,["curves","per_seed","per_bearing","summary"])
    old.summary_plot(read("paired_bearing"),reference="v54",out=OUT,jump=("peak10","回切十檔最大跳幅"),
                     title="回切加速後，Bearing1_5 的退化誤差下降，Bearing2_4 的退化誤差上升",
                     subtitle="三個 seed 平均後的 v5.5 減 v5.4。綠色向左表示下降，橘色向右表示上升。各欄橫軸刻度不同。")
    cases(curves)
    plot = partial(old.draw,out=OUT,colors=COLORS,labels_map=LABEL,version="v55",handoff=True,
                   heading="TA-SSA v5.5    /    "+TITLE,diagnostic=diagnostic)
    old.render(OUT,curves,raw,per,summary,LABEL,plot,"v5.5",TITLE,"cases",
               "工況 2 → 1 的退化 RMSE 由 v5.4 的 0.241909 降到 0.241498，仍高於來源的 0.239835。"
               "工況 1 → 2 從 0.183133 升至 0.183994。六項條件通過四項，暫不鎖定。工況 3 未參與。"
               "綠底為 v5.5，橘底為 v5.4。",
               note="下兩列顯示停更前四檔至回切第十檔的預測差與正差回切進度。負差視窗沿用 v5.4。")


if __name__=="__main__":
    main()
