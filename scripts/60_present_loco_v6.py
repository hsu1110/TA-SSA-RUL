"""Inspect causal risk scores, intervention magnitudes and RUL predictions."""
from functools import partial
from importlib import import_module
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

old = import_module("48_present_loco_v53")
OUT = import_module("59_score_loco_v6").OUT
LABEL = {"Source-Only":"Source-Only","v54":"v5.4","v55":"v5.5","v6":"v6",
         "pre_only":"只調停更前","post_only":"只調停更後","lower_only":"只下修","raise_only":"只上修",
         "v4_10":"v4-10","v51":"v5.1","v52":"v5.2","v53":"v5.3","v5":"v5","v2":"v2","v4_1":"立即回切"}
COLORS = {"Source-Only":"#69768b","v54":"#8366b9","v55":"#cd6928","v6":"#007560"}
TITLE = "停更前後的雙向風險調整"


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def diagnostic(ax,g,i):
    if i==2:
        ax.plot(g.file,g.lower_weight,color="#ba5a28",label="下修權重")
        ax.plot(g.file,g.raise_weight,color="#377ab4",label="上修權重")
        ax.set_ylim(-.04,1.04)
    else:
        ax.axhline(0,color="#8593a9",lw=.8)
        ax.plot(g.file,g.v6-g.v54,color="#007560",label="實際調整量（v6 減 v5.4）")
        ax.set_xlabel("檔號")


def risk_plot(actions):
    fig = Figure(figsize=(13.6,6.4))
    fig.subplots_adjust(left=.072,right=.97,top=.745,bottom=.2,wspace=.22)
    fig.text(.046,.909,"線上權重愈高，實際需要調整的比例也愈高嗎？",size=17,weight="bold")
    fig.text(.046,.844,"按平滑後的權重分組。柱上為移除該側差額後均方誤差下降的檔次數與總檔次數。無資料的組別留白。")
    for ax,side,name in zip(fig.subplots(1,2),["lower","raise"],["下修正差","上修負差"],strict=True):
        for i,(fold,color,label) in enumerate([("c1_to_c2","#457ba7","1 → 2"),("c2_to_c1","#00826b","2 → 1")]):
            q = actions[(actions.fold==fold)&actions["can_"+side]]
            ix = np.minimum((q[side+"_weight"]*4).astype(int),3)
            for j in range(4):
                y = q.loc[ix==j,side+"_risk"]
                if not len(y):
                    continue
                x = j+(i-.5)*.41
                ax.bar(x,y.mean(),width=.375,color=color)
                ax.text(x,y.mean()+.032,f"{y.sum()}/{len(y)}",ha="center",size=8.6,color=color)
        ax.set_title(name,weight="bold")
        ax.set_xticks(range(4),["0 至 <0.25","0.25 至 <0.5","0.5 至 <0.75","0.75 至 1"])
        ax.set_ylim(0,1.16)
        ax.set_yticks(np.arange(0,1.01,.2),[f"{t}%" for t in range(0,101,20)])
        ax.set_axisbelow(True)
        ax.grid(axis="y",color=old.ui.plots.GRID)
    fig.text(.38,.088,"工況 1 → 2",color="#457ba7",weight="bold")
    fig.text(.53,.088,"工況 2 → 1",color="#00826b",weight="bold")
    fig.text(.046,.025,"以三個 seed 的可調檔次合併統計。每側只納入該側平均差額大於 0.0000001 的檔次。兩側可重疊，權重不等於風險機率。")
    fig.savefig(OUT/"risk.png",dpi=130)


def main():
    old.ui.plots.configure()
    curves,raw,per,summary = map(read,["curves","per_seed","per_bearing","summary"])
    old.summary_plot(read("paired_bearing"),reference="v54",out=OUT,jump=("peak10","回切十檔最大跳幅"),
                     title="v6 降低 Bearing1_3 與 Bearing1_5 的退化誤差，Bearing2_4 的健康期代價最大",
                     subtitle="三個 seed 平均後的 v6 減 v5.4。綠色向左表示下降，橘色向右表示上升。各欄橫軸刻度不同。")
    risk_plot(read("actions"))
    plot = partial(old.draw,out=OUT,colors=COLORS,labels_map=LABEL,version="v6",
                   axis_labels=["全期 RUL","停更附近 RUL","線上風險權重","檔均預測變動"],
                   heading="TA-SSA v6    /    "+TITLE,diagnostic=diagnostic)
    old.render(OUT,curves,raw,per,summary,LABEL,plot,"v6",TITLE,"risk",
               "相對 Source-Only，十顆軸承各自的三個 seed 平均全期 RMSE 均降低。"
               "工況 2 → 1 的退化 RMSE 降至 0.240520，仍高於來源的 0.239835。"
               "六項條件通過四項，暫不鎖定。工況 3 未參與。綠底為 v6，橘底為 v5.5。",
               note="第三列顯示上修與下修權重，第四列為實際檔均 RUL 變動。下兩列顯示至回切第十檔。")


if __name__=="__main__":
    main()
