"""Generate source-only error attribution and label-assisted limits tables and plots."""
from importlib import import_module

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

audit = import_module("82_source_error_budget")
plots = import_module("27_plot_loco_v4")
OUT = audit.OUT
NAMES = {"Source-Only":"Source-Only","v2":"保留適應分支 v2","v62":"v6.2","v63":"v6.3",
         "v64":"v6.4","v65":"v6.5","back":"理想｜只往來源退","handoff":"理想｜只改回切中",
         "pre":"理想｜只改停更前","post":"理想｜停更後不限期","active":"理想｜原可調期間",
         "file":"理想｜全程每檔一個權重","free":"理想｜全程逐窗"}
FOLDS = {"both":"雙向合併","c1_to_c2":"工況 1 → 2","c2_to_c1":"工況 2 → 1"}
TEAL,ORANGE,BLUE = "#007765","#b95826","#36669a"


def read(filename):
    return pd.read_csv(OUT/(filename+".csv"))


def plot_breakdown(a):
    fig = Figure(figsize=(12.7,6.2))
    fig.subplots_adjust(left=.16,right=.96,top=.75,bottom=.23)
    fig.text(.045,.91,"退化誤差的下降，主要來自減少低估",fontsize=18,weight="bold")
    fig.text(.045,.84,"各項對退化 RMSE 差值的貢獻，v6.5 減 Source-Only。往左是改善，往右是變差。",fontsize=11)
    ax = fig.subplots()
    x = a.query("stage=='all'").set_index(["sample","fold"])
    g = x.loc[[("all","both"),("omit_Bearing2_4","both"),("all","c1_to_c2"),("all","c2_to_c1")]]
    for offset,k,label,color in [(-.18,"over_rmse_delta","高估側",ORANGE),(.18,"under_rmse_delta","低估側",TEAL)]:
        ax.barh(np.arange(4)+offset,g[k],height=.30,color=color,label=label)
    for i,v in enumerate(g.rmse_delta):
        ax.text(.00216,i,f"{v:+.6f}",va="center",ha="left",weight="bold",color=TEAL if v<0 else ORANGE)
    ax.text(.00216,-.60,"兩側合計",ha="left",weight="bold")
    ax.axvline(0,lw=1,color=plots.INK)
    ax.axhline(1.5,lw=1,color=plots.GRID,ls="--")
    ax.set_xlim(-.0045,.00355)
    ax.set_xticks([-.004,-.003,-.002,-.001,0,.001,.002])
    ax.set_yticks(range(4),["全部十顆","排除 Bearing2_4","工況 1 → 2","工況 2 → 1"])
    ax.set_ylim(3.52,-.80)
    ax.grid(axis="x",color=plots.GRID,linewidth=.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center",bbox_to_anchor=(.45,-.10),ncol=2,frameon=False)
    fig.text(.047,.04,"每條串流先把平方誤差差值按高估與低估拆分，再換算成 RMSE 差值貢獻。排除後九顆等權。",fontsize=10)
    fig.savefig(OUT/"decomposition.png",dpi=130)


def plot_limits(b):
    fig = Figure(figsize=(13.2,7))
    fig.subplots_adjust(left=.114,right=.96,top=.78,bottom=.19,wspace=.23)
    fig.text(.044,.916,"即使事先知道真值，兩個模型之間還能改善多少？",weight="bold",size=17)
    fig.text(.044,.848,"各顆三個 seed 等權。長條越長，可降低的退化 RMSE 越多。各欄獨立試算，不能加總。",size=11)
    data = b.pivot(index="bearing",columns="method",values="degrad_rmse")
    for i,(ax,m,name,col) in enumerate(zip(fig.subplots(1,3),["back","handoff","free"],
                  ["從 v6.5 往來源退","只改原回切期間","全程在兩分支間選"],[TEAL,ORANGE,BLUE],strict=True)):
        vals = data.v65-data[m]
        y = np.arange(len(vals))
        ax.barh(y,vals,color=col,height=.59)
        for j,v in enumerate(vals):
            ax.text(v+.0008,j,f"{v:.5f}",va="center",size=9)
        ax.set_title(name,weight="bold",pad=10)
        ax.set_yticks(y,vals.index if i==0 else [])
        ax.set_ylim(9.65,-.65)
        ax.set_xlim(0,.069)
        ax.axhline(4.5,ls="--",lw=.8,color="#8097ab")
        ax.grid(axis="x",color=plots.GRID,lw=.7)
        ax.set_axisbelow(True)
    fig.text(.044,.069,"所有長條都使用真值逐窗挑選最佳權重，僅供估算改善上限。0.00000 含四捨五入後接近零的情形。",size=10)
    fig.savefig(OUT/"limits.png",dpi=130)


def table(frame):
    rows = ["| 方法 | 健康 MAE | 退化 RMSE | 全期 RMSE | 平均高估量 | 大幅高估 | 高估懲罰 | 低估懲罰 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m,x in frame.set_index("method").loc[list(NAMES)].iterrows():
        rows.append(f"| {NAMES[m]} | {x.health_mae:.6f} | {x.degrad_rmse:.6f} | {x.rmse:.6f} | "
                    f"{x.positive_mean:.6f} | {x.over_010:.4%} | {x.degrad_over:.6f} | {x.degrad_under:.6f} |")
    return "\n".join(rows)


def main():
    plots.configure()
    attribution,summary,bearing = map(read,["attribution","summary","per_bearing"])
    plot_breakdown(attribution)
    plot_limits(bearing)
    md = ["# 來源端實際預測與離線理想解","[返回研究報告](REPORT.md) · [公式及範圍](PROTOCOL.md)",
          "所有標有「理想」的列都使用真值，只用於診斷。每檔共用一個權重時只最佳化平方誤差。高估相關欄位只看退化期，大幅高估為預測超過參考值 0.10 以上，採嚴格大於。"]
    for fold,name in FOLDS.items():
        md += ["## "+name,table(summary[(summary["sample"]=="all")&(summary.fold==fold)])]
    md += ["## 排除 Bearing2_4，剩下九顆等權",table(summary.query("sample=='omit_Bearing2_4' and fold=='both'"))]
    for name,g in bearing.groupby("bearing"):
        md += ["## "+name,table(g)]
    (OUT/"TABLES.md").write_text("\n\n".join(md)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
