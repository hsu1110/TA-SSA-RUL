"""Rebuild the beginner guide examples from published source-side tables."""
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs/results/task_a"
PLOTS = ROOT / "docs"
INK, GREEN, ORANGE, BLUE = "#193750", "#007561", "#be521c", "#426895"
mpl.rcParams.update({"font.family":"sans-serif",
                      "font.sans-serif":["Microsoft JhengHei","Noto Sans CJK TC","PingFang TC","DejaVu Sans"],
                      "axes.unicode_minus":False,"text.color":INK,"axes.labelcolor":INK,
                      "xtick.color":INK,"ytick.color":INK,"font.size":12,
                      "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#b5c7d1"})


def figure(title,caption):
    fig = Figure(figsize=(12,5.7))
    ax = fig.subplots()
    fig.subplots_adjust(left=.09,right=.957,top=.72,bottom=.185)
    fig.text(.043,.896,title,fontsize=20,weight="bold")
    fig.text(.045,.815,caption,fontsize=12.5)
    ax.set_axisbelow(True)
    ax.grid(axis="y",lw=.75,color="#dce7ed")
    ax.tick_params(length=0,pad=8)
    ax.set_xlabel("檔號（每分鐘一檔）",labelpad=8)
    return fig,ax


def example_fpt():
    x = pd.read_csv(TABLES.parent/"pilot_bearing1_1/rms.csv")
    y = x.horizontal_rms.to_numpy()
    threshold = y[:20].mean()+3*y[:20].std()
    k = np.flatnonzero(np.convolve((y[20:]>threshold).astype(int),np.ones(5),"valid")==5)[0]+21
    assert k==70
    fig,ax = figure("如何標記退化起點？看連續五次的振動變化",
                    "Bearing1_1 的水平振動。第 67、68 檔也曾越線，但第 69 檔又降回門檻以下。")
    part = x[x.file_idx.between(59,75)]
    ax.axvspan(k-.32,k+4.32,color="#dcf3ec")
    ax.axhline(threshold,color=ORANGE,lw=1.8,ls="--")
    ax.plot(part.file_idx,part.horizontal_rms,"o-",color=BLUE,lw=2,ms=6)
    ax.scatter(range(k,k+5),y[k-1:k+4],s=80,color=GREEN,zorder=5)
    ax.set(xlim=(58.6,75.4),ylim=(min(.70,part.horizontal_rms.min()-.01),.978),ylabel="振動強度（RMS）")
    ax.set_xticks(part.file_idx)
    ax.text(59.1,threshold+.012,f"門檻 {threshold:.4f}",color=ORANGE,weight="bold")
    ax.text(70,.738,"第 70 檔起連續越線\n到第 74 檔才能確認",color=GREEN,weight="bold")
    fig.text(.045,.03,"這是研究用的離線分界。模型在第 70 檔做預測時，看不到第 71 至 74 檔。",size=11)
    fig.savefig(PLOTS/"fpt_example.png",dpi=135)


def example_rul():
    df = pd.read_csv(TABLES/"source_loco/v6/curves.csv")
    x = df.query("bearing=='Bearing1_5' and seed==42").sort_values("file")
    assert tuple(x.iloc[0][["fpt","first_skip"]])==(30,36)
    fig,ax = figure("同一顆軸承，健康時更準，退化後仍可能高估",
                    "工況 2 → 1，Bearing1_5，seed 42。越接近深色虛線越好，高於虛線表示預估壽命偏長。")
    ax.axvspan(1,30,color="#e2f4eb")
    ax.axvspan(30,52,color="#fff3e4")
    for m,color,label,style in [("Source-Only",BLUE,"原模型","-"),("v6",GREEN,"v6","-"),
                                ("truth",INK,"參考壽命","--")]:
        ax.plot(x.file,x[m],lw=2.25,ls=style,label=label,color=color)
    for n in (18,36):
        ax.axvline(n,color="#7a858f",lw=1,ls=":")
        for m,color in (("Source-Only",BLUE),("v6",GREEN),("truth",INK)):
            ax.scatter(n,x.loc[x.file==n,m],s=50,color=color,edgecolor="white",zorder=5)
    ax.text(2,.68,"健康期",color=GREEN,weight="bold")
    ax.text(41.5,.94,"退化期",color=ORANGE,weight="bold")
    ax.text(17.5,.52,"第 18 檔\nv6 較接近 1",ha="right",color=GREEN)
    ax.text(35.5,.36,"第 36 檔\n原模型較接近參考值",ha="right",color=BLUE)
    ax.set(xlim=(1,52),ylim=(-.02,1.08),ylabel="標準化剩餘壽命")
    ax.set_xticks([1,10,18,25,30,36,45,52])
    ax.legend(loc="lower left",ncol=3,frameon=False)
    fig.text(.045,.03,"第 30 檔為研究標記的退化起點，第 36 檔模型才停止更新。圖中每個點是同一檔 16 個視窗的平均。",size=11)
    fig.savefig(PLOTS/"rul_example.png",dpi=135)


if __name__=="__main__":
    example_fpt()
    example_rul()
