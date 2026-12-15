"""Offline report and plots for the v6.3 source folds."""
from importlib import import_module
from functools import partial

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import pandas as pd

old = import_module("48_present_loco_v53")
v62 = import_module("69_present_loco_v62")
OUT = import_module("72_score_loco_v63").OUT
LABEL = {"Source-Only":"Source-Only","v6":"v6","v61":"v6.1","v62":"v6.2",
         "v63":"v6.3","pre_guard":"只改停更前","fast_return":"只加快正差回切",**v62.LABEL}
COLORS = {"Source-Only":"#6b7482","v6":"#835bb4","v61":"#447fb4","v62":"#c26025","v63":"#00765e"}
TITLE = "停更前限制高估與加快正差回切"


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def diagnostic(ax,g,i):
    if i==2:
        ax.plot(g.file,g.risk63,color="#356a9e",label="高估風險訊號")
        ax.plot(g.file,g.pre_fraction,color="#9563b4",ls="--",label="停更前移除比例")
        ax.plot(g.file,g.post_fraction,color="#00765e",label="回切中移除比例")
    else:
        ax.plot(g.file,g.clock,color=COLORS["v62"],label="v6.2 回切進度")
        ax.plot(g.file,g.clock63,color=COLORS["v63"],ls="--",label="v6.3 正差回切進度")
        ax.set_xlabel("檔號")
    ax.set_ylim(-.04,1.04)


def compact(summary,per):
    labels = {k:LABEL[k] for k in ("Source-Only","v6","v61","v62","v63")}
    def table(frame):
        return old.table(frame[frame.method.isin(labels)],True,labels)
    md = ["# Task A　v6.3 與四個主要對照","[研究報告](REPORT.md) · [含消融表](SCORES.md) · [離線圖表](viewer.html)",
          "三個 seed 等權平均。誤差依視窗計算，跳幅取相鄰檔平均預測差的絕對值，十檔由停更首跳起算。高估相關指標只計退化期。"]
    for fold,name in old.ui.FOLDS.items():
        md.extend(["## "+name,table(summary[summary.fold==fold])])
    for b,g in per.groupby("bearing",sort=False):
        md.extend([f"## [{b}]({b}.png)",table(g)])
    (OUT/"COMPARISON.md").write_text("\n\n".join(md)+"\n",encoding="utf-8")


def stability(frame):
    fig = Figure(figsize=(14.6,7.8))
    fig.subplots_adjust(left=.117,right=.973,top=.79,bottom=.16,wspace=.25)
    fig.text(.04,.92,"每次拿掉一顆軸承或一個 seed，剩下的結果是否仍有改善？",weight="bold",size=17)
    fig.text(.04,.855,"v6.3 減 v6.2，剩餘串流等權。綠色向左表示下降，橘色向右表示上升。每欄刻度不同。",size=11)
    data = frame.query("scope=='pooled' and reference=='v62'").reset_index(drop=True)
    assert len(data)==13
    labels = [str(v).replace("Bearing","B") if i<10 else "Seed "+str(v)
              for i,v in enumerate(data.excluded)]
    for i,(ax,k,name) in enumerate(zip(fig.subplots(1,5),
            ["health_mae","degrad_rmse","rmse","peak10","degrad_over"],
            ["健康 MAE","退化 RMSE","全期 RMSE","十檔峰值","高估懲罰"],strict=True)):
        x = data[k]
        ax.barh(data.index,x,color=["#007965" if v<0 else "#c86735" for v in x],height=.57)
        ax.set_yticks(data.index,labels if not i else [])
        ax.set_ylim(12.6,-.6)
        ax.axvline(0,color="#304762",lw=.85)
        for y in (4.5,9.5):
            ax.axhline(y,color="#879db1",ls="--",lw=1)
        ax.set_title(name,weight="bold",pad=10,size=11)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.ticklabel_format(style="sci",axis="x",scilimits=(-3,3))
        ax.tick_params(length=0,pad=5,labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=old.ui.plots.GRID,lw=.65)
    fig.text(.04,.042,"左側為排除的項目。前十列各保留九顆、三個 seed，後三列各保留十顆、兩個 seed。沿用相同模型，不重新訓練。")
    fig.savefig(OUT/"stability.png",dpi=130)


def main():
    old.ui.plots.configure()
    curves,raw,per,summary = map(read,["curves","per_seed","per_bearing","summary"])
    old.summary_plot(read("paired_bearing"),reference="v62",out=OUT,jump=("peak10","十檔最大跳幅"),
                     title="兩階段調整對十顆軸承的影響",
                     subtitle="三個 seed 平均後的 v6.3 減 v6.2。綠色向左表示下降，橘色向右表示上升。各欄橫軸刻度不同。")
    stability(read("stability"))
    compact(summary,per)
    plot = partial(old.draw,out=OUT,colors=COLORS,labels_map=LABEL,version="v63",
                   axis_labels=["全期 RUL","停更附近 RUL","高估控制","回切進度"],
                   heading="TA-SSA v6.3    /    "+TITLE,diagnostic=diagnostic)
    old.render(OUT,curves,raw,per,summary,LABEL,plot,"v6.3",TITLE,"stability",
               "工況 1、2 雙向驗證。綠底為 v6.3，橘底為 v6.2。工況 3 未參與。",
               note="第三列為風險與正差移除比例，第四列比較兩版回切時鐘。下兩列顯示至回切第十檔。")


if __name__=="__main__":
    main()
