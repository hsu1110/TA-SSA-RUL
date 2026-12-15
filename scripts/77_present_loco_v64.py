"""Offline report and plots for the v6.4 source folds."""
from importlib import import_module
from functools import partial

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import pandas as pd

old = import_module("48_present_loco_v53")
v63 = import_module("73_present_loco_v63")
OUT = import_module("76_score_loco_v64").OUT
LABEL = {"Source-Only":"Source-Only","v62":"v6.2","v63":"v6.3","v64":"v6.4",
         "gap_only64":"只加落差基準","release_only64":"只加撤回",**v63.LABEL}
COLORS = {"Source-Only":"#6b7482","v62":"#447fb4","v63":"#c26025","v64":"#00765e"}
TITLE = "區分既有落差與逐步撤回加速"


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def diagnostic(ax,g,i):
    if i==2:
        pre = g[g.file<g.first_skip]
        ax.axhline(0,color="#8496aa",lw=.7)
        ax.plot(pre.file,pre.gap63,color="#356a9e",label="當檔預測落差")
        ax.plot(pre.file,pre.baseline64,color="#9563b4",ls="--",label="歷史基準")
        ax.plot(pre.file,pre.excess64,color="#00765e",label="新增正差")
    else:
        ax.plot(g.file,g.clock63-g.clock,color=COLORS["v63"],label="v6.3 額外領先")
        ax.plot(g.file,g.lead64,color=COLORS["v64"],ls="--",marker=".",label="v6.4 額外領先")
        ax.set_ylim(-.01,max(.04,(g.clock63-g.clock).max()*1.12))
        ax.set_xlabel("檔號")


def compact(summary,per):
    labels = {k:LABEL[k] for k in ("Source-Only","v62","v63","v64")}
    def table(frame):
        return old.table(frame[frame.method.isin(labels)],True,labels)
    md = ["# Task A　v6.4 與三個主要對照","[研究報告](REPORT.md) · [含消融表](SCORES.md) · [離線圖表](viewer.html)",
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
    fig.text(.04,.855,"v6.4 減 v6.3，剩餘串流等權。綠色向左表示下降，橘色向右表示上升。每欄刻度不同。",size=11)
    data = frame.query("scope=='pooled' and reference=='v63'").reset_index(drop=True)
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


def examples(curves):
    fig = Figure(figsize=(13.2,7.4))
    fig.subplots_adjust(left=.082,right=.975,top=.79,bottom=.17,hspace=.28,wspace=.17)
    fig.text(.044,.916,"同樣保留既有落差，健康時減少低估，退化後卻可能高估",size=17,weight="bold")
    fig.text(.044,.854,"兩圖均為 seed 42，使用相同縱軸。淡綠底為報告中的例子，藍色陰影代表高於基準的部分。",size=10.5)
    axes = fig.subplots(2,2)
    for j,(b,lo,hi,t,phase) in enumerate([("Bearing1_1",30,40,35,"健康"),("Bearing1_3",66,77,74,"退化")]):
        g = curves[(curves.seed==42)&(curves.bearing==b)&curves.file.between(lo,hi)]
        a,z = axes[:,j]
        a.set_title(f"{b}    /    {phase}期    /    FPT {int(g.fpt.iloc[0])}",size=12)
        for ax in (a,z):
            ax.set_xlim(lo,hi)
            ax.grid(axis="y",color=old.ui.plots.GRID,lw=.65)
            ax.axvspan(t-.38,t+.38,color="#def0e9")
            ax.xaxis.set_major_locator(MaxNLocator(7,integer=True))
        a.set_ylim(.80,1.015)
        a.plot(g.file,g.truth,"--",color="#243b52",label="參考 RUL")
        for m in ("v63","v64"):
            a.plot(g.file,g[m],".-",color=COLORS[m],label=LABEL[m],lw=2)
        z.fill_between(g.file,g.gap63,g.baseline64,where=g.gap63>g.baseline64,
                       interpolate=True,color="#cde3f3")
        z.plot(g.file,g.gap63,".-",color="#3679af",label="當檔落差")
        z.plot(g.file,g.baseline64,"--",color="#8459a4",label="歷史基準")
        z.set_ylim(0,.12)
        z.set_xlabel("檔號")
    axes[0,0].set_ylabel("平均剩餘壽命")
    axes[1,0].set_ylabel("v6.2 與來源的落差")
    lines = [line for ax in axes[:,0] for line in ax.lines]
    fig.legend(lines,[line.get_label() for line in lines],loc="lower center",ncol=5,
               frameon=False,bbox_to_anchor=(.5,.035))
    fig.savefig(OUT/"cases.png",dpi=130)


def main():
    old.ui.plots.configure()
    curves,raw,per,summary = map(read,["curves","per_seed","per_bearing","summary"])
    old.summary_plot(read("paired_bearing"),reference="v63",out=OUT,jump=("peak10","十檔最大跳幅"),
                     title="兩階段調整對十顆軸承的影響",
                     subtitle="三個 seed 平均後的 v6.4 減 v6.3。綠色向左表示下降，橘色向右表示上升。各欄橫軸刻度不同。")
    stability(read("stability"))
    examples(curves)
    compact(summary,per)
    plot = partial(old.draw,out=OUT,colors=COLORS,labels_map=LABEL,version="v64",
                   axis_labels=["全期 RUL","停更附近 RUL","停更前落差","回切額外領先"],
                   heading="TA-SSA v6.4    /    "+TITLE,diagnostic=diagnostic)
    old.render(OUT,curves,raw,per,summary,LABEL,plot,"v6.4",TITLE,"stability",
               "工況 1、2 雙向驗證。綠底為 v6.4，橘底為 v6.3。工況 3 未參與。",
               note="第三列為停更前落差與基準，第四列為相對 v6.2 額外領先的回切進度。下兩列顯示至回切第十檔。")
    viewer = OUT/"viewer.html"
    html = viewer.read_text(encoding="utf-8")
    viewer.write_text(html.replace("</section>","</section>"+old.ui.image("cases",OUT),1),encoding="utf-8")


if __name__=="__main__":
    main()
