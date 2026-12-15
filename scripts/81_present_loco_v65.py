"""Offline report and plots for the v6.5 source folds."""
from importlib import import_module
from functools import partial

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import pandas as pd

old = import_module("48_present_loco_v53")
v64 = import_module("77_present_loco_v64")
OUT = import_module("80_score_loco_v65").OUT
LABEL = {"Source-Only":"Source-Only","v62":"v6.2","v63":"v6.3","v64":"v6.4","v65":"v6.5",
         "age_only65":"只用時間","vibration_only65":"只用振動","no_release65":"取消撤回",**v64.LABEL}
COLORS = {"Source-Only":"#6b7482","v62":"#447fb4","v63":"#835bb4","v64":"#c26025","v65":"#00765e"}
TITLE = "健康落差基準的信任度"


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def diagnostic(ax,g,i):
    pre = g[g.file<g.first_skip]
    if i==2:
        ax.plot(pre.file,pre.age_score65,color="#356a9e",label="時間權重")
        ax.plot(pre.file,pre.vibration_score65,color="#9563b4",label="持續異常權重")
        ax.plot(pre.file,pre.trust65,color="#00765e",label="信任度")
        ax.set_ylim(-.04,1.04)
    else:
        ax.plot(pre.file,pre.baseline64,color=COLORS["v64"],label="v6.4 原基準")
        ax.plot(pre.file,pre.baseline65,color=COLORS["v65"],ls="--",label="v6.5 有效基準")
        ax.set_ylim(-.005,max(.025,pre.baseline64.max()*1.12))
        ax.set_xlabel("檔號")


def compact(summary,per):
    labels = {k:LABEL[k] for k in ("Source-Only","v62","v63","v64","v65")}
    def table(frame):
        return old.table(frame[frame.method.isin(labels)],True,labels)
    md = ["# Task A　v6.5 與四個主要對照","[研究報告](REPORT.md) · [含消融表](SCORES.md) · [離線圖表](viewer.html)",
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
    fig.text(.04,.855,"v6.5 減 v6.4，剩餘串流等權。綠色向左表示下降，橘色向右表示上升。每欄刻度不同。",size=11)
    data = frame.query("scope=='pooled' and reference=='v64'").reset_index(drop=True)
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
    fig.text(.044,.916,"降低基準信任度，如何改變健康期和退化期的預測？",size=17,weight="bold")
    fig.text(.044,.854,"兩圖均為 seed 42，上排是預測與參考壽命，下排是兩個權重和基準信任度。淡綠底為報告中的例子。",size=10.5)
    axes = fig.subplots(2,2)
    for j,(b,lo,hi,t,phase) in enumerate([("Bearing1_1",30,40,35,"健康"),("Bearing1_3",68,82,79,"退化")]):
        g = curves[(curves.seed==42)&(curves.bearing==b)&curves.file.between(lo,hi)]
        a,z = axes[:,j]
        a.set_title(f"{b}    /    {phase}期    /    FPT {int(g.fpt.iloc[0])}",size=12)
        for ax in (a,z):
            ax.set_xlim(lo,hi)
            ax.grid(axis="y",color=old.ui.plots.GRID,lw=.65)
            ax.axvspan(t-.38,t+.38,color="#def0e9")
            ax.xaxis.set_major_locator(MaxNLocator(7,integer=True))
        a.set_ylim(.74,1.015)
        a.plot(g.file,g.truth,"--",color="#243b52",label="參考 RUL")
        for m in ("v64","v65"):
            a.plot(g.file,g[m],".-",color=COLORS[m],label=LABEL[m],lw=2)
        diagnostic(z,g,2)
        z.set_xlabel("檔號")
    axes[0,0].set_ylabel("平均剩餘壽命")
    axes[1,0].set_ylabel("權重與信任度")
    lines = [line for ax in axes[:,0] for line in ax.lines]
    fig.legend(lines,[line.get_label() for line in lines],loc="lower center",ncol=6,
               frameon=False,bbox_to_anchor=(.5,.035))
    fig.savefig(OUT/"cases.png",dpi=130)


def b24_check(summary, excluded):
    fig = Figure(figsize=(13.2,6.2))
    fig.subplots_adjust(left=.09,right=.966,top=.72,bottom=.21,wspace=.36)
    fig.text(.038,.904,"拿掉 Bearing2_4，退化期改善還在嗎？",size=17,weight="bold")
    fig.text(.038,.818,"每欄為 v6.5 減該對照的退化 RMSE。負值較好。移除該顆的三個 seed 後，其餘九顆等權。",size=11)
    all_data = summary[summary.fold=="both"].set_index("method").degrad_rmse
    without = excluded.query("seeds=='all' and scope=='pooled'").set_index("method").degrad_rmse
    for ax,ref,heading in zip(fig.subplots(1,3),["Source-Only","v64","no_release65"],
                              ["相對 Source-Only","相對 v6.4","相對取消撤回"],strict=True):
        vals = [(d.v65-d[ref])*1e6 for d in (all_data,without)]
        ax.set_title(heading,pad=15,size=12,weight="bold")
        ax.bar([0,1],vals,width=.55,color=["#007965" if v<0 else "#c86735" for v in vals])
        ax.set_xticks([0,1],["全部十顆","排除後九顆"])
        ax.axhline(0,color="#33455a",lw=.9)
        pad = max(map(abs,vals))*.22
        ax.set_ylim(min(0,*vals)-pad,max(0,*vals)+pad)
        for i,v in enumerate(vals):
            ax.text(i,v+(.16 if v>0 else -.16)*pad,f"{v:+.2f}",ha="center",
                    va="bottom" if v>0 else "top",fontsize=11)
        ax.grid(axis="y",lw=.55,color=old.ui.plots.GRID)
        ax.set_axisbelow(True)
    fig.text(.038,.06,"為了看清小差異，圖上數字已放大一百萬倍，各欄刻度不同。左圖比較整套方法，中圖只看信任度，右圖只看撤回加速。",size=10)
    fig.savefig(OUT/"without_bearing2_4.png",dpi=130)


def main():
    old.ui.plots.configure()
    curves,raw,per,summary = map(read,["curves","per_seed","per_bearing","summary"])
    old.summary_plot(read("paired_bearing"),reference="v64",out=OUT,jump=("peak10","十檔最大跳幅"),
                     title="調整基準信任度對十顆軸承的影響",
                     subtitle="三個 seed 平均後的 v6.5 減 v6.4。綠色向左表示下降，橘色向右表示上升。各欄橫軸刻度不同。")
    stability(read("stability"))
    examples(curves)
    b24_check(summary,read("without_bearing2_4"))
    compact(summary,per)
    plot = partial(old.draw,out=OUT,colors=COLORS,labels_map=LABEL,version="v65",
                   axis_labels=["全期 RUL","停更附近 RUL","權重與信任度","落差基準"],
                   heading="TA-SSA v6.5    /    "+TITLE,diagnostic=diagnostic)
    old.render(OUT,curves,raw,per,summary,LABEL,plot,"v6.5",TITLE,"stability",
               "工況 1、2 雙向驗證。綠底為 v6.5，橘底為 v6.4。工況 3 未參與。",
               note="第三列為兩個權重與信任度，第四列是原始與有效基準。下兩列僅繪製停更前資料。")
    viewer = OUT/"viewer.html"
    html = viewer.read_text(encoding="utf-8")
    images = old.ui.image("without_bearing2_4",OUT)+old.ui.image("cases",OUT)
    viewer.write_text(html.replace("</section>","</section>"+images,1),encoding="utf-8")


if __name__=="__main__":
    main()
