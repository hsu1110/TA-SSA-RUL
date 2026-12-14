"""Source-only v5.2 comparisons, diagnostic plots and self-contained viewer."""
from importlib import import_module

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

sc = import_module("43_score_loco_v52")
ui = import_module("38_present_loco_v5")
OUT = sc.OUT
LABELS = dict(zip(sc.METHODS, ["Source-Only","v2","立即回切","v4-10","v4.1","v5","v5.1",
                               "原始 1 檔","原始 2 檔","原始 5 檔","平均連續 3 次","v5.2（原始 3 檔）"], strict=True))
ORDER = ["v51","smooth3","raw1","raw2","v52","raw5"]
COLORS = {"v5":"#6b7d9a","v51":"#c16626","v52":"#00786c"}


def summary_figure(counts,summary):
    fig = Figure(figsize=(13,6))
    fig.subplots_adjust(left=.16,right=.978,top=.76,bottom=.18,wspace=.26)
    fig.text(.04,.91,"持續確認減少健康期干預，也延後了部分退化期修正",size=18,weight="bold")
    fig.text(.04,.839,"前兩欄計算停更前有多少檔次的預測與 v5 不同。右欄為工況 2 → 1 的退化期高估懲罰減去 Source-Only。")
    group = counts[counts.fold=="both"]
    vals = [group[group.phase==p].set_index("method").loc[ORDER,"changed"] for p in ["health","degradation"]]
    risk = summary[summary.fold=="c2_to_c1"].set_index("method").degrad_over
    vals.append(risk.loc[ORDER]-risk["Source-Only"])
    for j,(ax,val,title) in enumerate(zip(fig.subplots(1,3),vals,
            ["健康期  /  1,779 檔次","退化期  /  146 檔次","2 → 1 額外高估懲罰"],strict=True)):
        y = np.arange(len(ORDER))
        ax.barh(y,val,color=[COLORS.get(m,"#94aabd") for m in ORDER],height=.57)
        ax.set_yticks(y,[LABELS[m] for m in ORDER] if j==0 else [])
        ax.set_ylim(len(ORDER)-.4,-.6)
        ax.set_xlim(0,val.max()*1.29)
        for i,x in enumerate(val):
            ax.text(x+val.max()*.026,i,str(int(x)) if j<2 else f"{x:.4f}",va="center",size=10)
        ax.set_title(title,pad=12,weight="bold",size=12)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(length=0,pad=6)
        ax.grid(axis="x",color=ui.plots.GRID,lw=.7)
        ax.set_axisbelow(True)
    fig.text(.04,.057,"橘色為 v5.1，綠色為 v5.2。每檔包含 16 個視窗，三個 seed 共用十顆軸承。檔次用於描述干預頻率，分數按軸承等權平均。",size=10)
    fig.savefig(OUT/"comparison.png",dpi=135)


def draw(b,g):
    fig = Figure(figsize=(14,9.3))
    fig.subplots_adjust(left=.072,right=.978,top=.83,bottom=.107,hspace=.32,wspace=.21)
    axes = fig.subplots(3,3,gridspec_kw={"height_ratios":[1,1,.8]})
    fig.text(.045,.95,f"{b}    /    工況 {ui.FOLDS[g.fold.iloc[0]]}",weight="bold",size=17)
    fig.text(.963,.95,"TA-SSA v5.2   /   連續確認",ha="right",size=12)
    legend = [Line2D([],[],color=c,lw=2,label=LABELS[m]) for m,c in COLORS.items()]
    legend += [Line2D([],[],color=ui.plots.INK,ls="--",label="參考 RUL"),
               Line2D([],[],color="#d97600",ls=":",label="離線 FPT"),
               Line2D([],[],color="#33455a",ls="-.",label="首次停更")]
    fig.legend(handles=legend,ncol=6,frameon=False,loc="upper center",bbox_to_anchor=(.5,.93))
    for col,(seed,x) in enumerate(g.groupby("seed")):
        k,h = int(x.first_skip.iloc[0]),int(x.fpt.iloc[0])
        axes[0,col].set_title(f"Seed {seed}    /    FPT {h}    /    停更 {k}",size=11.5)
        center = int(x.loc[(x.v51-x.v52).abs().idxmax(),"file"]) if (x.v51-x.v52).abs().max()>1e-7 else k
        local = x[x.file.between(max(center-10,1),center+10)]
        for i,ax in enumerate(axes[:,col]):
            part = x if i==0 else local
            first,last = part.file.min(),part.file.max()
            ax.set_xlim(first,last)
            if i==0:
                ax.axvspan(local.file.min(),local.file.max(),color="#e6f3f1")
            for u,ls,c in [(k,"-.","#33455a"),(h,":","#d97600")]:
                if first<=u<=last:
                    ax.axvline(u,ls=ls,color=c,lw=1.5)
            ax.grid(axis="y",color=ui.plots.GRID,lw=.65)
            ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
            if i<2:
                for m,c in COLORS.items():
                    ax.plot(part.file,part[m],color=c,lw=1.6,marker="." if i else None)
                ax.plot(part.file,part.truth,color=ui.plots.INK,lw=1.25,ls="--")
                if i==0:
                    ax.set_ylim(-.03,1.04)
            else:
                ax.step(part.file,part.raw_count.clip(upper=3),where="mid",
                        color="#00786c",lw=1.7,label="連續檔數（3 以上顯示 3）")
                ax.plot(part.file,part.z.clip(lower=-1,upper=4),color="#6476a9",marker=".",label="原始 z（-1 至 4）")
                ax.axhline(1,ls=":",color="#c16626",label="漂移門檻")
                ax.set_ylim(-1.2,4.3)
                ax.set_yticks([-1,0,1,2,3,4])
                ax.set_xlabel("檔號")
            if not col:
                ax.set_ylabel(["全期 RUL","局部 RUL","連續檔數與漂移"][i])
    fig.legend(*axes[2,1].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.004),
               ncol=3,frameon=False)
    fig.savefig(OUT/f"{b}.png",dpi=115)


def main():
    ui.plots.configure()
    curves, raw, per, summary, counts = [pd.read_csv(OUT/(name+".csv")) for name in
                         ["curves","per_seed","per_bearing","summary","counts"]]
    summary_figure(counts,summary)
    intro = ("v5.2 在停更前要求原始漂移連續三檔大於 1。確認後才套用 v5.1 額外限制，未確認時沿用 v5。"
             "高估與低估懲罰分別除以全部退化視窗數。每顆每次重播先計分，再等權平均。")
    md = ["# Task A　v5.2 逐顆比較","[分析報告](REPORT.md) · [離線圖表](viewer.html)",intro]
    page = ["""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Task A | v5.2</title><style>body{max-width:1220px;margin:2em auto;padding:0 2%;font:16px/1.65 'Microsoft JhengHei',sans-serif;color:#183348}
    h2,summary{color:#006f63}img{width:100%;height:auto}summary{cursor:pointer;font-weight:bold;font-size:1.18em;padding:10px}
    div{overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font-size:14px;text-align:right;font-variant-numeric:tabular-nums}
    td{padding:5px 8px;border-bottom:1px solid #dae5ea}td:first-child{text-align:left}tr:first-child{background:#203e58;color:white}
    tr:last-child{background:#dcf4ed}tr:nth-child(8){background:#fef2dc}details{border-top:1px solid #c8d9dd;margin:10px 0}
    h1{font-size:27px}section{padding:14px;background:#f0f7f9}</style><h1>Task A　v5.2 停更前的連續確認</h1>
    <section>相對 v5.1，十顆軸承的三 seed 平均健康 MAE 和全期 RMSE 都下降。工況 2 → 1 的退化 RMSE 和高估代價略增。
    六項條件通過四項，暫不鎖定。工況 3 未參與。</section>""",
            "<p>"+intro+"</p>",ui.image("comparison",OUT)]
    for fold,label in ui.FOLDS.items():
        frame = summary[summary.fold==fold]
        md.extend(["## "+label,ui.table(frame,True,LABELS)])
        page.extend(["<h2>"+label+"</h2>",ui.table(frame,False,LABELS)])
    page.append("<h2>逐顆曲線與分數</h2><p>展開可查看三個 seed。綠底為 v5.1 與 v5.2 檔均預測相差最大處前後各十檔。相同時改用停更點。下圖的範圍限制只用於顯示。</p>")
    for b,g in curves.groupby("bearing",sort=False):
        draw(b,g)
        frame = per[per.bearing==b]
        md.extend([f"## [{b}]({b}.png)",ui.table(frame,True,LABELS)])
        page.extend([f"<details><summary>{b}　工況 {ui.FOLDS[g.fold.iloc[0]]}</summary>",
                     ui.image(b,OUT),ui.table(frame,False,LABELS)])
        for seed,sub in raw[raw.bearing==b].groupby("seed"):
            page.extend([f"<details><summary>Seed {seed}</summary>",ui.table(sub,False,LABELS),"</details>"])
        page.append("</details>")
    (OUT/"SCORES.md").write_text("\n\n".join(md)+"\n",encoding="utf-8")
    (OUT/"viewer.html").write_text("\n".join(page)+"</html>",encoding="utf-8")


if __name__=="__main__":
    main()
