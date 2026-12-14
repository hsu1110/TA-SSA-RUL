"""Present the pre-stop ablations. Curves include the identical v5 handoff."""
from importlib import import_module

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

sc = import_module("40_score_loco_v51")
ui = import_module("38_present_loco_v5")
OUT = sc.OUT
LABELS = dict(zip(sc.METHODS, ["Source-Only","v2","立即回切","v4-10","v4.1","v5（降幅）",
                              "停更前不限制","停更前只看漂移","v5.1（兩者取大）"],strict=True))
COLORS = {"Source-Only":"#77849b","v5":"#c76726","v51":"#00776b"}


def draw(b,g):
    fig = Figure(figsize=(14,9))
    fig.subplots_adjust(left=.067,right=.98,top=.825,bottom=.113,hspace=.34,wspace=.22)
    axes = fig.subplots(3,3,gridspec_kw={"height_ratios":[1,1,.8]})
    fig.text(.04,.948,f"{b}    /    工況 {ui.FOLDS[g.fold.iloc[0]]}",weight="bold",size=17)
    fig.text(.963,.948,"TA-SSA v5.1   /   停更前限制",ha="right",size=12)
    legend = [Line2D([],[],color=c,lw=2,label=LABELS[m]) for m,c in COLORS.items()]
    legend += [Line2D([],[],color=ui.plots.INK,ls="--",label="參考 RUL"),
               Line2D([],[],color="#d97600",ls=":",label="離線 FPT"),
               Line2D([],[],color="#33455a",ls="-.",label="首次停更")]
    fig.legend(handles=legend,ncol=6,frameon=False,loc="upper center",bbox_to_anchor=(.5,.924))
    for col,(seed,x) in enumerate(g.groupby("seed")):
        k,h = int(x.first_skip.iloc[0]),int(x.fpt.iloc[0])
        axes[0,col].set_title(f"Seed {seed}    /    FPT {h}    /    停更 {k}",size=11.5)
        local = x[x.file.between(k-15,k+5)]
        for i,ax in enumerate(axes[:,col]):
            part = x if i==0 else local
            first,last = part.file.min(),part.file.max()
            ax.set_xlim(first,last)
            ax.axvspan(k,last,color="#ecf2f7")
            ax.axvline(k,color="#33455a",ls="-.",lw=1)
            if first<=h<=last:
                ax.axvline(h,color="#d97600",ls=":",lw=2)
            ax.grid(axis="y",color=ui.plots.GRID,lw=.65)
            ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
            if i<2:
                for m,c in COLORS.items():
                    ax.plot(part.file,part[m],color=c,lw=1.5,marker="." if i else None)
                ax.plot(part.file,part.truth,color=ui.plots.INK,lw=1.25,ls="--")
                if i==0:
                    ax.set_ylim(-.03,1.04)
            else:
                for f,c,lab,style in [("limit_strength","#c76726","v5 限制強度","-"),
                       ("combined_strength","#00776b","v5.1 限制強度","--"),
                       ("clock","#5969b3","共同回切權重",":")]:
                    ax.plot(part.file,part[f],color=c,label=lab,ls=style,lw=1.8,marker=".")
                ax.set_ylim(-.06,1.08)
                ax.set_xlabel("檔號")
            if not col:
                ax.set_ylabel(["全期 RUL","停更附近 RUL","權重與強度"][i])
    fig.legend(*axes[2,1].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.006),
               ncol=3,frameon=False)
    fig.savefig(OUT/f"{b}.png",dpi=115)


def main():
    ui.plots.configure()
    curves, raw, per, summary, diff = [pd.read_csv(OUT/(name+".csv")) for name in
                         ["curves","per_seed","per_bearing","summary","paired_bearing"]]
    ui.summary_plot(diff,OUT,"v5","v5.1 相對 v5 的逐顆變化")
    intro = ("停更前比較不限制、只看來源預測降幅、只看特徵漂移，以及兩者取大。這四組從停更當檔起完全相同。"
             "高估與低估懲罰均以全部退化視窗為分母。每顆先算每次重播分數，再等權平均。")
    md = ["# Task A　v5.1 逐顆比較","[分析報告](REPORT.md) · [離線圖表](viewer.html)",intro]
    page = ["""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Task A | v5.1</title><style>body{max-width:1220px;margin:2em auto;padding:0 2%;font:16px/1.65 'Microsoft JhengHei',sans-serif;color:#183348}
    h2,summary{color:#006f63}img{width:100%;height:auto}summary{cursor:pointer;font-weight:bold;font-size:1.18em;padding:10px}
    div{overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font-size:14px;text-align:right;font-variant-numeric:tabular-nums}
    td{padding:5px 8px;border-bottom:1px solid #dae5ea}td:first-child{text-align:left}tr:first-child{background:#203e58;color:white}
    tr:last-child{background:#dcf4ed}tr:nth-child(7){background:#fef2dc}details{border-top:1px solid #c8d9dd;margin:10px 0}
    h1{font-size:27px}section{padding:14px;background:#f0f7f9}</style><h1>Task A　v5.1 停更前漂移實驗</h1>
    <section>工況 2 → 1 的退化 RMSE 從 v5 的 0.24359 降至 0.24123。來源模型為 0.23983。十顆平均各自的三次訓練後，健康 MAE 均比 v5 高。六項選擇條件通過四項，暫不鎖定。工況 3 未參與。</section>""",
            "<p>"+intro+"</p>",ui.image("comparison",OUT)]
    for fold,label in ui.FOLDS.items():
        frame = summary[summary.fold==fold]
        md.extend(["## "+label,ui.table(frame,True,LABELS)])
        page.extend(["<h2>"+label+"</h2>",ui.table(frame,False,LABELS)])
    page.append("<h2>逐顆曲線與分數</h2><p>展開軸承可比較三個 seed。灰底為停更當檔起，兩條預測重合。曲線為逐窗裁切後的檔均值。</p>")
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
