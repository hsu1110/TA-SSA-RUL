"""Publish the source-only v5 comparison, including plots and offline drilldowns."""
import base64
from importlib import import_module

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

score = import_module("37_score_loco_v5")
plots = import_module("27_plot_loco_v4")
OUT = score.OUT
LABELS = dict(zip(score.METHODS, ["Source-Only","v2","立即回切","v4-10","v4.1","只限制 L","只加速 H","v5"], strict=True))
COLORS = {"Source-Only":"#6b7490", "v4_10":"#c16a1c", "v5":"#007c6f"}
FOLDS = {"both":"雙向等權","c1_to_c2":"1 → 2","c2_to_c1":"2 → 1"}


def summary_plot(per, out=OUT, ref="v4_10", title="v5 相對 v4-10 的逐顆變化"):
    diff = per[per.reference==ref].sort_values(["fold","bearing"])
    fig = Figure(figsize=(13,6.4))
    fig.subplots_adjust(left=.09, right=.982, bottom=.16, top=.775, wspace=.32)
    fig.text(.04,.927,title,size=18,weight="bold")
    fig.text(.04,.861,"三個 seed 等權平均。綠色向左表示下降，橘色向右表示上升。前五顆為工況 1 → 2，後五顆為工況 2 → 1。",size=11)
    cols = ["health_mae","degrad_rmse","rmse","degrad_over","degrad_under"]
    for i,(ax,k,title) in enumerate(zip(fig.subplots(1,5), cols,
            ["健康 MAE","退化 RMSE","全期 RMSE","退化高估懲罰","退化低估懲罰"], strict=True)):
        x = diff[k].to_numpy()
        y = np.arange(10)
        ax.barh(y, x, color=np.where(x<0,"#007c6f","#ce6739"), height=.58)
        ax.set_yticks(y,[b.replace("Bearing","B") for b in diff.bearing] if not i else [])
        ax.set_ylim(9.55,-.55)
        ax.axhline(4.5,color="#93a7b6",ls="--")
        ax.set_xlim(min(x.min()*1.1,-.001),max(x.max()*1.12,.001))
        ax.set_title(title, pad=10, weight="bold")
        ax.tick_params(axis="x",labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.grid(axis="x",color=plots.GRID, lw=.6)
        ax.set_axisbelow(True)
        ax.axvline(0,color=plots.INK,lw=.9)
    fig.text(.04,.044,"各欄橫軸刻度獨立。高估與低估懲罰皆除以該顆的全部退化視窗數，再平均三次訓練。")
    fig.savefig(out/"comparison.png",dpi=130)


def draw(name, data):
    fig = Figure(figsize=(14,9))
    fig.subplots_adjust(left=.07,right=.98,top=.835,bottom=.12,hspace=.36,wspace=.2)
    axes = fig.subplots(3,3,gridspec_kw={"height_ratios":[1.1,1.05,.85]})
    fig.text(.04,.945, f"{name}   /   工況 {FOLDS[data.fold.iloc[0]]}",size=17,weight="bold")
    fig.text(.965,.945, "TA-SSA v5   /   來源端驗證",ha="right",size=12)
    legend = [Line2D([],[],color=c,lw=2,label=LABELS[m]) for m,c in COLORS.items()]
    legend += [Line2D([],[],color=plots.INK,ls="--",label="參考 RUL"),
               Line2D([],[],color="#dd8000",ls=":",label="離線 FPT"),
               Line2D([],[],color="#39485d",ls="-.",label="首次停更")]
    fig.legend(handles=legend,loc="upper center",bbox_to_anchor=(.5,.927),frameon=False,ncol=6)
    for col,(seed,g) in enumerate(data.groupby("seed")):
        k,h = int(g.first_skip.iloc[0]), int(g.fpt.iloc[0])
        end = int(g[g.clock==1].file.min())
        local = g[g.file.between(k-9,k+11)]
        axes[0,col].set_title(f"Seed {seed}    FPT {h}    停更 {k}    切換 {end-k+1} 檔",size=11)
        for i, ax in enumerate(axes[:,col]):
            f = g if i==0 else local
            ax.set_xlim(f.file.min(), f.file.max())
            ax.axvspan(k,end,color="#e4f5ef")
            ax.axvline(k,ls="-.",color="#39485d",lw=1.1)
            if f.file.min() <= h <= f.file.max():
                ax.axvline(h,ls=":",color="#dd8000",lw=2)
            ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
            ax.grid(axis="y",color=plots.GRID,lw=.7)
            if i < 2:
                for m,c in COLORS.items():
                    ax.plot(f.file,f[m],color=c,marker="." if i else None,lw=1.65)
                ax.plot(f.file,f.truth,color=plots.INK,ls="--",lw=1.3)
                if i==0:
                    ax.set_ylim(-.03,1.04)
            else:
                for key,label,color,ls in [("fixed_weight","v4-10 時鐘","#c16a1c","-"),
                                           ("clock","v5 時鐘 w","#007c6f","-"),
                                           ("limit_strength","限制強度 r","#7658b0","--"),
                                           ("positive_weight","正偏移有效來源權重","#192e53",":")]:
                    ax.plot(f.file,f[key],label=label,color=color,ls=ls,marker=".",lw=1.65)
                ax.set_ylim(-.05,1.08)
                ax.set_xlabel("檔號")
            if col==0:
                ax.set_ylabel(["全期 RUL","停更附近 RUL","權重與強度"][i])
    axes[2,1].legend(loc="upper center",bbox_to_anchor=(.5,-.35),ncol=4,frameon=False)
    fig.savefig(OUT/f"{name}.png",dpi=115)


def table(data, md=False, labels=LABELS):
    header = "方法 健康MAE 退化RMSE 全期RMSE 全期分數 退化分數 高估懲罰 低估懲罰 高估>0.10 十檔跳幅".split()
    rows = []
    for m,label in labels.items():
        r = data[data.method==m].iloc[0]
        rows.append([label, *[f"{r[k]:.5f}" for k in score.MET[:3]],
                     *[f"{r[k]:.4f}" for k in ("asymmetric_score","degrad_score","degrad_over","degrad_under")],
                     f"{r.over_010:.2%}", f"{r.peak10:.5f}"])
    if md:
        return "\n".join("| "+" | ".join(row)+" |" for row in [header,["---"]+["---:"]*9,*rows])
    return "<div><table>"+"".join("<tr><td>"+"</td><td>".join(row)+"</td></tr>" for row in [header,*rows])+"</table></div>"


def image(name, out=OUT):
    content = base64.b64encode((out/f"{name}.png").read_bytes()).decode()
    return f'<img alt="{name}" src="data:image/png;base64,{content}">'


def main():
    plots.configure()
    curves, summary, bearing, raw, diff = [pd.read_csv(OUT/(k+".csv")) for k in
        ("curves","summary","per_bearing","per_seed","paired_bearing")]
    summary_plot(diff)
    head = "Task A　TA-SSA v5 來源端驗證"
    intro = ("L 從第 4 檔起限制適應模型的正向偏移，H 在停更後依來源預測與模型差異加速回切。v5 同時使用兩者。"
             "誤差先逐顆計分，再對 seed 與軸承等權平均。高估及低估懲罰均以全部退化視窗為分母。")
    md = ["# "+head, "[分析報告](REPORT.md) · [離線圖表](viewer.html)", intro]
    page = ["""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Task A | v5</title><style>body{max-width:1220px;margin:2em auto;padding:0 2%;font:16px/1.6 'Microsoft JhengHei',sans-serif;color:#183348}
    h2,summary{color:#006f63}img{width:100%;height:auto}summary{cursor:pointer;font-weight:bold;font-size:1.18em;padding:10px}
    div{overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font-size:14px;text-align:right;font-variant-numeric:tabular-nums}
    td{padding:5px 8px;border-bottom:1px solid #dae5ea}td:first-child{text-align:left}tr:first-child{background:#203e58;color:white}
    tr:last-child{background:#dcf4ed}tr:nth-child(5){background:#fef2dc}details{border-top:1px solid #c8d9dd;margin:10px 0}
    a{margin-right:1em;color:#14567b}h1{font-size:27px}section{padding:14px;background:#f0f7f9}</style>""",
            "<h1>"+head+"</h1><section>暫不鎖定。v5 降低了工況 2 → 1 相對 v4-10 的高估代價，仍落後 Source-Only。"
            "反方向的低估懲罰上升。工況 3 未參與。</section><p>"+intro+"</p>",image("comparison")]
    for fold,title in FOLDS.items():
        part = summary[summary.fold==fold]
        md.extend(["## "+title,table(part,True)])
        page.extend(["<h2>"+title+"</h2>", table(part)])
    page.append("<h2>逐顆曲線與分數</h2><p>展開軸承可查看三個 seed。綠色底紋表示 v5 回切區間，RUL 曲線為裁切後的逐檔均值。</p>")
    for name,g in curves.groupby("bearing",sort=False):
        draw(name,g)
        x = bearing[bearing.bearing==name]
        md.extend([f"## [{name}]({name}.png)",table(x,True)])
        page.extend([f"<details><summary>{name}　工況 {FOLDS[g.fold.iloc[0]]}</summary>", image(name),table(x)])
        for seed, group in raw[raw.bearing==name].groupby("seed"):
            page.extend([f"<details><summary>Seed {seed}</summary>",table(group),"</details>"])
        page.append("</details>")
    (OUT/"SCORES.md").write_text("\n\n".join(md)+"\n",encoding="utf-8")
    (OUT/"viewer.html").write_text("\n".join(page)+"</html>",encoding="utf-8")


if __name__ == "__main__":
    main()
