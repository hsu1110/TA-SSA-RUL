"""Portable source-fold comparison and drift diagnostics for Task A v5.3."""
from importlib import import_module
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

sc = import_module("47_score_loco_v53")
ui = import_module("38_present_loco_v5")
OUT = sc.OUT
LABEL = {"Source-Only":"Source-Only","v4_10":"v4-10","v51":"v5.1","v52":"v5.2","v53":"v5.3",
         "baseline":"只調基準","gradual":"只平滑限制","v5":"v5","v2":"v2","v4_1":"立即回切"}
COLORS = {"Source-Only":"#667186","v4_10":"#8061b3","v51":"#357bc0","v52":"#cc6523","v53":"#007560"}
FIELDS = ["health_mae","degrad_rmse","rmse","pre_peak","trigger_jump","peak10","full_peak",
          "bias","positive_mean","over_rate","over_010","degrad_over","degrad_score","asymmetric_score"]
HEAD = "方法 健康MAE 退化RMSE 全期RMSE 停更前峰值 停更首跳 十檔峰值 全期峰值 退化偏差 平均高估量 高估率 高估>0.10 高估懲罰 退化分數 全期分數".split()


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def table(part,md=False,labels=LABEL):
    x = part.set_index("method")
    assert set(x.index)==set(labels) and x.index.is_unique
    rows = []
    for m in labels:
        cells = [labels[m]]
        for k in FIELDS:
            fmt = ".2%" if k in ["over_rate","over_010"] else ".4f" if k in FIELDS[-3:] else ".6f"
            cells.append(format(x.at[m,k],fmt))
        rows.append(cells)
    if md:
        return "\n".join("| "+" | ".join(row)+" |" for row in [HEAD,["---"]+["---:"]*len(FIELDS),*rows])
    return "<div><table>"+"".join("<tr><td>"+"</td><td>".join(row)+"</td></tr>" for row in [HEAD,*rows])+"</table></div>"


def summary_plot(diff,*,reference="v52",out=OUT,jump=("pre_peak","停更前最大跳幅"),title="v5.3 降低健康期誤差，新增的退化期高估代價集中在 Bearing1_5",
                 subtitle="三個 seed 平均後的 v5.3 減 v5.2。綠色向左代表下降，橘色向右代表上升。各欄橫軸刻度不同。"):
    data = diff[diff.reference==reference].sort_values(["fold","bearing"])
    fig = Figure(figsize=(14.5,6.7))
    fig.subplots_adjust(left=.075,right=.982,top=.77,bottom=.16,wspace=.27)
    fig.text(.04,.918,title,weight="bold",size=17)
    fig.text(.04,.848,subtitle,size=11)
    for i,(ax,k,c) in enumerate(zip(fig.subplots(1,5),
            ["health_mae","degrad_rmse","rmse",jump[0],"degrad_over"],
            ["健康 MAE","退化 RMSE","全期 RMSE",jump[1],"退化高估懲罰"],strict=True)):
        y = np.arange(len(data))
        x = data[k].to_numpy()
        ax.barh(y,x,color=np.where(x<0,"#007965","#c86735"),height=.56)
        ax.set_yticks(y,[b.replace("Bearing","B") for b in data.bearing] if not i else [])
        ax.set_ylim(9.6,-.6)
        ax.axvline(0,color="#304762",lw=.85)
        ax.axhline(4.5,color="#879db1",ls="--",lw=1)
        pad = np.abs(x).max()*.1
        ax.set_xlim(min(0.,x.min())-pad,max(0.,x.max())+pad)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.set_title(c,weight="bold",pad=10,size=11)
        ax.tick_params(length=0,pad=6,labelsize=9.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=ui.plots.GRID,lw=.65)
    fig.text(.04,.04,"上半部為工況 1 → 2，下半部為工況 2 → 1。高估懲罰以所有退化視窗為分母。圖中接近零的差值請參照逐顆表。")
    fig.savefig(out/"comparison.png",dpi=130)


def drift_plot(curves):
    fig = Figure(figsize=(13,7.3))
    fig.subplots_adjust(left=.085,right=.98,top=.77,bottom=.125,hspace=.33,wspace=.2)
    fig.text(.042,.926,"同一個漂移門檻，兩種不同的限制效果",size=17,weight="bold")
    fig.text(.042,.867,"左圖為健康期的持續偏移，右圖為退化初期仍在調整的基準。兩圖均使用 seed 42，灰點標示允許更新基準的檔案。")
    axes = fig.subplots(2,2)
    for j,(b,lo,hi,title) in enumerate([("Bearing2_3",25,95,"健康期長漂移"),("Bearing1_5",18,38,"接近退化起點")]):
        part = curves[(curves.bearing==b)&(curves.seed==42)&curves.file.between(lo,hi)]
        h,k = int(part.fpt.iloc[0]),int(part.first_skip.iloc[0])
        axes[0,j].set_title(f"{b}    /    {title}    /    FPT {h}，停更 {k}",size=11)
        for ax in axes[:,j]:
            ax.set_xlim(lo,hi)
            if lo<=h<=hi:
                ax.axvline(h,color="#ba7200",ls=":",lw=2)
            if lo<=k<=hi:
                ax.axvline(k,color="#34445d",ls="-.",lw=1.2)
            ax.grid(axis="y",color=ui.plots.GRID,lw=.7)
            ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
        ax = axes[0,j]
        ax.plot(part.file,part.mean_z,color="#4b77ba",label="三檔平均漂移")
        ax.plot(part.file,part.offset,color="#007965",lw=2,label="當檔使用的偏移基準")
        keep = part[part.update_allowed==1]
        ax.scatter(keep.file,keep.offset,s=12,color="#8597a9",zorder=4)
        ax.legend(loc="upper left",fontsize=9,framealpha=.85)
        ax = axes[1,j]
        for m in ["v52","v53"]:
            ax.plot(part.file,part[m],color=COLORS[m],lw=2,label=LABEL[m])
        ax.plot(part.file,part.truth,color="#26425a",ls="--",label="參考 RUL")
        ax.legend(loc="lower left",ncol=3,fontsize=9)
        ax.set_xlabel("檔號")
    axes[0,0].set_ylabel("標準化距離")
    axes[1,0].set_ylabel("檔均 RUL")
    fig.text(.04,.027,"橘色虛線為離線 FPT，深色點畫線為首次停更。基準值由前一檔更新，停更後停止調整。")
    fig.savefig(OUT/"drift.png",dpi=125)


def draw(b,g,*,out=OUT,colors=COLORS,labels_map=LABEL,version="v53",handoff=False,axis_labels=None,
         heading="TA-SSA v5.3    /    自適應漂移基準與漸進限制",diagnostic=None):
    fig = Figure(figsize=(14.6,10.5))
    fig.subplots_adjust(left=.066,right=.98,top=.846,bottom=.106,hspace=.34,wspace=.2)
    axes = fig.subplots(4,3,gridspec_kw={"height_ratios":[1.08,1,.83,.8]})
    fig.text(.043,.948,f"{b}    /    工況 {ui.FOLDS[g.fold.iloc[0]]}",weight="bold",size=17)
    fig.text(.96,.948,heading,ha="right",size=12)
    legend = [Line2D([],[],color=c,lw=2,label=labels_map[m]) for m,c in colors.items()]
    legend += [Line2D([],[],color=ui.plots.INK,ls="--",label="參考 RUL"),
               Line2D([],[],color="#d97600",ls=":",label="離線 FPT"),
               Line2D([],[],color="#33455a",ls="-.",label="首次停更")]
    fig.legend(handles=legend,ncol=8,frameon=False,loc="upper center",bbox_to_anchor=(.5,.935))
    for col,(seed,x) in enumerate(g.groupby("seed")):
        k,h = int(x.first_skip.iloc[0]),int(x.fpt.iloc[0])
        axes[0,col].set_title(f"Seed {seed}    /    FPT {h}    /    停更 {k}",size=11.5)
        local = x[x.file.between(k-14,k+10)]
        for i,ax in enumerate(axes[:,col]):
            part = local if i==1 else x
            first,last = part.file.min(),part.file.max()
            ax.set_xlim(first,last)
            if i!=1:
                ax.axvspan(local.file.min(),local.file.max(),color="#e9f4f2")
            if i>=2:
                part = part[part.file.between(max(1,k-4) if handoff else 1,k+9)]
                first = part.file.min()
                ax.set_xlim(first,part.file.max())
                last = part.file.max()
            for u,ls,c in [(k,"-.","#33455a"),(h,":","#d97600")]:
                if first<=u<=last:
                    ax.axvline(u,ls=ls,color=c,lw=1.5)
            ax.grid(axis="y",color=ui.plots.GRID,lw=.65)
            ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
            if i<2:
                for m,c in colors.items():
                    ax.plot(part.file,part[m],color=c,lw=1.8 if m==version else 1.25,marker="." if i else None)
                ax.plot(part.file,part.truth,color=ui.plots.INK,lw=1.25,ls="--")
                if i==0:
                    ax.set_ylim(-.03,1.04)
            elif diagnostic is not None:
                diagnostic(ax,part,i)
            elif i==2:
                ax.plot(part.file,part.mean_z.clip(-1,5),color="#3a71b1",label="三檔平均漂移（顯示 -1 至 5）")
                ax.plot(part.file,part.offset,color="#007965",lw=2,label="漂移基準偏移量")
                ax.set_ylim(-1.2,5.2)
            else:
                ax.plot(part.file,part.target_extra,color="#d4732a",label="額外限制目標")
                ax.plot(part.file,part.smooth_extra,color="#007965",label="平滑後額外限制")
                ax.plot(part.file,part.effective_positive,color="#734c9b",ls="--",label="正偏移有效來源權重")
                ax.set_ylim(-.05,1.06)
                ax.set_xlabel("檔號")
            if not col:
                names = axis_labels or ["全期 RUL","停更附近 RUL","預測差" if handoff else "漂移與基準",
                                        "正差回切進度" if handoff else "限制與權重"]
                ax.set_ylabel(names[i])
    handles, labels = [],[]
    for ax in axes[2:,1]:
        hs,ls = ax.get_legend_handles_labels()
        handles.extend(hs)
        labels.extend(ls)
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.01),ncol=5,frameon=False,fontsize=9.6)
    fig.savefig(out/f"{b}.png",dpi=115)


def main():
    ui.plots.configure()
    curves, raw, per, summary = map(read,["curves","per_seed","per_bearing","summary"])
    summary_plot(read("paired_bearing"))
    drift_plot(curves)
    render(OUT,curves,raw,per,summary,LABEL,draw,"v5.3","自適應健康漂移基準與漸進限制","drift",
           "相對 v5.2，十顆軸承的平均健康 MAE 均下降，停更前最大跳幅降低 15.8%。工況 2 → 1 的退化 RMSE 與高估懲罰仍高於來源。"
           "六項條件通過四項，暫不鎖定。工況 3 未參與。")


def render(out,curves,raw,per,summary,labels,plot,version,heading,detail,conclusion,
           note="下兩列顯示至回切第十檔，漂移刻度裁切只用於顯示。"):
    def tab(frame,md=False):
        return table(frame,md,labels)

    intro = ("每個方向五顆，三個 seed。各顆先逐窗計分，再等權平均。偏差及高估指標只算退化期，高估懲罰及平均高估量的分母涵蓋所有退化視窗。"
             "峰值取相鄰兩檔平均 RUL 差的絕對值最大值。停更首跳是停更當檔與上一檔的差，十檔從首跳起算。")
    md = [f"# Task A　{version} 逐顆比較","[分析報告](REPORT.md) · [離線圖表](viewer.html)",intro]
    page = ["""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Task A | %s</title><style>body{max-width:1300px;margin:2em auto;padding:0 2%%;font:16px/1.65 'Microsoft JhengHei',sans-serif;color:#183348}
    h2,summary{color:#006f63}img{width:100%%;height:auto}summary{cursor:pointer;font-weight:bold;font-size:1.18em;padding:10px}
    div{overflow:auto}table{border-collapse:separate;border-spacing:0;white-space:nowrap;width:100%%;font-size:14px;text-align:right;font-variant-numeric:tabular-nums}
    td{padding:5px 8px;border-bottom:1px solid #dae5ea}td:first-child{text-align:left;position:sticky;left:0;background:inherit}tr{background:white}tr:first-child{background:#203e58;color:white}
    tr:nth-child(%d){background:#dcf4ed}tr:nth-child(%d){background:#fef2dc}details{border-top:1px solid #c8d9dd;margin:10px 0}
    h1{font-size:27px}section{padding:14px;background:#f0f7f9}</style><h1>Task A　%s %s</h1>
    <section>%s</section>""" % (version,list(labels).index(version.replace(".",""))+2,
                                list(labels).index(version.replace(".",""))+1,version,heading,conclusion),
            "<p>"+intro+"</p>",ui.image("comparison",out),ui.image(detail,out)]
    for fold,label in ui.FOLDS.items():
        frame = summary[summary.fold==fold]
        md.extend(["## "+label,tab(frame,True)])
        page.extend(["<h2>"+label+"</h2>",tab(frame)])
    page.append(f"<h2>逐顆曲線與分數</h2><p>展開軸承可查看各 seed。綠底為第二列的放大範圍。{note}表格可向右捲動。</p>")
    for b,g in curves.groupby("bearing",sort=False):
        plot(b,g)
        frame = per[per.bearing==b]
        md.extend([f"## [{b}]({b}.png)",tab(frame,True)])
        page.extend([f"<details><summary>{b}　工況 {ui.FOLDS[g.fold.iloc[0]]}</summary>",ui.image(b,out),tab(frame)])
        for seed,sub in raw[raw.bearing==b].groupby("seed"):
            page.extend([f"<details><summary>Seed {seed}</summary>",tab(sub),"</details>"])
        page.append("</details>")
    (out/"SCORES.md").write_text("\n\n".join(md)+"\n",encoding="utf-8")
    (out/"viewer.html").write_text("\n".join(page)+"</html>",encoding="utf-8")


if __name__=="__main__":
    main()
