"""Render a portable report with paired errors and the actual adaptive clocks."""
import base64
from importlib import import_module

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

score = import_module("29_score_loco_v41")
plots = import_module("27_plot_loco_v4")
OUT = score.OUT
MAIN = score.METHODS[:5]
LABELS = dict(zip(score.METHODS, ["Source-Only", "v2", "立即切換", "v4-10", "v4.1", "僅漂移", "僅預測差"]))
COLORS = ["#5a6479", "#be701c", "#bd4860", "#5164bb", "#007660"]
FIELDS = ["health_mae", "degrad_rmse", "rmse", "trigger_jump", "peak10", "bias", "positive_mean", "over_010"]
HEAD = ["方法", "切換檔數", "健康 MAE", "退化 RMSE", "全期 RMSE", "首跳", "10 檔峰值", "退化偏差", "平均高估量", "高估 > 0.10"]


def bearing_plot(name, data, runs):
    fig = Figure(figsize=(14.5, 10))
    fig.subplots_adjust(left=.072, right=.982, bottom=.108, top=.856, wspace=.20, hspace=.37)
    axes = fig.subplots(4, 3, gridspec_kw={"height_ratios": [1.25, 1.2, .77, .76]})
    fig.text(.04, .953, name + "    /    工況 " + data.fold.iloc[0].replace("c", "").replace("_to_", " → "),
             fontsize=17, weight="bold")
    fig.text(.96, .953, "TA-SSA v4.1    /    來源端雙向驗證", ha="right", fontsize=12)
    legend = [Line2D([], [], lw=2, color=c, label=LABELS[m]) for m, c in zip(MAIN, COLORS)]
    legend += [Line2D([], [], color=plots.INK, ls="--", label="參考 RUL"),
               Line2D([], [], color="#dc8700", ls=":", lw=2, label="離線 FPT"),
               Line2D([], [], color="#354559", ls="-.", label="首次停更")]
    fig.legend(handles=legend, loc="upper center", ncol=8, frameon=False, bbox_to_anchor=(.5, .935))
    for col, (seed, g) in enumerate(data.groupby("seed")):
        k, h = int(g.first_skip.iloc[0]), int(g.fpt.iloc[0])
        length = int(runs.loc[(seed, "v41"), "length"])
        lo, hi = k-3, k+11
        local = g[g.file.between(lo, hi)]
        axes[0,col].set_title(f"Seed {seed}   /   FPT {h}   /   停更 {k}   /   切換 {length} 檔", fontsize=11.5)
        for r, ax in enumerate(axes[:, col]):
            f = g if r == 0 else local
            ax.set_xlim(f.file.min(), f.file.max())
            ax.grid(axis="y", color=plots.GRID, lw=.75)
            ax.set_axisbelow(True)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            ax.axvspan(k, k+length-1, color="#def3ec", zorder=-2)
            ax.axvline(k, color="#354559", ls="-.", lw=1, zorder=4)
            if r == 0 or lo <= h <= hi:
                ax.axvline(h, color="#dc8700", ls=":", lw=2, zorder=5)
            if r < 2:
                for i, m in enumerate(MAIN):
                    ax.plot(f.file, f[m], color=COLORS[i], linewidth=2 if i==4 else 1.25,
                            marker="os^Dv"[i] if r else None, markersize=4, mfc="white")
                ax.plot(f.file, f.truth, color=plots.INK, ls="--", lw=1.4)
                if r==0:
                    ax.set_ylim(-.04, 1.05)
            else:
                ax.set_ylim(-.08, 1.11)
                ax.set_yticks([0, .5, 1])
                if r==2:
                    for i in (2,3,4):
                        ax.plot(f.file, f["w_"+MAIN[i]], color=COLORS[i], marker="os^Dv"[i], ms=3.5)
                else:
                    ax.plot(f.file, f.drift_factor, color="#096bba", marker=".", label="漂移 D")
                    ax.plot(f.file, f.gap_factor, color="#af5f17", marker=".", label="預測差 G")
                    ax.plot(f.file, f.drift_factor*f.gap_factor, color="#007660", ls="--", label="D × G")
                    ax.set_xlabel("檔號")
            if col == 0:
                ax.set_ylabel(["全期 RUL", "切換附近 RUL", "來源模型權重", "加速訊號"][r])
    axes[-1,1].legend(loc="upper center", bbox_to_anchor=(.5, -.43), ncol=3, frameon=False)
    fig.savefig(OUT/f"{name}.png", dpi=125)


def changes_plot(per):
    fig = Figure(figsize=(13, 6.8))
    fig.subplots_adjust(left=.125, right=.98, bottom=.15, top=.80, wspace=.33)
    fig.text(.055, .926, "TA-SSA v4.1 與固定 10 檔切換的逐顆差異", fontsize=18, weight="bold")
    fig.text(.055, .868, "三個 seed 的平均值    /    v4.1 減 v4-10    /    負值表示改善，正值表示增加")
    diff = per.xs("v41", level="method") - per.xs("v4_10", level="method")
    diff = diff.sort_index()
    for j, (ax, field, label) in enumerate(zip(fig.subplots(1,4),
            ["degrad_rmse","rmse","peak10","positive_mean"], ["退化 RMSE","全期 RMSE","10 檔最大跳幅","平均高估量"])):
        vals = diff[field].to_numpy()
        y = np.arange(len(diff))
        ax.barh(y, vals, color=np.where(vals<0, "#00816d", "#bd523b"), height=.55)
        ax.axvline(0, color=plots.INK, lw=.8)
        ax.axhline(4.5, color="#9db1bd", ls="--")
        ax.set_title(label, weight="bold", pad=10)
        ax.set_yticks(y, [b.replace("Bearing", "") for _,b in diff.index] if j==0 else [])
        ax.set_ylim(9.6,-.6)
        ax.set_xlim(min(vals.min()*1.13, -.001), max(vals.max()*1.13, .001))
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="x", alpha=.14)
    fig.text(.06, .047, "上半部為工況 1 → 2，下半部為工況 2 → 1。各圖刻度獨立，接近零的差值請參照數值表。")
    fig.savefig(OUT/"comparison.png", dpi=140)


def table(group, methods, md=False):
    rows = []
    for m in methods:
        r = group.loc[m]
        rows.append([LABELS[m], "—" if pd.isna(r.length) else f"{r.length:.2f}"] +
                    [f"{r[k]:.2%}" if k=="over_010" else f"{r[k]:.5f}" for k in FIELDS])
    if md:
        return "\n".join("| " + " | ".join(line) + " |" for line in
                        [HEAD, ["---"]+["---:"]*(len(HEAD)-1), *rows])
    return ('<div class="wide"><table><thead><tr>' + ''.join(f'<th>{c}</th>' for c in HEAD)
            + '</tr></thead><tbody>' + ''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>'
                                             for row in rows)+'</tbody></table></div>')


def picture(stem):
    png = base64.b64encode((OUT/f"{stem}.png").read_bytes()).decode("ascii")
    return f'<img alt="{stem}" src="data:image/png;base64,{png}">'


def main():
    plots.configure()
    curves = pd.read_csv(OUT/"streams.csv.gz")
    per = pd.read_csv(OUT/"per_bearing.csv").set_index(["fold", "bearing", "method"])
    seeds = pd.read_csv(OUT/"per_seed.csv").set_index(["bearing", "seed", "method"]).sort_index()
    summary = pd.read_csv(OUT/"fold_summary.csv").query("scope=='all'").set_index(["fold", "method"])
    changes_plot(per)
    md = ["# v4.1 來源端驗證｜逐顆分期誤差、跳幅與高估", "[研究設計與鎖定判斷](REPORT.md)"]
    intro = '<aside>v4.1 保留了相對來源模型的健康期與全期改善。相對 v4-10，工況 2 → 1 的退化誤差減少，反方向增加，暫不鎖定。點選軸承可查看逐檔訊號。</aside>' + picture("comparison")
    panels = {}
    for fold, g in curves.groupby("fold"):
        title = "工況 " + fold.replace("c","").replace("_to_"," → ")
        intro += f"<h2>{title}</h2>" + table(summary.loc[fold], score.METHODS)
        md.extend(["## " + title, table(summary.loc[fold], score.METHODS, True)])
        for b, data in g.groupby("bearing"):
            runs = seeds.loc[b]
            bearing_plot(b, data, runs)
            group = per.loc[(fold,b)]
            panels[b] = picture(b) + "<h2>三個 seed 平均</h2>" + table(group, score.METHODS)
            for seed in (42,123,2026):
                panels[b] += f"<details><summary>Seed {seed}</summary>" + table(runs.loc[seed], score.METHODS) + "</details>"
            lengths = "、".join(str(int(runs.loc[(s,"v41"),"length"])) for s in (42,123,2026))
            md.extend([f"### {b}", f"Seed 42、123、2026 的 v4.1 切換長度依序為 {lengths} 檔。",
                       table(group, score.METHODS, True), f"![{b} 的預測、權重和加速訊號]({b}.png)"])
    (OUT/"SCORES.md").write_text("\n\n".join(md)+"\n",encoding="utf8")
    html = """<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Task A｜v4.1 自適應切換</title><style>
body{margin:auto;padding:22px;color:#18364a;font:16px/1.65 "Microsoft JhengHei",sans-serif;max-width:1320px}
h1{font-size:27px;margin:0}h2{font-size:19px}aside{background:#e9f6f2;border-left:4px solid #007660;padding:12px;margin:15px 0}
nav{display:flex;gap:6px;flex-wrap:wrap;padding:12px 0;position:sticky;top:0;background:white;border-bottom:1px solid #ccdae2}
button{font:inherit;padding:6px 13px;border:0;border-radius:6px;background:#eff4f8;cursor:pointer;color:#18364a}
button[aria-pressed=true]{background:#007660;color:white}img{width:100%;display:block}.wide{overflow:auto}
table{width:100%;font:14px/1.5 Arial,"Microsoft JhengHei",sans-serif;border-collapse:collapse;white-space:nowrap}
td,th{text-align:right;padding:7px 9px;border-bottom:1px solid #d5e2ea}thead{background:#18364a;color:white}
td:first-child,th:first-child{text-align:left}tbody tr:nth-child(5){background:#dff5ed;font-weight:bold}
details{margin:12px 0}summary{cursor:pointer}footer,small{font-size:14px;color:#426076}footer{margin-top:24px}
</style><body><h1>TA-SSA v4.1　自適應切換長度</h1><small>Task A　／　工況 1、2　／　Seed 42、123、2026</small><nav>"""
    html += ''.join(f'<button>{b.replace("Bearing","")}</button>' for b in ["總覽", *panels]) + "</nav>"
    html += "<section>"+intro+"</section>"+''.join("<section hidden>"+v+"</section>" for v in panels.values())
    html += """<footer>淡綠區為 v4.1 切換期。前三檔校準完成後才使用漂移訊號。每檔 16 個視窗，曲線取截斷後的檔平均。峰值為首次停更開始連續 10 次相鄰預測變化的最大絕對值。高估指標只看退化期，平均高估量將負殘差記作 0。高估超過 0.10 的比例以全部退化視窗為分母。</footer>
<script>
const tabs=[...document.querySelectorAll('button')], pages=[...document.querySelectorAll('section')];
function show(i){pages.forEach((p,k)=>p.hidden=i!==k);tabs.forEach((b,k)=>b.setAttribute('aria-pressed',k===i));window.scrollTo(0,0)}
tabs.forEach((b,i)=>b.onclick=()=>show(i));show(0);
</script></body></html>"""
    (OUT/"viewer.html").write_text(html,encoding="utf8")


if __name__ == "__main__":
    main()
