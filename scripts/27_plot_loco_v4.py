"""Draw full and transition RUL plots plus a local, self-contained viewer."""
import base64
from importlib import import_module

import numpy as np
import pandas as pd
from matplotlib import font_manager, rcParams
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

score = import_module("26_score_loco_v4")
OUT, METHODS = score.OUT, score.live.METHODS
COLORS = ["#596a82", "#ad6519", "#bb3451", "#7855bb", "#087ab6", "#008060"]
LABELS = ["Source-Only", "v2", "立即", "3 檔", "5 檔", "10 檔"]
INK, GRID = "#17324a", "#dce5ec"


def configure():
    families = {f.name for f in font_manager.fontManager.ttflist}
    rcParams.update({"font.family": next((x for x in ["Microsoft JhengHei", "Noto Sans CJK TC",
                     "Noto Sans CJK JP", "PingFang TC", "WenQuanYi Zen Hei"] if x in families), "sans-serif"),
                     "axes.unicode_minus": False, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": "#b2c4d1",
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10.5})


def draw_bearing(bearing, data):
    fig = Figure(figsize=(15, 9))
    fig.subplots_adjust(left=.065, right=.983, bottom=.103, top=.838, hspace=.38, wspace=.19)
    axes = fig.subplots(3, 3, gridspec_kw={"height_ratios": [1.3, 1.1, .78]})
    fold = data.fold.iloc[0].replace("c", "").replace("_to_", " → ")
    fig.text(.04, .951, f"{bearing}    /    工況 {fold}", weight="bold", fontsize=18)
    fig.text(.96, .953, "TA-SSA v4    /    來源端雙向驗證", ha="right", fontsize=12)
    legend = [Line2D([], [], color=c, lw=2, label=l) for c, l in zip(COLORS, LABELS)]
    legend += [Line2D([], [], color=INK, ls="--", label="參考 RUL"),
               Line2D([], [], color="#dd8400", ls=":", lw=2, label="離線 FPT"),
               Line2D([], [], color="#354559", ls="-.", label="首次停更")]
    fig.legend(handles=legend, loc="upper center", ncol=9, frameon=False, bbox_to_anchor=(.5, .935))
    for col, (seed, g) in enumerate(data.groupby("seed")):
        k, h = int(g.first_skip.iloc[0]), int(g.fpt.iloc[0])
        lo, hi = max(1, k-4), min(len(g), k+12)
        local = g[g.file.between(lo, hi)]
        axes[0, col].set_title(f"Seed {seed}     /     停更 {k}     /     FPT {h}", pad=9, weight="bold")
        for r, ax in enumerate(axes[:, col]):
            frame = g if r == 0 else local
            ax.set_xlim((1, len(g)) if r == 0 else (lo, hi))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            ax.grid(axis="y", color=GRID, lw=.75)
            ax.set_axisbelow(True)
            ax.axvspan(k, min(k+9, len(g)), color="#e7f4f3", zorder=-3)
            ax.axvline(k, color="#354559", ls="-.", lw=1.25, zorder=4)
            if r == 0 or lo <= h <= hi:
                ax.axvline(h, color="#dd8400", lw=2.1, ls=":", zorder=5)
            if r == 0:
                ax.set_ylim(-.04, 1.055)
                # Before and after the ramp, the four v4 traces coincide.
                for i in [0, 1, 5, 4, 3, 2]:
                    ax.plot(g.file, g[METHODS[i]], color=COLORS[i], lw=1.05 if i < 2 else 1.5,
                            alpha=.9, ls="-" if i < 2 else ["-", "--", ":", "-."][i-2])
            if r == 1:
                for i in [0, 1, 2, 3, 4, 5]:
                    ax.plot(frame.file, frame[METHODS[i]], color=COLORS[i], lw=1.6, marker="os^DvP"[i],
                            ms=4.2, mfc="white", mew=1, ls="--" if i < 2 else "-")
                ymin = frame[METHODS+["truth"]].min().min()
                ymax = frame[METHODS+["truth"]].max().max()
                pad = max(.01, (ymax-ymin)*.13)
                ax.set_ylim(ymin-pad, ymax+pad)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            if r != 2:
                ax.plot(frame.file, frame.truth, color=INK, ls="--", lw=1.6)
            else:
                for i in range(2, 6):
                    ax.plot(frame.file, frame["source_weight_"+METHODS[i]], color=COLORS[i], lw=1.8,
                            marker="os^D"[i-2], ms=3.4)
                ax.set_ylim(-.06, 1.08)
                ax.set_yticks([0, .5, 1])
                ax.set_xlabel("檔號")
            if col == 0:
                ax.set_ylabel(["全期 RUL", "切換附近 RUL", "來源模型權重"][r])
    fig.text(.5, .018, "淺色區為共同 10 檔評估區間。每檔平均 16 個視窗，曲線重合時請對照下方權重。局部圖依預測範圍縮放。", ha="center")
    fig.savefig(OUT / f"{bearing}.png", dpi=130)


def draw_summary(summary):
    fig = Figure(figsize=(14, 6.6))
    fig.subplots_adjust(left=.11, right=.98, top=.80, bottom=.12, hspace=.32, wspace=.30)
    axes = fig.subplots(2, 4)
    fig.text(.04, .93, "TA-SSA v4    /    兩個方向的誤差、跳幅與高估", fontsize=18, weight="bold")
    fig.text(.96, .932, "每方向 5 顆 × 3 個 seed    /    數值越低越好", ha="right", fontsize=11)
    for i, fold in enumerate(["c1_to_c2", "c2_to_c1"]):
        g = summary.loc[fold].loc[METHODS]
        for j, (metric, title) in enumerate(zip(["rmse", "degrad_rmse", "peak10", "positive_mean"],
                                                ["全期 RMSE", "退化 RMSE", "10 檔最大跳幅", "退化平均高估量"])):
            ax = axes[i, j]
            y = np.arange(len(g))
            x = g[metric].to_numpy()
            ax.barh(y, x, color=COLORS, height=.55)
            ax.set_xlim(0, x.max()*1.43)
            for yi, xi in zip(y, x):
                ax.text(xi+x.max()*.025, yi, f"{xi:.4f}", va="center", fontsize=10)
            ax.set_yticks(y, LABELS if j == 0 else [""]*len(y))
            ax.invert_yaxis()
            ax.set_xticks([])
            ax.tick_params(length=0)
            ax.spines[["left","bottom"]].set_visible(False)
            if i == 0:
                ax.set_title(title, weight="bold")
            if j == 0:
                ax.set_ylabel(f"工況 {i+1} → {2-i}", weight="bold")
    fig.text(.5, .035, "跳幅採同一停更檔起算的 10 次相鄰變化。平均高估量將低估記作 0，分母為所有退化視窗。各圖橫軸獨立縮放。", ha="center")
    fig.savefig(OUT/"summary.png", dpi=140)


def viewer(summary):
    per = pd.read_csv(OUT/"per_bearing.csv").set_index(["bearing", "method"])
    runs = pd.read_csv(OUT/"per_seed.csv").set_index(["bearing", "seed", "method"]).sort_index()
    headers = {"health_mae": "健康 MAE", "degrad_rmse": "退化 RMSE", "rmse": "全期 RMSE",
               "trigger_jump": "首檔跳幅", "peak10": "最大跳幅", "weight_peak10": "權重效應",
               "bias": "偏差", "positive_mean": "平均高估量", "over_rate": "高估比例", "over_010": "高估 > 0.10"}

    def table(data):
        html = '<div class="wide"><table><thead><tr><th>方法</th>'
        html += ''.join(f'<th>{s}</th>' for s in headers.values()) + '</tr></thead><tbody>'
        for method, label, color in zip(METHODS, LABELS, COLORS):
            html += f'<tr><th style="border-left:5px solid {color}">{label}</th>'
            for key in headers:
                x = data.loc[method, key]
                value = f"{x:.2%}" if key in ("over_rate", "over_010") else f"{x:.5f}"
                html += f'<td>{value}</td>'
            html += '</tr>'
        return html + '</tbody></table></div>'

    def picture(name):
        encoded = base64.b64encode((OUT/f"{name}.png").read_bytes()).decode("ascii")
        return f'<img alt="{name} 預測比較" src="data:image/png;base64,{encoded}">'

    names = list(per.index.get_level_values("bearing").unique())
    html = """<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TA-SSA v4｜Task A 來源端驗證</title>
<style>
body{font:16px/1.6 "Microsoft JhengHei",sans-serif;color:#19344c;margin:auto;padding:22px;max-width:1350px}
h1{margin:0;font-size:26px}h2{font-size:19px;margin:22px 0 8px}img{width:100%;display:block}
nav{position:sticky;top:0;background:white;padding:12px 0;border-bottom:1px solid #c2d6e3;display:flex;gap:6px;flex-wrap:wrap}
button{background:#edf4f7;border:none;color:#174064;font:inherit;padding:6px 12px;cursor:pointer;border-radius:5px}
button[aria-pressed=true]{background:#086c61;color:white}p{max-width:1040px}
aside{padding:12px 18px;background:#edf8f6;border-left:4px solid #00776b;margin:14px 0}
.wide{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:6px 9px;text-align:right;border-bottom:1px solid #dae6eb}thead{background:#19344c;color:white}
th:first-child{text-align:left}tr:nth-child(even){background:#f3f7fa}summary{cursor:pointer;margin:10px 0}
footer{font-size:14px;color:#496071;margin:20px 0}small{color:#496071}
@media print{nav{display:none}body{padding:0}img{max-height:68vh;object-fit:contain}table{font-size:10px}td,th{padding:3px}}
</style><body><h1>TA-SSA v4　線上切換長度比較</h1>
<small>Task A　／　來源端留一工況　／　Seed 42、123、2026　／　未使用工況 3</small>
<nav>""" + ''.join(f'<button type="button">{label}</button>' for label in
                     ["總覽"]+[name.replace("Bearing", "") for name in names]) + '</nav>'
    html += """<section><aside>10 檔切換在四種設定中平均跳幅最小。工況 2 → 1 的退化誤差與高估比例仍高於來源模型，暫緩鎖定。點選軸承編號查看每個 seed 的曲線、權重與 FPT。</aside>"""
    html += picture("summary")
    for i, fold in enumerate(["c1_to_c2", "c2_to_c1"]):
        html += f'<h2>工況 {i+1} → {2-i}　／　五顆等權平均</h2>' + table(summary.loc[fold])
    html += '</section>'
    for name in names:
        html += '<section hidden>' + picture(name) + '<h2>三個 seed 平均</h2>' + table(per.loc[name])
        for seed in (42, 123, 2026):
            g = runs.loc[(name, seed)]
            h, k = int(g.fpt.iloc[0]), int(g.first_skip.iloc[0])
            html += f'<details><summary>Seed {seed}　／　FPT 第 {h} 檔　／　首次停更第 {k} 檔</summary>'
            html += table(g) + '</details>'
        html += '</section>'
    html += """<footer>跳幅依每檔平均預測計算，取首次停更前一檔到第十個停更檔間的最大相鄰絕對差。權重效應固定當檔輸入，僅改變混合權重，取同一區間最大絕對差。偏差及高估指標只計退化期。平均高估量將低估記為 0，高估比例與超過 0.10 的比例皆以所有退化視窗為分母。</footer>
<script>
const buttons=[...document.querySelectorAll('nav button')], sections=[...document.querySelectorAll('section')];
function show(i){
 sections.forEach((s,k)=>s.hidden=k!==i);
 buttons.forEach((b,k)=>b.setAttribute('aria-pressed',k===i));
 window.scrollTo(0,0);
}
buttons.forEach((b,i)=>b.onclick=()=>show(i));show(0);
</script></body></html>"""
    (OUT/"viewer.html").write_text(html, encoding="utf-8")


def score_tables(summary):
    per = pd.read_csv(OUT/"per_bearing.csv").set_index(["bearing", "method"])
    data = pd.read_csv(OUT/"per_seed.csv").query("method=='v2'").sort_values("seed")
    lines = ["# Task A v4｜逐顆六法比較", "", "[方法、判斷與指標定義](REPORT.md)", "",
             "各表為三個 seed 的平均。圖中停更與 FPT 以第 1 檔起算。首跳與峰值採用相同的 v2 停更位置。偏差、高估量與兩個比例只計退化期。"]

    def append_rows(group):
        lines.extend(["", "| 方法 | 健康 MAE | 退化 RMSE | 全期 RMSE | 首跳 | 10 檔峰值 | 偏差 | 平均高估量 | 高估率 | 高估 > 0.10 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for method, label in zip(METHODS, LABELS):
            a = group.loc[method]
            cells = [label] + [f"{a[k]:.5f}" for k in score.ERRORS + ["trigger_jump","peak10","bias","positive_mean"]]
            cells.extend([f"{a.over_rate:.2%}", f"{a.over_010:.2%}"])
            lines.append("| " + " | ".join(cells) + " |")

    for i, fold in enumerate(["c1_to_c2", "c2_to_c1"]):
        lines.extend(["", f"## 工況 {i+1} → {2-i}"])
        append_rows(summary.loc[fold])
        for name, g in data[data.fold == fold].groupby("bearing"):
            stops = "、".join(str(int(x)) for x in g.first_skip)
            lines.extend(["", f"### {name}", "",
                          f"共 {int(g.files.iloc[0])} 檔，FPT 為第 {int(g.fpt.iloc[0])} 檔。Seed 42、123、2026 依序在第 {stops} 檔停更。"])
            append_rows(per.loc[name])
            lines.extend(["", f"![{name} 三個 seed 的 RUL、FPT 和切換權重]({name}.png)"])
    (OUT/"SCORES.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    configure()
    data = pd.read_csv(OUT/"streams.csv.gz")
    summary = pd.read_csv(OUT/"fold_summary.csv").query("scope=='all'").set_index(["fold", "method"])
    draw_summary(summary)
    for name, group in data.groupby("bearing"):
        draw_bearing(name, group)
    viewer(summary)
    score_tables(summary)
