"""Generate Traditional Chinese comparison tables and a paired stability chart."""
from importlib import import_module
import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

comp = import_module("33_compare_loco_versions")
charts = import_module("27_plot_loco_v4")
OUT, SO, V = comp.OUT, comp.SO, comp.CAND
FOLDS = {"both": "雙向等權", "c1_to_c2": "1 → 2", "c2_to_c1": "2 → 1"}
LABEL = {SO: SO, "BN-adapt": "BN-adapt", "FR": "FR", "SSA": "SSA", "SSA (fixed BN)": "SSA 固定 BN",
         "v1": "v1 · γ 乘 loss", "no_gate": "v1 · 無門控", "lr_gate": "v1 · γ 調學習率",
         "hard": "v1 · 硬門控", "life": "v1 · 全壽命錨點", "monitor": "v1 · 可更新監控器",
         "kl": "v1 · KL 對齊", "v2": "v2 · 提前停更",
         "v3_1": "v3 · λ=1", "v3_10": "v3 · λ=10", "v3_100": "v3 · λ=100",
         "delay_10": "v3.1 · 只延後 λ=10", "v31_10": "v3.1 · λ=10", "v31_1": "v3.1 · λ=1",
         "positive_10": "v3.1 · 僅正校正 λ=10",
         "v4_1": "v4 · 立即", "v4_3": "v4 · 3 檔", "v4_5": "v4 · 5 檔", V: "v4-10",
         "v41": "v4.1 · 雙訊號", "drift_only": "v4.1 · 僅漂移", "gap_only": "v4.1 · 僅預測差",
         "ten": "v2 · 十檔校準", "after3": "v2 · 三檔後凍結", "capped": "v2 · FPT 後凍結",
         "pc_restore": "v2 · 還原 PCA 輸出", "back_v31_10": "v3.1 · λ=10 回切",
         "back_v31_1": "v3.1 · λ=1 回切", "back_delay_10": "v3.1 · 只延後回切"}
MAIN = [m for m in LABEL if m not in comp.PROBES]
PARENTS = {**{m:SO for m in ("BN-adapt", "FR", "SSA", "SSA (fixed BN)", "v1")},
           **{m:"v1" for m in ("no_gate", "lr_gate", "hard", "life", "monitor", "kl", "v2")},
           **{m:"v2" for m in ("v3_1", "v3_10", "v3_100", "v4_1")},
           "delay_10":"v3_10", "v31_10":"delay_10", "positive_10":"v31_10", "v31_1":"v31_10",
           "v4_3":"v4_1", "v4_5":"v4_1", V:"v4_1", "v41":V, "drift_only":"v41", "gap_only":"v41"}
assert set(PARENTS) == set(MAIN)-{SO}


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def table(header, rows):
    def line(seq):
        return "| " + " | ".join(seq) + " |"
    return "\n".join([line(header.split()), line(["---"]+["---:"]*(len(header.split())-1)), *map(line, rows)])


def compare(summary):
    text = ["# Task A 版本與消融總表", "[回到判斷依據](REPORT.md) · [可篩選的逐顆表](viewer.html)",
            "工況 1、2 雙向留一驗證。每方向五顆，每顆三個 seed。± 是三個 seed 的樣本標準差，先等權平均軸承。分數與跳幅愈低愈好。高估分量以全部退化視窗為分母。超額率指退化期高估超過 0.10 的比例。各方法用同一個 v2 首次停更點算十檔最大跳幅。",
            "本輪補跑 BN-adapt、FR、SSA、固定 BN 的 SSA、無門控、學習率門控、全壽命錨點、可更新監控器及 KL。v1 即 loss 門控。硬門控在時機與機制實驗共用。v3.1 僅正校正由前三檔校正量的正負選用既有分支。v3.1 試算的立即與三檔回切在 v4 已有線上結果，不重複計列。"]
    ablations = []
    for fold, label in FOLDS.items():
        x = summary[summary.fold == fold].set_index("method")
        assert set(x.index) == set(LABEL)
        for section, methods in [("主表與消融", MAIN), ("補充診斷", comp.PROBES)]:
            rows = []
            for m in methods:
                r = x.loc[m]
                rows.append([LABEL[m], *[f"{r[k]:.5f} ± {r[k+'_sd']:.5f}" for k in comp.METRICS[:3]],
                             f"{r.asymmetric_score:.4f}", f"{r.degrad_score:.4f}", f"{r.degrad_over:.4f}",
                             f"{r.degrad_under:.4f}", f"{r.over_010:.2%}", f"{r.peak10:.5f}"])
            text += [f"## {label}　{section}"]
            if section == "補充診斷":
                text += ["這七列僅供診斷，FPT 後凍結使用離線分界。PCA 還原與三個 v3.1 回切為離線反事實試算。全部排除於選模。"]
            text += [table("方法 健康MAE 退化RMSE 全期RMSE 全期分數 退化分數 高估分量 低估分量 超額率 跳幅", rows)]
        rows = []
        for m, parent in PARENTS.items():
            diff = x.loc[m, comp.METRICS]-x.loc[parent, comp.METRICS]
            ablations.append(dict(fold=fold, method=m, reference=parent, **diff))
            rows.append([LABEL[m], LABEL[parent], *[f"{diff[k]:+.6f}" for k in comp.METRICS[:3]],
                         f"{diff.degrad_over:+.5f}", f"{diff.peak10:+.5f}"])
        text += [f"## {label}　配對差值", "各列為方法減右側指定對照，負值表示改善。基線亦附對來源模型的差值。各列可能使用不同對照，請按對照欄解讀。",
                 table("方法 對照 Δ健康MAE Δ退化RMSE Δ全期RMSE Δ高估分量 Δ跳幅", rows)]
    early = read("early_split")
    text += ["## 早期兩顆驗證集", "此處另用工況 1、2 合計八顆訓練，第 5 顆各一作驗證。直接沿用五組早期實驗原分數，每顆平均三個 seed，合併相同設定。不可與雙向驗證直接排名。"]
    for b, part in early.groupby("bearing"):
        x = part.groupby("method")[comp.METRICS[:5]].mean()
        text += ["### "+b, table("方法 健康MAE 退化RMSE 全期RMSE 全期分數",
                [[LABEL[m], *[f"{x.at[m,k]:.5f}" for k in [*comp.METRICS[:3],"asymmetric_score"]]]
                 for m in MAIN if m in x.index])]
    text += ["## 方法索引", table("CSV代號 表內名稱", [[m, label] for m, label in LABEL.items()])]
    pd.DataFrame(ablations).to_csv(OUT/"ablations.csv", index=False)
    (OUT/"TABLES.md").write_text("\n\n".join(text)+"\n", encoding="utf-8")


def plot():
    charts.configure()
    seed = read("paired_seed")
    bearings = read("paired_bearing")
    paired = read("paired")
    fig = Figure(figsize=(13.6, 8.4), facecolor="white")
    axes = fig.subplots(2, 3, gridspec_kw={"height_ratios":[1, 1.85]})
    fig.subplots_adjust(left=.096, right=.972, wspace=.31, hspace=.48, top=.814, bottom=.118)
    colors = ["#136da8", "#df7223", "#7850a4"]
    fig.text(.04,.94,"v4-10 的全期改善跨 seed 一致，退化期高估集中在工況 2 → 1", size=18, weight="bold")
    fig.text(.04,.888,"配對差值為 v4-10 減 Source-Only。零線左側代表降低，右側代表增加。", size=11)
    fig.legend(handles=[Line2D([], [], marker="o", color=c, lw=0, label=str(s)) for c,s in zip(colors,[42,123,2026])]
               +[Line2D([], [], marker="D", color="#183145", lw=0, label="平均")],
               loc="center right", bbox_to_anchor=(.978,.892), frameon=False, ncol=4, handletextpad=.3)
    for j,(k,title) in enumerate([("rmse","全期 RMSE"), ("degrad_rmse","退化 RMSE"), ("degrad_over","退化期高估懲罰")]):
        for i, (df, col, avg) in enumerate([(seed[seed.fold != "both"], "fold", None), (paired,"bearing",bearings)]):
            ax = axes[i,j]
            names = list(df[col].unique())
            y = np.arange(len(names))
            vals = df.pivot(index=col, columns="seed", values=k).loc[names]
            means = vals.mean(axis=1) if avg is None else avg.set_index(col).loc[names,k]
            ax.axvline(0, color="#436177",lw=1.1)
            ax.hlines(y+.29,0,means,color="#90a4b5",lw=2.5)
            for q, color in enumerate(colors):
                ax.scatter(vals.iloc[:,q], y+(q-1.5)*.195, s=33, color=color, edgecolors="white", lw=.6,zorder=3)
            ax.scatter(means,y+.29, color="#183145", marker="D",s=31,edgecolors="white",lw=.6,zorder=4)
            ax.set_ylim(len(y)-.43,-.57)
            ax.set_yticks(y, [FOLDS.get(n,n.replace("Bearing","B")) for n in names])
            ax.grid(axis="x",color=charts.GRID, lw=.65)
            ax.tick_params(length=0, pad=6, labelsize=9.5)
            ax.set_title(("方向平均" if not i else "逐顆軸承")+"  /  "+title,loc="left",pad=10,weight="bold",size=11)
            if i:
                ax.axhline(4.5, color="#bdcbd7", ls="--", lw=1)
            ax.locator_params(axis="x", nbins=5)
    fig.text(.04,.035,"B2_1 至 B2_5 為工況 1 → 2，B1_1 至 B1_5 為工況 2 → 1。上下圖各自縮放。三次訓練共用同一批軸承。",size=10)
    fig.savefig(OUT/"stability.png",dpi=145)


def viewer():
    frame = read("per_seed")
    data = dict(rows=json.loads(frame[comp.KEY+["method"]+comp.METRICS].to_json(
        orient="records", double_precision=14)), labels=LABEL, parents=PARENTS, main=MAIN, probes=comp.PROBES)
    template = Path(__file__).with_name("robustness_viewer.html").read_text(encoding="utf-8")
    plot64 = base64.b64encode((OUT/"stability.png").read_bytes()).decode()
    page = template.replace("@PLOT@", plot64).replace("@DATA@", json.dumps(data, ensure_ascii=False))
    (OUT/"viewer.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    compare(read("summary"))
    plot()
    viewer()
