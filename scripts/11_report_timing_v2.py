"""Audit and summarize the timing-only v2 experiment on source validation."""
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
import pandas as pd

ROOT = Path("outputs/results/task_a")
OUT = ROOT / "timing_v2_validation"
FIELDS = ["health_mae", "degrad_rmse", "rmse"]
METHODS = ["Source-Only", "TA-SSA v1", "Hard gate", "TA-SSA v2"]
COLORS = ["#646d77", "#4169a1", "#b46724", "#007965"]
KEYS = ["bearing", "seed"]
BEARINGS = ["Bearing1_5", "Bearing2_5"]
SEEDS = [42, 123, 2026]


def audit(scores, stream):
    expected = pd.MultiIndex.from_product([BEARINGS, SEEDS, METHODS], names=KEYS+["method"])
    assert scores.set_index(KEYS+["method"]).index.sort_values().equals(expected.sort_values())
    old = pd.read_csv(ROOT / "mechanism_ablation/per_seed.csv")
    source = pd.read_csv(ROOT / "ta_ssa_v1_validation/per_seed.csv")
    for method, table, label in zip(METHODS[:3], [source, old, old], ["Source-Only", "loss", "hard_gate"]):
        reference = table[table.method == label].set_index(KEYS)[FIELDS]
        current = scores[scores.method == method].set_index(KEYS)[FIELDS]
        pd.testing.assert_frame_equal(reference.sort_index(), current.sort_index(), atol=1e-7, rtol=1e-6)
    steps = pd.read_csv(OUT / "optimizer_steps.csv")
    budgets = []
    for (bearing, seed), group in stream.groupby(KEYS):
        fpt = int(scores.loc[scores.bearing == bearing, "fpt"].iloc[0])
        ref = group[group.method == "TA-SSA v1"].set_index("file_idx")
        initial = ref.at[3, "drift"]
        scale = (ref.at[3, "threshold"] - initial)/4.5
        high = ref.raw_distance >= ref.threshold
        sustained = (ref.raw_distance >= initial + 3*scale).rolling(3).sum().eq(3)
        stop = (high | sustained | ref.gamma.lt(.001)).cummax()
        for method in METHODS[1:]:
            g = group[group.method == method].set_index("file_idx")
            np.testing.assert_array_equal(g.drift, ref.drift)
            np.testing.assert_array_equal(g.raw_distance, ref.raw_distance)
            if method == "TA-SSA v2":
                np.testing.assert_array_equal(g.gamma, ref.gamma.mask(stop, 0))
                np.testing.assert_array_equal(g.prediction[~stop], ref.prediction[~stop])
            skipped = g.gamma < .001
            np.testing.assert_array_equal(g.steps, np.where(skipped, 0, np.where(g.index <= 3, 3, 1)))
            assert (g.loc[skipped, "update_l2"] == 0).all()
            path = steps[(steps.bearing == bearing) & (steps.seed == seed) & (steps.method == method)]
            assert len(path) == g.steps.sum()
            np.testing.assert_allclose(path.groupby("file_idx").step_l2.sum().reindex(g.index, fill_value=0), g.step_path)
            first = g.index[skipped].min()
            budgets.append(dict(bearing=bearing, seed=seed, method=method, fpt=fpt, first_skip=first,
                                stop_minus_fpt=first-fpt, optimizer_steps=len(path),
                                degradation_steps=int(g.loc[fpt+1:, "steps"].sum()),
                                degradation_path=g.loc[fpt+1:, "step_path"].sum()))
    return pd.DataFrame(budgets)


def plot(scores, budgets):
    fig = Figure(figsize=(11, 6.6), layout="constrained")
    axes = fig.subplots(2, 2, sharey=True)
    y = np.arange(len(SEEDS))
    for row, bearing in enumerate(BEARINGS):
        ax, error = axes[row]
        subset = budgets[budgets.bearing == bearing]
        fpt = int(subset.fpt.iloc[0])
        ax.axvline(fpt, color="#505961", ls=":", lw=1.5, label="Offline FPT")
        for i, (method, color) in enumerate(zip(METHODS, COLORS)):
            data = scores[(scores.bearing == bearing) & (scores.method == method)].set_index("seed").loc[SEEDS]
            offsets = y + (i-1.5)*.16
            error.scatter(data.degrad_rmse, offsets, color=color, s=46, label=method)
            if i:
                timing = subset[subset.method == method].set_index("seed").loc[SEEDS]
                ax.scatter(timing.first_skip, offsets, color=color, s=46)
                for x, pos in zip(timing.first_skip, offsets):
                    ax.annotate(str(int(x)), (x, pos), xytext=(7,0), textcoords="offset points",
                                va="center", color=color, fontsize=9)
        ax.set_yticks(y, [f"Seed {s}" for s in SEEDS])
        ax.set_ylabel(bearing, fontweight="bold")
        ax.set_xlim(fpt-1, subset.first_skip.max() + max(2, .17*(subset.first_skip.max()-fpt)))
        ax.set_xlabel(f"First skipped file  ·  FPT {fpt}")
        error.set_xlabel("Degradation RMSE  ·  lower is better")
        for panel in (ax, error):
            panel.grid(axis="x", alpha=.2)
            panel.set_axisbelow(True)
            panel.set_ylim(2.45,-.45)
    handles, labels = axes[0,1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.suptitle("Task A source validation  |  Stop timing and degradation error", fontsize=14)
    fig.savefig(OUT / "timing.png", dpi=170)


def report():
    scores = pd.read_csv(OUT / "per_seed.csv")
    budgets = audit(scores, pd.read_csv(OUT / "stream.csv"))
    budgets.to_csv(OUT / "update_budget.csv", index=False)
    macro = scores.groupby(["seed","method"], sort=False)[FIELDS].mean()
    macro.to_csv(OUT / "macro_per_seed.csv")
    plot(scores, budgets)
    lines = ["# Task A 來源驗證 ∙ TA-SSA v2 門控時機", "",
             "以凍結的來源編碼器計算每檔 16 個視窗的平均加權半徑。沿用 v1 前三檔的校準均值與尺度，"
             "每批更新前檢查未平滑的半徑。單檔達 4.5σ 或連續三檔達 3σ，從當檔永久停止參數及 FIFO 更新，繼續使用已適應模型推論。"
             "其餘時間保留 v1 的 EMA 軟權重、γ × loss 和 γ < 0.001 停更規則。硬門控只看 EMA 是否達 4.5σ。", "",
             "兩顆共用一套設定。每個 seed 共用同一份 checkpoint、PCA、健康基準與正規化統計，各組逐顆獨立重置。"
             "v2 的設計參考了這兩顆的既有漂移軌跡，因此分數屬開發驗證。FPT 於所有預測完成後用於計分，當檔仍屬健康期。", "",
             "## 分期指標", "", "先逐窗計分，再對三個 seed 等權平均。總平均先在每個 seed 內對軸承等權平均。", "",
             "| 軸承 | 方法 | 健康 MAE | 退化 RMSE | 全期 RMSE |","|---|---|---:|---:|---:|"]
    per = scores.groupby(["bearing","method"], sort=False)[FIELDS].mean()
    for bearing in BEARINGS + ["兩顆平均"]:
        table = per.loc[bearing] if bearing in BEARINGS else macro.groupby("method").mean()
        for method in METHODS:
            cells = " | ".join(f"{v:.5f}" for v in table.loc[method])
            lines.append(f"| {bearing} | {method} | {cells} |")
    lines += ["", "## 結果判讀", "",
              "六組配對的 v2 健康 MAE 均與 v1 相同。退化與全期 RMSE 均低於 v1 和硬門控，仍高於 Source-Only。"
              "兩顆等權後，退化 RMSE 相對 v1 下降 11.2%，全期 RMSE 下降 11.4%。", "",
              "Bearing2_5 的 seed 42、123 由連續三檔達 3σ 觸發，分別提早 35、29 檔停更。"
              "seed 2026 直到第 165 檔才觸發，距離離線 FPT 仍有 43 檔，退化 RMSE 為 0.16854。"
              "三個 seed 的結果顯示提早停更幅度會隨來源模型改變。", "",
              "## 停更與配對差值", "", "![首次停更與退化 RMSE](timing.png)", "",
              "差值為 v2 減去各對照，負值代表 v2 誤差較低。退化步長是 FPT 之後各 Adam 步 BN 仿射參數實測 L2 位移的總和。", "",
              "| 軸承 | Seed | FPT | 首次停更檔 v1／硬門控／v2 | 退化步長 v1／硬門控／v2 | 退化 Δ v1 | 退化 Δ 硬門控 | 退化 Δ Source-Only |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in scores[scores.method == "TA-SSA v2"].itertuples():
        rows = budgets[(budgets.bearing==r.bearing) & (budgets.seed==r.seed)].set_index("method").loc[METHODS[1:]]
        times = "／".join(str(int(t)) if pd.notna(t) else "未停更" for t in rows.first_skip)
        paths = "／".join(f"{p:.3f}" for p in rows.degradation_path)
        lines.append(f"| {r.bearing} | {r.seed} | {r.fpt} | {times} | {paths} | {r.delta_degrad_rmse_vs_v1:+.5f} | "
                     f"{r.delta_degrad_rmse_vs_hard:+.5f} | {r.delta_degrad_rmse_vs_source:+.5f} |")
    lines += ["","[逐 seed 分數與差值](per_seed.csv) · [平均與標準差](per_bearing.csv) · [更新量](update_budget.csv) · [逐檔權重及預測](stream.csv)", "",
              "在專案根目錄執行 `python scripts/05_validate_ta_ssa.py --timing-v2`，接著執行 `python scripts/11_report_timing_v2.py`。", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    report()
