"""Plot all six gate trajectories and actual optimizer displacements."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def report(folder):
    stream = pd.read_csv(folder / "stream.csv")
    scores = pd.read_csv(folder / "per_seed.csv")
    per_step = pd.read_csv(folder / "optimizer_steps.csv")
    summary = pd.read_csv(folder / "per_bearing.csv")
    bearings = ["Bearing1_5", "Bearing2_5"]
    fig, axes = plt.subplots(3, 2, figsize=(12, 7.4), sharex="col", sharey="row", layout="constrained")
    counts = []
    for col, name in enumerate(bearings):
        fpt = int(scores.loc[scores.bearing == name, "fpt"].iloc[0])
        for seed, color, style in [(42, "#176b82", "-"), (123, "#ba570e", "--"), (2026, "#70498f", "-.")]:
            run = stream[(stream.bearing == name) & (stream.seed == seed)]
            ta = run[run.method == "TA-SSA v1"]
            ssa = run[run.method == "SSA (fixed BN)"]
            stopped = ta.gamma < .001
            steps = per_step[(per_step.bearing == name) & (per_step.seed == seed) & (per_step.method == "TA-SSA v1")]
            assert np.all(np.diff(ta.gamma) <= 0) and (ta.loc[stopped, "update_l2"] == 0).all()
            assert ta.steps.sum() == len(steps) and np.isclose(ta.step_path.sum(), steps.step_l2.sum())
            counts.append(dict(bearing=name, seed=seed, fpt=fpt,
                               first_skip=ta.loc[stopped,"file_idx"].min(), updated_files=(ta.steps > 0).sum(),
                               ta_steps=len(steps), ssa_steps=int(ssa.steps.sum()),
                               ta_step_path=steps.step_l2.sum(), ssa_step_path=ssa.step_path.sum()))
            for ax, data, field in [(axes[0,col], ta, "gamma"), (axes[1,col], ta, "update_l2"),
                                    (axes[2,col], ssa, "update_l2")]:
                ax.plot(data.file_idx, data[field], color=color, ls=style, lw=1.5, label=f"Seed {seed}")
        for ax in axes[:, col]:
            ax.axvline(fpt, color="#484848", ls=":", lw=1.4, label="Offline FPT")
            ax.set_xlim(1, ta.file_idx.max())
            ax.grid(axis="y", alpha=.18)
        axes[0,col].set_title(f"{name}   |   offline FPT at file {fpt}")
        axes[2,col].set_xlabel("File index")
    axes[0,0].set_ylabel("TA-SSA v1\ngate weight")
    axes[1,0].set_ylabel("TA-SSA v1\nBN update (L2)")
    axes[2,0].set_ylabel("Fixed-BN SSA\nBN update (L2)")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    fig.suptitle("Gate weight and measured BN parameter displacement per file")
    fig.savefig(folder / "gate_updates.png", dpi=180)
    plt.close(fig)
    counts = pd.DataFrame(counts)
    counts.to_csv(folder / "update_budget.csv", index=False)
    lines = ["# Task A 來源驗證：TA-SSA v1", "",
             "以已選定的三份 checkpoint 各自重播 Bearing1_5、Bearing2_5。三個方法全程使用來源 BN running mean / variance，"
             "每顆軸承重新載入模型並清空 Adam、監控器及佇列。工況 3 留待設定鎖定後評估。", "",
             "| 軸承 | 方法 | 健康 MAE ± SD | 退化 RMSE ± SD | 全期 RMSE ± SD |",
             "|---|---|---:|---:|---:|"]
    for r in summary.itertuples():
        lines.append(f"| {r.bearing} | {r.method} | {r.health_mae_mean:.4f} ± {r.health_mae_std:.4f} | "
                     f"{r.degrad_rmse_mean:.4f} ± {r.degrad_rmse_std:.4f} | {r.rmse_mean:.4f} ± {r.rmse_std:.4f} |")
    lines.extend(["", "誤差逐窗計算後在每顆軸承內彙總，表中列三個 seed 的平均與樣本標準差。FPT 當檔仍屬健康期。"
                  "驗證標籤只在預測完成後用於計分與繪圖。這兩顆軸承也用於來源模型選模。", "",
                  "## 門控與實際更新量", "", "![逐檔門控與 BN 位移](gate_updates.png)", "",
                  "上排是每批實際套用的 γ，中下排為同批最後與最初 BN affine 參數向量之差的 L2 範數。"
                  "虛直線標示離線 FPT。下表的累計步長則將每個 Adam step 實測位移的 L2 範數逐步加總。", "",
                  "| 軸承 | Seed | 首次跳過檔 | v1 更新檔數 | v1 / SSA 步數 | v1 / SSA 累計步長 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for r in counts.itertuples():
        first = "無" if pd.isna(r.first_skip) else str(int(r.first_skip))
        lines.append(f"| {r.bearing} | {r.seed} | {first} | {r.updated_files} | {r.ta_steps} / {r.ssa_steps} "
                     f"| {r.ta_step_path:.3f} / {r.ssa_step_path:.3f} |")
    lines.extend(["", "## 實作設定", "",
                  "兩個適應法僅更新 BN weight / bias，Adam lr=0.002，梯度範數裁切 1。SSA 使用全壽命 PCA 的雙向 KL，"
                  "每檔一步。v1 使用健康均值與軸承內健康標準差、加權平方 Wasserstein 距離與 64 視窗 FIFO，前 3 檔各 3 步，其後每檔 1 步。"
                  "凍結的來源編碼器在更新前估計漂移，前 3 檔校準，200 次 bootstrap（每次 16 筆、seed 0），尺度下界為初始均值的 10%。"
                  "EMA β=0.7、中心 4.5σ、斜率 2，γ 取歷史最小值。γ 乘在 loss 上，低於 0.001 停止更新參數與佇列，持續推論。", "",
                  "[逐 seed 分期指標與配對差](per_seed.csv) · [逐檔門控與淨位移](stream.csv) · "
                  "[逐步梯度、學習率與實際位移](optimizer_steps.csv) · [更新預算](update_budget.csv)", "",
                  "於專案根目錄執行 `python scripts/05_validate_ta_ssa.py` 及 `python scripts/05b_report_ta_ssa.py` 可重現。", ""])
    (folder / "VALIDATION.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    report(Path("outputs/results/task_a/ta_ssa_v1_validation"))
