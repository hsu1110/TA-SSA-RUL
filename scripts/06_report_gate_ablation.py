"""Check paired gate interventions and plot measured per-file BN displacement."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LABELS = {"none": "無門控", "loss": "γ × loss（v1）", "lr": "γ × Adam 學習率"}
SEEDS = (42, 123, 2026)
BEARINGS = ("Bearing1_5", "Bearing2_5")


def report(root):
    folder = root / "gate_ablation"
    prior = root / "ta_ssa_v1_validation"
    trace = pd.read_csv(folder / "stream.csv")
    steps = pd.read_csv(folder / "optimizer_steps.csv")
    scores = pd.read_csv(folder / "per_seed.csv")
    previous = pd.read_csv(prior / "stream.csv").query("method == 'TA-SSA v1'")
    keys = ["bearing", "seed", "file_idx"]
    old = previous.set_index(keys).sort_index()
    replay = trace.query("method == 'loss'").set_index(keys).sort_index()
    compare = ["gamma", "drift", "steps", "update_l2", "step_path", "prediction"]
    pd.testing.assert_frame_equal(replay[compare], old[compare], rtol=1e-6, atol=1e-7)
    assert len(scores) == 18 and not scores.duplicated(["bearing", "seed", "method"]).any()
    assert np.isfinite(steps[["step_l2", "grad_norm", "loss", "lr"]]).all().all()
    np.testing.assert_allclose(steps.lr, np.where(steps.method.eq("lr"), .002 * steps.gamma, .002),
                               atol=1e-15, rtol=1e-12)

    budgets = []
    fig, axes = plt.subplots(3, 2, figsize=(12, 8.2), sharex="col", sharey=True, layout="constrained")
    for col, bearing in enumerate(BEARINGS):
        fpt = int(scores.loc[scores.bearing == bearing, "fpt"].iloc[0])
        for row, seed in enumerate(SEEDS):
            ax = axes[row, col]
            subset = trace[(trace.bearing == bearing) & (trace.seed == seed)]
            groups = {m: subset[subset.method == m].set_index("file_idx") for m in LABELS}
            loss, lr = groups["loss"], groups["lr"]
            np.testing.assert_array_equal(loss.gamma, lr.gamma)
            np.testing.assert_array_equal(loss.steps, lr.steps)
            np.testing.assert_array_equal(loss.drift, groups["none"].drift)
            for mode, color, linestyle, label in [
                ("none", "#444444", "-", "No gate"),
                ("loss", "#b65110", "--", "Loss gate (v1)"),
                ("lr", "#006b9b", "-.", "Adam LR gate"),
            ]:
                g = groups[mode]
                assert g.index.tolist() == list(range(1, len(old.loc[(bearing, seed)]) + 1))
                expected = np.where(g.index <= 3, 3, 1)
                np.testing.assert_array_equal(g.steps, np.where(g.gamma >= .001, expected, 0))
                if mode == "none":
                    assert g.gamma.eq(1).all()
                assert g.loc[g.steps == 0, "update_l2"].eq(0).all()
                per_step = steps[(steps.bearing == bearing) & (steps.seed == seed) & (steps.method == mode)]
                per_file = per_step.groupby("file_idx").step_l2.sum().reindex(g.index, fill_value=0.)
                np.testing.assert_allclose(per_file, g.step_path)
                assert int(g.steps.sum()) == len(per_step)
                budgets.append(dict(bearing=bearing, seed=seed, method=mode, steps=len(per_step),
                                    healthy_path=g.loc[:fpt, "step_path"].sum(),
                                    degradation_path=g.loc[fpt+1:, "step_path"].sum(),
                                    total_path=g.step_path.sum()))
                ax.plot(g.index, g.update_l2, color=color, ls=linestyle, lw=1.5, label=label)
            ax.axvline(fpt, color="#79838a", ls=":", label="Offline FPT")
            ax.set_xlim(1, len(loss))
            ax.set_yscale("symlog", linthresh=.01)
            ax.set_yticks([0, .01, .03, .1, .3], labels=["0", "0.01", "0.03", "0.1", "0.3"])
            ax.grid(axis="y", alpha=.15)
            if row == 0:
                ax.set_title(f"{bearing}   |   FPT {fpt}")
            if col == 0:
                ax.set_ylabel(f"Seed {seed}\nBN update (L2)")
            if row == 2:
                ax.set_xlabel("File index")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    fig.suptitle("Actual BN parameter displacement per file")
    fig.savefig(folder / "gate_comparison.png", dpi=180)
    plt.close(fig)
    budgets = pd.DataFrame(budgets)
    budgets.to_csv(folder / "update_budget.csv", index=False)
    lines = ["# Task A 來源驗證的門控消融", "",
             "每顆驗證軸承與每個 seed 皆從相同來源 checkpoint 和空白 Adam 狀態開始。三組共用健康基準、來源 BN 統計、"
             "平方 Wasserstein 對齊損失、64 視窗 FIFO、梯度裁切及每批更新預算（前 3 檔各 3 步，其後每檔 1 步）。"
             "無門控組有效權重固定為 1。另兩組使用相同凍結監控器、逐檔 γ 與跳過門檻 0.001。"
             "loss 組使用固定學習率 0.002；學習率組使用原始 loss，每批將 Adam 學習率設為 0.002 × γ。", "",
             "## 分期誤差與更新預算", "",
             "各列為三個 seed 的等權平均。Δ 相對同軸承、同 seed 的 v1；負值表示誤差降低。"
             "退化期累計步長為 FPT 之後各 Adam 步實測 BN affine 位移 L2 的總和。FPT 僅供離線計分及繪圖。", "",
             "| 軸承 | 門控 | 健康 MAE | Δ | 退化 RMSE | Δ | 全期 RMSE | 退化期累計步長 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    merged = scores.merge(budgets, on=["bearing","seed","method"], validate="one_to_one")
    for (bearing, mode), g in merged.groupby(["bearing","method"], sort=False):
        r = g.mean(numeric_only=True)
        lines.append(f"| {bearing} | {LABELS[mode]} | {r.health_mae:.5f} | {r.delta_health_mae_vs_v1:+.7f} "
                     f"| {r.degrad_rmse:.5f} | {r.delta_degrad_rmse_vs_v1:+.5f} | {r.rmse:.5f} | {r.degradation_path:.3f} |")
    lines.extend(["", "## 實際位移", "", "![逐軸承、逐 seed 的三種門控更新量](gate_comparison.png)", "",
                  "同格三條線使用相同縱軸。每檔位移為該檔全部更新後與更新前的參數向量差之 L2；"
                  "縱軸 0 至 0.01 為線性，以上採對數。灰色直線為離線 FPT。", "",
                  "[逐 seed 分數與 Source-Only、v1 配對差](per_seed.csv) · [平均與標準差](per_bearing.csv) · "
                  "[更新預算](update_budget.csv) · [逐檔軌跡](stream.csv) · [逐步紀錄](optimizer_steps.csv)", "",
                  "重跑指令為 `python scripts/05_validate_ta_ssa.py --gate-ablation` 和 `python scripts/06_report_gate_ablation.py`。", ""])
    (folder / "ABLATION.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    report(Path("outputs/results/task_a"))
