"""Verify paired Task A mechanism ablations and collect the source-validation comparison."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


NAMES = {
    "loss": ("TA-SSA v1", "TA-SSA v1"),
    "none": ("無門控", "No gate"),
    "all_life_anchor": ("全壽命基準", "Full-life anchor"),
    "hard_gate": ("硬門控 4.5σ", "Hard gate"),
    "adaptive_monitor": ("適應中監控器", "Adaptive monitor"),
    "healthy_kl": ("健康基準 KL", "Healthy KL"),
}
FIELDS = ["health_mae", "degrad_rmse", "rmse"]
BEARINGS = ["Bearing1_5", "Bearing2_5"]
SEEDS = [42, 123, 2026]


def report(root):
    folder = root / "mechanism_ablation"
    scores = pd.read_csv(folder / "per_seed.csv")
    stream = pd.read_csv(folder / "stream.csv")
    steps = pd.read_csv(folder / "optimizer_steps.csv")
    key = ["bearing", "seed", "method"]
    index = pd.MultiIndex.from_product([BEARINGS, SEEDS, NAMES], names=key)
    assert scores.set_index(key).index.sort_values().equals(index.sort_values())
    assert np.isfinite(scores[FIELDS]).all().all()
    controls = pd.read_csv(root / "gate_ablation" / "stream.csv")
    check = ["gamma", "drift", "update_l2", "prediction", "step_path", "steps"]
    trace_key = key + ["file_idx"]
    for mode in ("none", "loss"):
        left = stream[stream.method == mode].set_index(trace_key).sort_index()
        right = controls[controls.method == mode].set_index(trace_key).sort_index()
        pd.testing.assert_frame_equal(left[check], right[check], rtol=1e-6, atol=1e-7)

    budgets = []
    for (name, seed), group in stream.groupby(["bearing", "seed"]):
        ref = group[group.method == "loss"].set_index("file_idx")
        fpt = int(scores.loc[scores.bearing == name, "fpt"].iloc[0])
        for mode, data in group.groupby("method"):
            g = data.set_index("file_idx")
            assert g.index.tolist() == list(range(1, len(ref) + 1))
            if mode != "adaptive_monitor":
                np.testing.assert_allclose(g.drift, ref.drift, equal_nan=True)
            if mode in ("all_life_anchor", "healthy_kl"):
                np.testing.assert_array_equal(g.gamma, ref.gamma)
            if mode == "hard_gate":
                np.testing.assert_array_equal(g.gamma, (~(ref.drift >= ref.threshold).cummax()).astype(int))
            stop = g.gamma < .001
            np.testing.assert_array_equal(g.steps, np.where(stop, 0, np.where(g.index <= 3, 3, 1)))
            assert g.loc[stop, "update_l2"].eq(0).all()
            path = steps[(steps.bearing == name) & (steps.seed == seed) & (steps.method == mode)]
            assert len(path) == g.steps.sum()
            np.testing.assert_allclose(g.step_path, path.groupby("file_idx").step_l2.sum().reindex(g.index, fill_value=0))
            budgets.append(dict(bearing=name, seed=seed, method=mode, first_skip=g.index[stop].min(),
                                steps=len(path), total_path=g.step_path.sum(),
                                degradation_path=g.loc[fpt+1:, "step_path"].sum()))
    budget = pd.DataFrame(budgets)
    budget.to_csv(folder / "update_budget.csv", index=False)
    previous = pd.read_csv(root / "tta_validation" / "per_seed.csv")
    combined = pd.concat([previous[key + FIELDS], scores[key + FIELDS]], ignore_index=True)
    assert len(combined) == 60 and not combined.duplicated(key).any()
    combined.to_csv(folder / "all_10_methods_per_seed.csv", index=False)
    summary = combined.groupby(["bearing", "method"], sort=False)[FIELDS].agg(["mean", "std"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary.to_csv(folder / "all_10_methods_summary.csv")

    lines = ["# Task A 來源驗證：v1 機制消融", "",
             "同一顆軸承、同一 seed 內只更動表列機制。全壽命基準組改對齊來源 PCA 的零均值及全壽命主成分標準差；"
             "硬門控組在平滑漂移首次達到同一個 4.5σ 中心時永久停止更新；適應中監控器組在每批更新前讀取目前編碼器；"
             "KL 組以雙向高斯 KL 對齊相同健康均值及軸承內健康標準差。所有組的來源 BN 統計固定。", "",
             "FPT 僅用於事後分期。誤差與實測退化期累計步長皆先逐顆、逐 seed 計算，再對 seed 等權平均。"
             "Δ 為對應誤差減去 v1，降低為負值。", "",
             "| 軸承 | 方法 | 健康 MAE | Δ | 退化 RMSE | Δ | 全期 RMSE | 退化期累計步長 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    values = scores.merge(budget, on=key, validate="one_to_one").groupby(["bearing","method"]).mean(numeric_only=True)
    for bearing in BEARINGS:
        for mode, (label, _) in NAMES.items():
            r = values.loc[bearing, mode]
            lines.append(f"| {bearing} | {label} | {r.health_mae:.4f} | {r.delta_health_mae_vs_v1:+.5f} "
                         f"| {r.degrad_rmse:.4f} | {r.delta_degrad_rmse_vs_v1:+.5f} | {r.rmse:.4f} | {r.degradation_path:.3f} |")
    lines += ["", "![分期誤差與各 seed](phase_errors.png)", "",
              "圖中各點代表 seed，線段連接三個 seed 的最小與最大值，虛線為同顆 Source-Only 的三 seed 平均。"
              "既有四組外部對照沿用先前來源驗證分數；另提供十組方法的統一總表。", "",
              "[十組方法總表](all_10_methods_summary.csv) · [十組逐 seed 分數](all_10_methods_per_seed.csv) · "
              "[消融配對差值](per_seed.csv) · [首次停更與累積步長](update_budget.csv) · [逐檔門控與位移](stream.csv)", "",
              "重跑：`python scripts/05_validate_ta_ssa.py --mechanism-ablation`，接著 `python scripts/07_report_mechanisms.py`。", ""]
    (folder / "ABLATION.md").write_text("\n".join(lines), encoding="utf-8")

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), layout="constrained", sharex="col", sharey=True)
    for r, bearing in enumerate(BEARINGS):
        for c, field in enumerate(FIELDS[:2]):
            ax = axes[r, c]
            for y, mode in enumerate(NAMES):
                vals = scores[(scores.bearing == bearing) & (scores.method == mode)].set_index("seed")[field]
                ax.hlines(y, vals.min(), vals.max(), color="#85929a", lw=1.2)
                for seed, marker, color in zip(SEEDS, ("o","x","+"), ("#13768a","#a94722","#6d4485")):
                    ax.scatter(vals[seed], y, marker=marker, color=color, label=str(seed) if y == 0 else None)
            ax.axvline(summary.loc[(bearing, "Source-Only"), f"{field}_mean"], color="#515151",
                       linestyle="--", label="Source-Only mean")
            ax.set_yticks(range(len(NAMES)), [v[1] for v in NAMES.values()])
            ax.set_ylim(len(NAMES)-.5, -.5)
            ax.set_xlim(0, 1.06 * max(scores[field].max(), previous.loc[previous.method == "Source-Only", field].max()))
            ax.set_title(f"{bearing}   |   {['Healthy MAE', 'Degradation RMSE'][c]}")
            ax.grid(axis="x", alpha=.2)
    fig.legend(*axes[0,0].get_legend_handles_labels(), ncols=4, loc="outside lower center", frameon=False)
    fig.suptitle("Source validation | phase errors by seed")
    fig.savefig(folder / "phase_errors.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    report(Path("outputs/results/task_a"))
