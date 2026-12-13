"""Compare the five Task A ablations against both locked condition-3 controls."""
import hashlib
from importlib import import_module
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

replay = import_module("08_test_condition3")
from src.utils.metrics import metrics

OUT = replay.ABLATION_OUT
FIELDS = ["health_mae", "degrad_rmse", "rmse"]
CONTROLS = {"Source-Only": "source", "TA-SSA v1": "v1"}
NAMES = {
    "Source-Only": "Source-Only",
    "TA-SSA v1": "TA-SSA v1",
    "none": "無門控",
    "all_life_anchor": "全壽命基準",
    "hard_gate": "硬門控 4.5σ",
    "adaptive_monitor": "適應中監控器",
    "healthy_kl": "健康基準＋對稱 KL",
}
PAIR = ["bearing", "seed"]


def read_run(path, methods, digest, n):
    with np.load(path) as data:
        if data["lock_sha256"].item() != digest or data["methods"].tolist() != methods:
            raise ValueError(f"Wrong protocol or method order in {path}")
        if data["columns"].tolist() != list(replay.TRACE):
            raise ValueError(f"Unexpected trace columns in {path}")
        if methods == list(replay.ABLATIONS) and json.loads(data["overrides"].item()) != replay.ABLATIONS:
            raise ValueError(f"Unexpected ablation settings in {path}")
        predictions, trace = data["predictions"], data["trace"]
    if predictions.shape != (len(methods), n, 16) or not np.isfinite(predictions).all():
        raise ValueError(f"Invalid predictions in {path}")
    return dict(zip(methods, predictions)), trace


def check_gate(method, trace, ref, fpt):
    g = pd.DataFrame(trace, columns=replay.TRACE)
    if len(g) != len(ref) or not np.isfinite(g[["gamma","steps","step_path","update_l2"]]).all().all():
        raise ValueError(f"Invalid trace for {method}")
    if method != "adaptive_monitor":
        np.testing.assert_allclose(g.drift, ref.drift, equal_nan=True, rtol=1e-6, atol=1e-7)
    if method in ("all_life_anchor", "healthy_kl"):
        np.testing.assert_array_equal(g.gamma, ref.gamma)
    if method == "none":
        np.testing.assert_array_equal(g.gamma, np.ones(len(ref)))
    if method == "hard_gate":
        np.testing.assert_array_equal(g.gamma, ~(ref.drift >= ref.threshold).cummax())
    stop = g.gamma < .001
    np.testing.assert_array_equal(g.steps, np.where(stop, 0, np.where(g.index < 3, 3, 1)))
    if (g.gamma.diff() > 0).any() or (g.loc[stop, ["step_path", "update_l2"]] != 0).any().any():
        raise ValueError(f"Invalid gate or skipped updates for {method}")
    return dict(first_skip=int(g.index[stop][0])+1 if stop.any() else None,
                optimizer_steps=int(g.steps.sum()), degradation_steps=int(g.steps.iloc[fpt:].sum()),
                degradation_path=g.step_path.iloc[fpt:].sum())


def evaluate():
    lock = replay.protocol()
    digest = hashlib.sha256(replay.LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    rows, budgets = [], []
    audit = pd.read_csv(replay.OUT / "fpt.csv").set_index("bearing")
    for bearing in lock["target_bearings"]:
        n = replay.LENGTHS[bearing]
        fpt = int(audit.at[bearing, "fpt"])
        if n != audit.at[bearing, "files"] or not 3 < fpt < n:
            raise ValueError(f"Check FPT audit for {bearing}")
        truth = ((n-torch.arange(1, n+1))/(n-fpt)).clamp_max(1).repeat_interleave(16)
        for checkpoint in lock["checkpoints"]:
            seed = checkpoint["seed"]
            key = dict(bearing=bearing, seed=seed)
            path = f"replays/{bearing}_{seed}.npz"
            controls, ref = read_run(replay.OUT / path, lock["methods"], digest, n)
            variants, traces = read_run(OUT / path, list(replay.ABLATIONS), digest, n)
            ref = pd.DataFrame(ref, columns=replay.TRACE)
            budgets.append(dict(**key, method="TA-SSA v1", **check_gate("TA-SSA v1", ref, ref, fpt)))
            for method, trace in zip(replay.ABLATIONS, traces, strict=True):
                budgets.append(dict(**key, method=method, **check_gate(method, trace, ref, fpt)))
            for method in NAMES:
                pred = controls[method] if method in CONTROLS else variants[method]
                score = metrics(truth, torch.from_numpy(pred).flatten())
                rows.append(dict(**key, method=method, **{c:score[c] for c in FIELDS}))
    scores = pd.DataFrame(rows)
    previous = pd.read_csv(replay.OUT / "per_seed.csv")
    for method, suffix in CONTROLS.items():
        base = scores[scores.method == method].set_index(PAIR)[FIELDS]
        old = previous[previous.method == method].set_index(PAIR)[FIELDS]
        pd.testing.assert_frame_equal(base.sort_index(), old.sort_index(), atol=1e-7, rtol=1e-6)
        paired = scores.join(base.add_suffix("_ref"), on=PAIR, validate="many_to_one")
        for c in FIELDS:
            scores[f"delta_{c}_vs_{suffix}"] = scores[c] - paired[c+"_ref"]
    return scores, pd.DataFrame(budgets)


def plot_deltas(per):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained", sharey=True)
    variants = per[per.method.isin(replay.ABLATIONS)]
    limit = variants[["delta_degrad_rmse_vs_v1", "delta_degrad_rmse_vs_source"]].abs().max().max()
    for ax, (name, suffix) in zip(axes, reversed(CONTROLS.items())):
        delta = variants.pivot(index="method", columns="bearing", values=f"delta_degrad_rmse_vs_{suffix}")
        delta = delta.loc[list(replay.ABLATIONS)]
        image = ax.imshow(delta, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(len(delta.columns)), [b.removeprefix("Bearing") for b in delta.columns])
        ax.set_yticks(range(len(delta)), ["No gate", "Full-life anchor", "Hard gate", "Adaptive monitor", "Symmetric KL"])
        ax.set_title(f"Ablation minus {name}", pad=10)
        for (i, j), value in np.ndenumerate(delta.to_numpy()):
            label = f"{value:+.4f}" if abs(value) >= .00005 else "≈ 0"
            ax.text(j, i, label, va="center", ha="center", color="white" if abs(value) > limit*.55 else "#132438")
    fig.colorbar(image, ax=axes, shrink=.8, label="Change in RMSE")
    fig.suptitle("Condition 3  |  Degradation RMSE by bearing, mean of three seeds", fontsize=14)
    fig.supxlabel("Blue = lower error      •      Red = higher error", fontsize=10)
    fig.savefig(OUT / "degradation_deltas.png", dpi=180)
    plt.close(fig)


def write_report(scores, budgets):
    scores.to_csv(OUT / "per_seed.csv", index=False)
    budgets.to_csv(OUT / "update_budget.csv", index=False)
    columns = FIELDS + [c for c in scores if c.startswith("delta_")]
    per = scores.groupby(["bearing","method"], sort=False, as_index=False)[columns].mean()
    per.to_csv(OUT / "per_bearing.csv", index=False)
    by_seed = scores.groupby(["seed","method"], sort=False)[columns].mean()
    macro = by_seed.groupby("method", sort=False).mean()
    macro = macro.join(by_seed.groupby("method")[FIELDS].std().add_suffix("_std"))
    macro.to_csv(OUT / "macro.csv")
    plot_deltas(per)
    lines = ["# Task A 工況 3 五組消融", "",
             "沿用[測試前鎖定的 v1](../../../../configs/task_a_v1_lock.json) 與三份來源 checkpoint。"
             "每組只改一項機制，固定來源 BN 統計，按軸承及 seed 重置模型、Adam、監控器與佇列。"
             "兩組對照由[上次正式測試](../condition3_v1/REPORT.md)保存的逐窗預測重算，逐項比對原始分數。", "",
             "無門控令 γ 恆為 1。全壽命基準以來源 PCA 零均值及全壽命標準差取代健康基準。"
             "硬門控在平滑漂移首次達 4.5σ 門檻時停更。適應中監控器以更新前的當前編碼器量測漂移。"
             "對稱 KL 組只將健康基準的平方 Wasserstein 損失換成雙向 KL。", "",
             "誤差使用原正式測試的離線 FPT，當檔算健康期。每窗預測限制在 [0, 1] 內後計分。"
             "每個 seed 先將五顆的指標等權平均，再計算 seed 42、123、2026 的平均及樣本標準差。"
             "差值以該列方法減去指定對照，負值代表誤差下降。", "",
             "## 五顆等權平均", "",
             "| 方法 | 健康 MAE ± SD | 退化 RMSE ± SD | 全期 RMSE ± SD | 退化 Δ v1 | 退化 Δ Source-Only |",
             "|---|---:|---:|---:|---:|---:|"]
    for method, row in macro.iterrows():
        cells = " | ".join(f"{row[c]:.4f} ± {row[c+'_std']:.4f}" for c in FIELDS)
        lines.append(f"| {NAMES[method]} | {cells} | {row.delta_degrad_rmse_vs_v1:+.5f} | {row.delta_degrad_rmse_vs_source:+.5f} |")
    lines += ["", "![逐顆退化 RMSE 配對差值](degradation_deltas.png)", "",
              "[機制判讀與 Bearing3_2 敏感度分析](../../../../DISCUSSION.md#task-a-工況-3-五組消融)", "",
              "## 各軸承分期誤差", "", "各列為三個 seed 的平均。末兩欄列出退化 RMSE 低於各對照的 seed 數，依未四捨五入的數值判斷。"
              "同顆的三個 seed 共用一條振動序列。", ""]
    for bearing, group in per.groupby("bearing"):
        lines += [f"### {bearing}", "", "| 方法 | 健康 MAE | 退化 RMSE | 全期 RMSE | 退化 Δ v1 | 退化 Δ Source-Only | 優於 v1 | 優於 Source-Only |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in group.itertuples():
            paired = scores[(scores.bearing == bearing) & (scores.method == r.method)]
            counts = ["—" if r.method == ref else f"{(paired['delta_degrad_rmse_vs_'+suffix] < 0).sum()}/3"
                      for ref, suffix in reversed(CONTROLS.items())]
            lines.append(f"| {NAMES[r.method]} | {r.health_mae:.5f} | {r.degrad_rmse:.5f} | {r.rmse:.5f} | "
                         f"{r.delta_degrad_rmse_vs_v1:+.5f} | {r.delta_degrad_rmse_vs_source:+.5f} | {counts[0]} | {counts[1]} |")
        lines.append("")
    lines += ["[逐顆分數與三項配對差值](per_bearing.csv) · [逐 seed 結果](per_seed.csv) · [停更與退化期更新量](update_budget.csv) · [逐窗預測及門控](replays)", "",
              "每顆與每個 seed 執行一次 `python scripts/08_test_condition3.py ablate Bearing3_1 --seed 42`，"
              "將軸承名與 seed 替換為對應值。待 15 份結果齊全，執行 `python scripts/10_report_condition3_ablation.py`。", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    write_report(*evaluate())
