"""Verify the two source-only transfer folds and score all saved window predictions."""
from importlib import import_module

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure

run = import_module("13_replay_source_loco")
fit = run.fit
from src.utils.metrics import metrics

OUT = fit.OUT
METHODS = list(run.METHODS)
FIELDS = ["health_mae", "degrad_rmse", "rmse"]
KEY = ["fold", "bearing", "seed"]
REFS = {"Source-Only": "source", "TA-SSA v1": "v1", "Hard gate": "hard"}


def audit_gates(traces, preds, fpt):
    ref = pd.DataFrame(traces[0], columns=run.TRACE)
    center = ref.drift.iloc[2]
    scale = (ref.threshold.iloc[2] - center) / 4.5
    spike = ref.raw_distance >= ref.threshold
    sustained = (ref.raw_distance >= center + 3 * scale).rolling(3).sum().eq(3)
    hard_stop = (ref.drift >= ref.threshold).cummax()
    early = (spike | sustained).cummax()
    np.testing.assert_array_equal(traces[1,:,3], (~hard_stop).astype(float))
    np.testing.assert_array_equal(traces[2,:,3], ref.gamma.mask(early, 0))
    np.testing.assert_array_equal(preds[1, ~early], preds[3, ~early])
    info = {}
    for method, values in zip(METHODS[1:], traces, strict=True):
        g = pd.DataFrame(values, columns=run.TRACE)
        np.testing.assert_array_equal(g[["raw_distance","drift","threshold"]], ref[["raw_distance","drift","threshold"]])
        assert np.isfinite(g[["gamma", "steps", "step_path"]]).all().all()
        assert np.isfinite(g.iloc[3:]).all().all() and g.gamma.between(0, 1).all()
        skip = g.gamma < .001
        np.testing.assert_array_equal(g.steps, np.where(skip, 0, np.where(g.index < 3, 3, 1)))
        assert (g.loc[skip, "step_path"] == 0).all() and g.gamma.diff().dropna().le(0).all()
        stop = int(g.index[skip][0]) if skip.any() else None
        reason = "never"
        if stop is not None:
            reason = "ema_hard" if method == "Hard gate" else "soft_cutoff"
            if method == "TA-SSA v2" and early.iloc[stop]:
                reason = "spike" if spike.iloc[stop] else "sustained"
        info[method] = dict(first_skip=stop+1 if stop is not None else None, reason=reason,
                            skip_minus_fpt=stop+1-fpt if stop is not None else None,
                            updated_files=int((~skip).sum()), steps=int(g.steps.sum()),
                            degradation_steps=int(g.steps.iloc[fpt:].sum()),
                            degradation_path=g.step_path.iloc[fpt:].sum())
    return info


def evaluate():
    audit = pd.read_csv(fit.RESULTS / "source_fpt.csv").set_index("bearing")
    rows = []
    for source in (1, 2):
        cfg = fit.fold(source)
        folder = OUT / cfg["name"]
        selected = pd.read_csv(folder / "selection.csv")
        assert selected.seed.tolist() == cfg["seeds"]
        assert set(cfg["target_bearings"]).isdisjoint(cfg["train_bearings"] + cfg["val_bearings"])
        for name in cfg["target_bearings"]:
            n = int(audit.at[name, "files"])
            fpt = int(audit.at[name, "fpt"])
            assert n == fit.SOURCE_LENGTHS[name] and 3 < fpt < n
            truth = ((n - torch.arange(1, n+1)) / (n-fpt)).clamp_max(1).repeat_interleave(16)
            for row in selected.itertuples():
                with np.load(folder / "replays" / f"{name}_{row.seed}.npz") as data:
                    assert data["methods"].tolist() == METHODS and data["columns"].tolist() == run.TRACE
                    assert data["trace_methods"].tolist() == METHODS[1:]
                    assert data["bearing"].item() == name and data["seed"].item() == row.seed
                    assert data["checkpoint_sha256"].item() == row.checkpoint_sha256
                    assert data["stats_sha256"].item() == row.stats_sha256
                    pred, traces = data["predictions"], data["traces"]
                assert pred.shape == (4, n, 16) and np.isfinite(pred).all()
                assert traces.shape == (3, n, len(run.TRACE))
                timing = audit_gates(traces, pred, fpt)
                for method, windows in zip(METHODS, pred, strict=True):
                    score = metrics(truth, torch.from_numpy(windows).flatten())
                    rows.append(dict(fold=cfg["name"], bearing=name, seed=row.seed, method=method,
                                     files=n, fpt=fpt, **{field:score[field] for field in FIELDS},
                                     **timing.get(method, {"reason":"no_adaptation"})))
    scores = pd.DataFrame(rows)
    assert len(scores) == 120 and not scores.duplicated(KEY+["method"]).any()
    for method, suffix in REFS.items():
        reference = scores[scores.method == method].set_index(KEY)[FIELDS]
        paired = scores.join(reference.add_suffix("_base"), on=KEY, validate="many_to_one")
        for field in FIELDS:
            scores[f"delta_{field}_vs_{suffix}"] = scores[field] - paired[field+"_base"]
    return scores


def aggregate(scores):
    fields = FIELDS + [c for c in scores if c.startswith("delta_")]
    per = scores.groupby(["fold","bearing","method"], sort=False)[fields].mean()
    by_seed = []
    for scope, subset in [("all", scores), ("exclude_design", scores[~scores.bearing.isin(fit.VALIDATION)])]:
        seed_avg = subset.groupby(["fold","seed","method"], sort=False)[fields].mean().reset_index()
        by_seed.append(seed_avg.assign(scope=scope))
    seeds = pd.concat(by_seed, ignore_index=True)
    average = seeds.groupby(["scope","fold","method"], sort=False)[fields].mean()
    sd = seeds.groupby(["scope","fold","method"], sort=False)[FIELDS].std().add_suffix("_sd")
    scores.to_csv(OUT / "per_seed.csv", index=False)
    per.to_csv(OUT / "per_bearing.csv")
    seeds.to_csv(OUT / "fold_per_seed.csv", index=False)
    average.join(sd).to_csv(OUT / "fold_summary.csv")
    return per, average


def plot(scores):
    fig = Figure(figsize=(13, 9), layout="constrained")
    axes = fig.subplots(2, 2)
    colors = ["#737982", "#405ea0", "#bc631a", "#007960"]
    for row, (fold, group) in enumerate(scores.groupby("fold", sort=False)):
        names = group.bearing.unique()
        left, right = axes[row]
        for i, method in enumerate(METHODS):
            data = group[group.method == method]
            for j, name in enumerate(names):
                s = data[data.bearing == name].sort_values("seed")
                y = j + (i-1.5)*.185
                color = colors[i]
                mark = s.degrad_rmse
                left.plot([mark.min(), mark.max()], [y,y], color=color, lw=1.4)
                left.scatter(mark, [y]*len(s), color=color, alpha=.55, s=13)
                left.scatter(mark.mean(), y, color=color, marker="D", s=28, label=method if j == 0 else None)
                if i:
                    gap = s.skip_minus_fpt.to_numpy() / s.files.to_numpy() * 100
                    right.scatter(gap, y + np.array([-.041,0,.041]), color=color, s=24)
                    if np.isnan(gap).any():
                        right.scatter([105]*np.isnan(gap).sum(), y+np.array([-.041,0,.041])[np.isnan(gap)],
                                      marker="x", color=color, s=27)
        for ax in (left, right):
            ax.set_yticks(range(len(names)), names)
            ax.set_ylim(4.5,-.5)
            ax.grid(axis="x", alpha=.2)
            ax.set_axisbelow(True)
        right.axvline(0, color="#444", ls=":", lw=1.2)
        right.set_xticks([-100,-50,0,50,105], ["−100","−50","FPT","+50","No stop"])
        right.set_xlim(-105,116)
        title = fold.replace("_to_", " → ").upper()
        left.set_title(f"{title}   |   Degradation RMSE")
        right.set_title(f"{title}   |   First skipped file relative to FPT")
    axes[1,0].set_xlabel("RMSE  ·  diamonds show the three-seed mean")
    axes[1,1].set_xlabel("(First skip − FPT) / trajectory length, %  ·  one point per seed")
    fig.legend(*axes[0,0].get_legend_handles_labels(), ncols=4, loc="outside lower center", frameon=False)
    fig.suptitle("Task A   |   Leave-one-condition-out validation", fontsize=15)
    fig.savefig(OUT / "timing_errors.png", dpi=170)


def report(scores, per, avg):
    lines = ["# Task A 來源端留一工況驗證", "",
             "## 是否鎖定 v2", "",
             "建議暫緩正式鎖定。按方向及 seed 分組，六組的 v2 平均退化 RMSE 與全期 RMSE 都低於 v1 和硬門控。"
             "逐顆逐 seed 計算，v2 的退化 RMSE 在 30 組配對中有 25 組低於 v1、21 組低於硬門控。"
             "同顆軸承的三個 seed 共用一條振動序列。", "",
             "工況 1 → 2 的 v2 退化 RMSE 有 10/15 組低於 Source-Only。工況 2 → 1 則有 15/15 組高於 Source-Only，"
             "全期 RMSE 也有 13/15 組較高。只評估每個工況的第 1–4 顆時，兩個方向的結論仍一致。", "",
             "v2 有 11 次在離線 FPT 前停更、3 次同檔、16 次較晚。Bearing2_1 的 v2 比 FPT 早 298–370 檔，"
             "健康 MAE 為 0.00735，略低於 v1 的 0.00794。Bearing2_4 三次都在 FPT 當檔停更，"
             "退化 RMSE 卻都高於 v1。停更與 FPT 的時間差應配合預測誤差判讀。", "",
             "## 設計與資料切分", "",
             "兩個方向分開訓練 ResNet1D18。每個來源工況以第 1–4 顆訓練，以第 5 顆全期 RMSE 最低的 epoch 選模。"
             "每個 seed 訓練 80 個 epoch。只用四顆訓練軸承建立正規化統計、PCA 與健康基準。另一工況五顆全數作為模擬目標。", "",
             "每顆軸承及方法獨立重置。沿用 v1 的凍結監控器、來源 BN 統計、健康對齊與 Adam。硬門控在 EMA 達 4.5σ 停更。"
             "v2 在 v1 上增加未平滑漂移達 4.5σ 或連續三檔達 3σ 即停更的規則。"
             "只用過去及當下的無標籤視窗更新。預測完成後才依來源端既有 FPT 計分，當檔算健康期，逐窗預測限制在 [0,1]。", "",
             "## 兩個方向的平均誤差", "",
             "每個 seed 對軸承等權平均，再平均三個 seed。兩顆第 5 號軸承的歷史漂移曾參與 v2 設計，另列排除該顆後的敏感度分析。", "",
             "| 模擬方向 | 評估範圍 | 方法 | 健康 MAE | 退化 RMSE | 全期 RMSE |","|---|---|---|---:|---:|---:|"]
    def cells(series):
        return " | ".join(f"{series[f]:.5f}" for f in FIELDS)
    for (scope, fold, method), data in avg.iterrows():
        label = "五顆" if scope == "all" else "第 1–4 顆"
        lines.append(f"| {fold} | {label} | {method} | {cells(data)} |")
    lines += ["", "![兩個方向的退化誤差及首次停更](timing_errors.png)","",
              "左圖菱形為三個 seed 的平均，線段為最小到最大值。右圖以軸承全長百分比表示首次停更檔與 FPT 的差。負值代表在 FPT 前停更，叉號表示持續更新至最後一檔。", "",
              "## 逐顆分期與停更檔", "",
              "誤差為三個 seed 的平均。首次停更欄依 seed 42／123／2026 排列，為第一次略過更新的原始檔號。未停代表全程更新，Source-Only 全程固定。", ""]
    for fold, block in scores.groupby("fold", sort=False):
        lines += [f"### {fold}", "", "| 軸承 | 檔數 | FPT | 方法 | 健康 MAE | 退化 RMSE | 全期 RMSE | 首次停更檔 |",
                  "|---|---:|---:|---|---:|---:|---:|---|"]
        for (name,method), group in block.groupby(["bearing","method"], sort=False):
            s = group.set_index("seed").loc[[42,123,2026]]
            stops = "／".join(str(int(v)) if pd.notna(v) else "未停" for v in s.first_skip)
            if method == "Source-Only":
                stops = "—"
            lines.append(f"| {name} | {s.files.iloc[0]} | {s.fpt.iloc[0]} | {method} | {cells(per.loc[fold,name,method])} | {stops} |")
        lines += ["", "| 軸承 | v2 健康 Δ v1 | 退化 Δ v1 | 退化 Δ 硬門控 | 退化 Δ Source-Only | 全期 Δ v1 | 退化勝／平／負對 v1 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name, s in block[block.method == "TA-SSA v2"].groupby("bearing"):
            r = per.loc[fold,name,"TA-SSA v2"]
            delta = s.delta_degrad_rmse_vs_v1
            lines.append(f"| {name} | {r.delta_health_mae_vs_v1:+.5f} | {delta.mean():+.5f} | {r.delta_degrad_rmse_vs_hard:+.5f} | "
                         f"{r.delta_degrad_rmse_vs_source:+.5f} | {r.delta_rmse_vs_v1:+.5f} | {(delta<0).sum()}／{(delta==0).sum()}／{(delta>0).sum()} |")
        lines += ["", "Δ 為 v2 減去對照。負值代表誤差降低，勝平負依未四捨五入的分數計算。", ""]
    lines += ["[逐 seed 誤差與停更檔](per_seed.csv) · [逐顆配對差值](per_bearing.csv) · [各方向分數與標準差](fold_summary.csv) · "
              "[各方向逐 seed 分數](fold_per_seed.csv) · [工況 1 選模](c1_to_c2/selection.csv) · [工況 2 選模](c2_to_c1/selection.csv)", "",
              "## 重現步驟", "",
              "分別以 1 和 2 作為來源參數執行 `python scripts/12_fit_source_loco.py --source 1`。每個方向對 42、123、2026 執行 "
              "`python scripts/13_replay_source_loco.py --source 1 --seed 42`，最後執行 `python scripts/14_report_source_loco.py`。", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    scores = evaluate()
    per, avg = aggregate(scores)
    plot(scores)
    report(scores, per, avg)
