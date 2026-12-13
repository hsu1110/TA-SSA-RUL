"""Score saved condition-3 predictions after all five bearings and three seeds finish."""
import hashlib
from importlib import import_module
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

replay = import_module("08_test_condition3")
from src.datasets.xjtu_sy import detect_fpt
from src.utils.metrics import metrics

OUT = replay.OUT
FIELDS = ["health_mae", "degrad_rmse", "rmse"]
COLORS = ["#00728a", "#b54b19", "#6d4d93"]
STYLES = ["-", "--", "-."]


def evaluate():
    lock = replay.protocol()
    digest = hashlib.sha256(replay.LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    seeds = [r["seed"] for r in lock["checkpoints"]]
    for name in lock["target_bearings"]:
        for seed in seeds:
            if not (OUT / "replays" / f"{name}_{seed}.npz").is_file():
                raise FileNotFoundError(f"Missing replay for {name}, seed {seed}")
    audits, scores, traces, budgets = [], [], [], []
    for name in lock["target_bearings"]:
        rms = np.load(replay.CACHE / f"{name}_rms.npy")
        n = replay.LENGTHS[name]
        if rms.shape != (n, 2) or not np.isfinite(rms).all():
            raise ValueError(f"Invalid RMS: {name}")
        fpt, threshold, channels = detect_fpt(rms)
        audits.append(dict(bearing=name, files=n, fpt=fpt, confirmed=fpt+4 if fpt else None,
                           healthy_files=fpt, degradation_files=n-fpt if fpt else None,
                           channel="+".join(c for c, hit in zip(("H", "V"), channels) if hit),
                           threshold_h=threshold[0], threshold_v=threshold[1]))
        idx = torch.arange(1, n+1)
        if fpt is not None:
            truth = ((n-idx)/(n-fpt)).clamp_max(1).repeat_interleave(16)
        for seed in seeds:
            with np.load(OUT / "replays" / f"{name}_{seed}.npz") as run:
                methods = run["methods"].tolist()
                pred = run["predictions"]
                if (methods != lock["methods"] or run["lock_sha256"].item() != digest or
                        pred.shape != (len(methods), n, 16) or not np.isfinite(pred).all()):
                    raise ValueError(f"Invalid replay: {name} {seed}")
                for method, windows in zip(methods, pred):
                    result = metrics(truth, torch.from_numpy(windows).flatten()) if fpt else dict.fromkeys(FIELDS, np.nan)
                    scores.append(dict(bearing=name, seed=seed, method=method, **{c: result[c] for c in FIELDS}))
                trace = pd.DataFrame(run["trace"], columns=run["columns"].tolist())
            if len(trace) != n or not np.isfinite(trace[["gamma", "update_l2", "step_path", "steps"]]).all().all():
                raise ValueError(f"Invalid gate trace: {name} {seed}")
            stopped = trace.gamma < .001
            if (trace.gamma.diff() > 0).any() or (trace.loc[stopped, ["steps","update_l2","step_path"]] != 0).any().any():
                raise AssertionError("Non-monotone gate or nonzero skipped updates")
            if (trace.update_l2 > trace.step_path + 1e-7).any():
                raise AssertionError("Net displacement exceeds optimizer path")
            trace = trace.assign(bearing=name, seed=seed, file_idx=idx.numpy(), steps=trace.steps.astype(int))
            skipped_idx = trace.loc[stopped, "file_idx"]
            budgets.append(dict(bearing=name, seed=seed, fpt=fpt, first_skip=skipped_idx.min(),
                                updated_files=int((trace.steps > 0).sum()), optimizer_steps=int(trace.steps.sum()),
                                total_step_path=trace.step_path.sum(),
                                degradation_step_path=trace.loc[trace.file_idx > fpt, "step_path"].sum() if fpt else np.nan))
            traces.append(trace)
    scores = pd.DataFrame(scores)
    for method, suffix in [("Source-Only", "source"), ("SSA", "ssa")]:
        base = scores[scores.method == method].set_index(["bearing", "seed"])[FIELDS]
        refs = scores.join(base.add_suffix("_ref"), on=["bearing", "seed"])
        for c in FIELDS:
            scores[f"delta_{c}_vs_{suffix}"] = refs[c] - refs[c+"_ref"]
    return pd.DataFrame(audits), scores, pd.concat(traces, ignore_index=True), pd.DataFrame(budgets)


def plot(traces, audits):
    fig, axes = plt.subplots(len(audits), 2, figsize=(12, 12), sharex="row", sharey="col", layout="constrained")
    for row, audit in enumerate(audits.itertuples()):
        subset = traces[traces.bearing == audit.bearing]
        for (seed, s), color, style in zip(subset.groupby("seed"), COLORS, STYLES):
            for ax, field in zip(axes[row], ["gamma", "update_l2"]):
                ax.plot(s.file_idx, s[field], color=color, ls=style, lw=1.3, label=f"Seed {seed}")
        for ax in axes[row]:
            if pd.notna(audit.fpt):
                ax.axvline(audit.fpt, ls=":", color="#373737", lw=1.3, label="Offline FPT")
            ax.set_xlim(1, audit.files)
            ax.grid(axis="y", alpha=.22)
        axes[row,0].set_ylabel(audit.bearing)
    axes[0,0].set_title("Gate weight  γ")
    axes[0,1].set_title("Measured BN affine displacement  ‖Δθ‖₂")
    for ax in axes[-1]:
        ax.set_xlabel("File index (1 file per minute)")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    fig.suptitle("Task A  |  Locked TA-SSA v1 on condition 3")
    fig.savefig(OUT / "gate_updates.png", dpi=180)
    plt.close(fig)


def write_report(audits, scores, traces, budgets):
    def summary(frame, keys):
        tbl = frame.groupby(keys, sort=False)[FIELDS].agg(["mean", "std"])
        tbl.columns = ["_".join(c) for c in tbl.columns]
        return tbl.reset_index()
    per = summary(scores, ["bearing", "method"])
    macro = summary(scores.groupby(["seed","method"], as_index=False, sort=False)[FIELDS].mean(), ["method"])
    for file, table in [("per_seed",scores), ("per_bearing",per), ("macro",macro), ("fpt",audits), ("update_budget",budgets)]:
        table.to_csv(OUT / f"{file}.csv", index=False)
    traces.to_csv(OUT / "gate_trace.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    plot(traces, audits)
    def cells(r):
        return " | ".join(f"{getattr(r,c+'_mean'):.4f} ± {getattr(r,c+'_std'):.4f}" for c in FIELDS)
    lines = ["# Task A 工況 3 正式測試", "",
             "以來源驗證選出的 checkpoint（seed 42、123、2026）重播 40 Hz、10 kN 的五顆軸承。"
             "v1 設定與各檔雜湊已在測試前提交。[設定鎖](../../../../configs/task_a_v1_lock.json)", "",
             "每個方法在每顆軸承、每個 seed 都從各自的來源 checkpoint 重新開始，依時間順序逐檔讀取 16 個視窗。"
             "全部重播結束後才套用來源端固定的 FPT 規則。前 20 檔估計各通道 RMS 基準，同一通道連續五檔超出均值加三個母體標準差，取首檔為 FPT。"
             "FPT 當檔仍為健康期，其後的參考 RUL 線性下降至零。各方法逐窗截斷預測至 [0,1] 再計分。", "",
             "## 五顆軸承等權平均", "", "每個 seed 先對各顆軸承的指標等權平均，再列三個 seed 的平均 ± 樣本標準差。", "",
             "| 方法 | 健康 MAE | 退化 RMSE | 全期 RMSE |","|---|---:|---:|---:|"]
    lines += [f"| {r.method} | {cells(r)} |" for r in macro.itertuples()]
    lines += ["", "## 逐顆比較", "", "各列為該顆軸承三個 seed 的平均 ± 樣本標準差。", "",
              "| 軸承 | 方法 | 健康 MAE | 退化 RMSE | 全期 RMSE |","|---|---|---:|---:|---:|"]
    lines += [f"| {r.bearing} | {r.method} | {cells(r)} |" for r in per.itertuples()]
    lines += ["", "## 門控與更新", "", "![逐顆門控權重與實際更新量](gate_updates.png)", "",
              "每列是一顆軸承，左圖為實際乘在 loss 上的 γ，右圖為同檔最後與最初的 BN 權重及偏置向量之差的 L2 範數。"
              "虛直線為離線 FPT。γ 首次小於 0.001 的檔起持續推論，參數停止更新。下表的累計步長加總每個 Adam 步的實測位移。", "",
              "| 軸承 | 健康／退化檔數 | Seed | 首次停更檔 | Adam 步數 | 退化期累計步長 |","|---|---:|---:|---:|---:|---:|"]
    for r in budgets.merge(audits[["bearing","healthy_files","degradation_files"]],on="bearing").itertuples():
        stop = str(int(r.first_skip)) if pd.notna(r.first_skip) else "未停更"
        phases = f"{int(r.healthy_files)}／{int(r.degradation_files)}" if pd.notna(r.healthy_files) else "FPT 未檢出"
        lines.append(f"| {r.bearing} | {phases} | {r.seed} | {stop} | {r.optimizer_steps} | {r.degradation_step_path:.3f} |")
    lines += ["", "[逐 seed 分數與配對差](per_seed.csv) · [逐顆總表](per_bearing.csv) · [FPT 稽核](fpt.csv) · "
              "[逐檔門控與參數位移](gate_trace.csv.gz) · [逐窗預測與門控原始記錄](replays)", "",
              "## 重現", "", "在專案根目錄依序對各顆執行 `python scripts/08_test_condition3.py prepare Bearing3_1`"
              "（將軸承名換成對應編號）。對每顆及每個 seed 執行 `python scripts/08_test_condition3.py replay Bearing3_1 --seed 42`。"
              "最後執行 `python scripts/09_report_condition3.py` 可重建本報告。",""]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    write_report(*evaluate())
