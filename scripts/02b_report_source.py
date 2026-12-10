"""Summarize Task A validation-selected checkpoints across the configured seeds."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.xjtu_sy import fft_windows, read_signal, source_files
from src.models.backbone_1d import ResNet1D18


@torch.inference_mode()
def plot_predictions(raw, folder, checkpoints, cfg, fpt, measurements):
    """Replay each checkpoint on raw source data and plot one mean prediction per file."""
    models = []
    for seed in cfg["seeds"]:
        saved = torch.load(checkpoints / f"{cfg['name']}_seed{seed}_source.pt", map_location="cpu", weights_only=True)
        model = ResNet1D18().eval()
        model.load_state_dict(saved["model_state_dict"])
        models.append((model, saved["norm_mean"], saved["norm_std"]))
    figure = Figure(figsize=(12, 13), layout="constrained")
    axes = figure.subplots(5, 2, sharey=True).flatten()
    trajectories = []
    for ax, (name, row) in zip(axes, fpt.iterrows()):
        files = source_files(raw, name)
        signals = torch.from_numpy(np.concatenate([fft_windows(read_signal(p)).astype(np.float32) for p in files]))
        index = np.arange(1, len(files) + 1)
        truth = np.minimum(1.0, (len(files) - index) / (len(files) - row.fpt))
        trace = pd.DataFrame(dict(bearing=name, file_idx=index, reference_rul=truth))
        cols = []
        for seed, (model, mean, std), scored in zip(cfg["seeds"], models, measurements):
            preds = torch.cat([model((x - mean) / (std + 1e-6)).flatten().clamp(0, 1)
                               for x in signals.split(cfg["batch_size"])]).numpy().reshape(-1, 16)
            rmse = np.mean((preds - truth[:, None])**2)**0.5
            if not np.isclose(rmse, scored.set_index("bearing").at[name, "rmse"], atol=2e-5):
                raise ValueError(f"Raw-data replay mismatch for {name}, seed {seed}")
            col = f"prediction_seed{seed}"
            trace[col] = preds.mean(axis=1)
            cols.append(col)
        trajectories.append(trace)
        estimates = trace[cols].to_numpy()
        ax.fill_between(index, estimates.min(axis=1), estimates.max(axis=1), color="#8ec7d3",
                        alpha=.5, label="Range across seeds")
        ax.plot(index, estimates.mean(axis=1), color="#116680", label="Mean prediction")
        ax.plot(index, truth, color="#322f30", linestyle="--", label="FPT-based RUL")
        ax.set(title=f"{name} ({row.split})", ylabel="Normalized RUL", xlabel="File index",
               ylim=(-.03, 1.05), xlim=(1, len(files)))
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle("Task A source-only predictions | 16-window mean for each file")
    pd.concat(trajectories).to_csv(folder / "file_predictions.csv", index=False)
    figure.savefig(folder / "source_predictions.png", dpi=160)


def summarize(config, folder, checkpoints, raw):
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    names = cfg["train_bearings"] + cfg["val_bearings"]
    fpt = pd.read_csv(folder / "source_fpt.csv").set_index("bearing").loc[names]
    measurements, selections = [], []
    for seed in cfg["seeds"]:
        frame = pd.read_csv(folder / f"metrics_seed{seed}.csv").set_index("bearing")
        history = pd.read_csv(folder / f"history_seed{seed}.csv")
        if list(frame.index) != names or history.epoch.tolist() != list(range(1, cfg["epochs"] + 1)):
            raise ValueError(f"Incomplete seed {seed}")
        path = checkpoints / f"{cfg['name']}_seed{seed}_source.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        best = history.loc[history.val_macro_rmse.idxmin()]
        valid = frame.loc[cfg["val_bearings"], "rmse"]
        if (saved["seed"] != seed or saved["epoch"] != best.epoch
                or not (frame.epoch == best.epoch).all()
                or not np.isclose(best.val_macro_rmse, valid.mean(), rtol=1e-6)
                or not np.isclose(saved["val_macro_rmse"], valid.mean(), rtol=1e-6)):
            raise ValueError(f"Checkpoint and selected metrics disagree for seed {seed}")
        selections.append(dict(seed=seed, epoch=saved["epoch"], **valid.to_dict(),
                               val_macro_rmse=valid.mean(), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        measurements.append(frame.reset_index())

    selections = pd.DataFrame(selections)
    selections.to_csv(folder / "checkpoint_selection.csv", index=False)
    metrics = ["rmse", "mae", "health_mae", "degrad_rmse", "asymmetric_score"]
    aggregate = pd.concat(measurements).groupby("bearing")[metrics].agg(["mean", "std"])
    aggregate.columns = ["_".join(pair) for pair in aggregate.columns]
    results = fpt.join(aggregate)
    results.to_csv(folder / "per_bearing_summary.csv")
    plot_predictions(raw, folder, checkpoints, cfg, fpt, measurements)
    lines = [
        "# Task A 的 Source-Only 結果", "",
        "以工況 1、2 各四顆軸承訓練 ResNet1D18，保留 Bearing1_5 和 Bearing2_5 選模。"
        "每個 seed 訓練 80 個 epoch，取兩顆驗證軸承等權平均 RMSE 最低的 epoch。"
        "特徵正規化統計僅取自八顆訓練軸承，評估時將預測裁切至 [0, 1]。", "",
        "## FPT 與逐顆誤差", "",
        "前 20 檔各自估計兩個通道的 RMS 平均值與母體標準差。自第 21 檔起，任一通道連續五檔高於自身平均加三個標準差，"
        "以該段首檔作為離線 FPT，第五檔才可確認。RUL 在 FPT 當檔仍為 1，其後線性遞減至 0。"
        "所有誤差均以 16 個視窗／檔逐窗計算，再於各顆軸承內彙總。下表列三個 seed 的平均及 RMSE 樣本標準差。", "",
        "| 軸承 | 用途 | 檔數 | FPT | 確認檔 | 退化檔數 | RMSE ± SD | MAE | 健康 MAE | 退化 RMSE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in results.iterrows():
        role = "訓練" if row.split == "train" else "驗證"
        lines.append(f"| {name} | {role} | {row.files} | {row.fpt} | {row.confirmed} | {row.degradation_files} "
                     f"| {row.rmse_mean:.4f} ± {row.rmse_std:.4f} | {row.mae_mean:.4f} "
                     f"| {row.health_mae_mean:.4f} | {row.degrad_rmse_mean:.4f} |")
    lines += ["", "## 兩顆來源驗證軸承的選模結果", "",
              "| Seed | Epoch | Bearing1_5 RMSE | Bearing2_5 RMSE | Macro-RMSE |",
              "|---:|---:|---:|---:|---:|"]
    for row in selections.itertuples():
        lines.append(f"| {row.seed} | {row.epoch} | {row.Bearing1_5:.4f} | {row.Bearing2_5:.4f} | {row.val_macro_rmse:.4f} |")
    scores = selections.val_macro_rmse
    lines += ["", f"驗證 Macro-RMSE 為 **{scores.mean():.4f} ± {scores.std():.4f}**（三個 seed，樣本標準差）。"
              "這衡量以來源驗證集選模後的表現。工況 3 留待設定鎖定後評估。", "",
              "[逐顆完整指標](per_bearing_summary.csv) · [Checkpoint 雜湊與選模分數](checkpoint_selection.csv) · "
              "[雙通道 RMS 與門檻圖](source_fpt.png) · [逐顆預測曲線](source_predictions.png) · "
              "[逐檔預測](file_predictions.csv)", "",
              "## 重跑", "", "從專案根目錄依序執行下列指令。資料放置於 `data/raw/XJTU-SY/`。", "",
              "```powershell", "python scripts/01_verify_and_eda_xjtu.py", "python scripts/02_train_source.py",
              "python scripts/02b_report_source.py", "```", ""]
    (folder / "SOURCE_ONLY.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/xjtu_speed_extrap.yaml"))
    parser.add_argument("--folder", type=Path, default=Path("outputs/results/task_a"))
    parser.add_argument("--checkpoints", type=Path, default=Path("outputs/checkpoints"))
    parser.add_argument("--root", type=Path, default=Path("data/raw/XJTU-SY"))
    args = parser.parse_args()
    torch.set_num_threads(min(6, torch.get_num_threads()))
    summarize(args.config, args.folder, args.checkpoints, args.root)
