"""Plot online predictions and report paired source-validation errors."""

from pathlib import Path
import sys

import pandas as pd
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.xjtu_sy import VALIDATION
from src.methods.online_rul import METHODS
from src.methods.source_stats import VALIDATION_RESULTS


def report(folder):
    scores = pd.read_csv(folder / "per_seed.csv")
    predictions = pd.read_csv(folder / "predictions.csv")
    stats = pd.read_csv(folder / "source_stats.csv")
    seeds = [42, 123, 2026]
    keys = pd.MultiIndex.from_product([VALIDATION, METHODS, seeds], names=["bearing", "method", "seed"])
    table = scores.set_index(keys.names).reindex(keys)
    if len(scores) != len(keys) or table.isna().any().any():
        raise ValueError("Expected complete paired scores for all 24 runs")
    fields = ["health_mae", "delta_health_mae", "degrad_rmse", "delta_degrad_rmse", "rmse"]
    by_bearing = table[fields].groupby(level=["bearing", "method"], sort=False).mean()
    lines = ["# Task A 來源驗證的線上適應結果", "",
             "八顆來源訓練軸承各佔 1/8 權重。依八顆完整壽命的特徵擬合 PCA，再將各顆截至離線 FPT 的健康視窗投影到相同基底，"
             "保存健康均值、合併標準差、軸承內標準差的等權平均，以及線性頭對各主成分的權重。"
             "每個 seed 使用各自 checkpoint 內的輸入正規化參數、PCA 與 FR 直方圖。", "",
             "| Seed | 選中 epoch | 主成分數 | 累計解釋變異 | 全壽命視窗 | 健康視窗 |",
             "|---:|---:|---:|---:|---:|---:|"]
    for s in stats.itertuples():
        lines.append(f"| {s.seed} | {s.epoch} | {s.k} | {s.explained:.2%} | {s.train_windows} | {s.healthy_windows} |")
    lines.extend(["", "## 每顆軸承的分期表現", "",
                  "每檔 16 個視窗共享離線 RUL 標籤，逐窗裁切預測至 [0, 1] 後計分。表中為三個 seed 的平均。"
                  "Δ 為同軸承、同 seed 相對 Source-Only 的配對差，負值表示誤差下降。"
                  "Bearing1_5 有 30 個健康檔、22 個退化檔，Bearing2_5 有 122 個健康檔、217 個退化檔。", "",
                  "| 軸承 | 方法 | 健康 MAE | Δ | 退化 RMSE | Δ | 全期 RMSE |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for (bearing, method), r in by_bearing.iterrows():
        lines.append(f"| {bearing} | {method} | {r.health_mae:.4f} | {r.delta_health_mae:+.4f} "
                     f"| {r.degrad_rmse:.4f} | {r.delta_degrad_rmse:+.4f} | {r.rmse:.4f} |")
    lines.extend(["", "## 串流與更新設定", "",
                  "同顆軸承依檔號逐批處理，每批 16 個同步切出的 FFT 視窗。每個方法在每顆軸承開頭重載同一 seed 的來源權重。"
                  "適應器只接收當批訊號，持續更新至末檔；所有預測完成後才以 FPT 切分階段。這兩顆來源驗證軸承也曾用於選擇來源 checkpoint。", "",
                  "- Source-Only 使用 eval 模式和來源 BN 統計。BN-adapt 使用當批 BN 統計，所有模型參數固定。",
                  "- FR 用 256 維倒數第二層特徵和 1 維未裁切預測的全壽命直方圖，以逐維對稱 KL 對齊。"
                  "原始各維以來源最小、最大值縮放，使用 8 個 soft bins、溫度 0.01。每批以 Adam（lr 0.0001）更新編碼器，線性頭凍結。",
                  "- SSA (Online RUL) 用 32 個主成分、非正規化的回歸權重及雙向高斯 KL 對齊全壽命統計。"
                  "每批以 Adam（lr 0.002）只更新編碼器 BN affine；目標變異數使用母體估計加 1e-6。",
                  "- FR 與 SSA 均採當批 BN、每批一步、梯度範數裁切 1。三種適應法均在同批更新後預測，BN buffers 每批僅寫入一次。"
                  "健康基準已單獨保存供 TA-SSA 使用。", "",
                  "BN-adapt、回歸版 FR 與 SSA 的參考設定見 [Adachi et al., Appendix C.3](https://proceedings.iclr.cc/paper_files/paper/2025/file/c19c4def293b6a63db1ff27143dd4f10-Paper-Conference.pdf)。"
                  "FR 的分箱與對稱 KL 依據 [Eastwood et al., §3 及 Appendix A](https://www.ianxmason.com/papers/bufr.pdf)。", "",
                  "[逐 seed 指標](per_seed.csv) · [逐顆平均與標準差](per_bearing.csv) · [逐檔預測曲線](validation_predictions.png) · [來源統計摘要](source_stats.csv)", "",
                  "重跑次序為 `python scripts/03_extract_stats.py`、`python scripts/04_validate_baselines.py`、`python scripts/04b_report_validation.py`。", ""])
    (folder / "VALIDATION.md").write_text("\n".join(lines), encoding="utf-8")
    figure = Figure(figsize=(11, 4.4), layout="constrained")
    for name, ax in zip(VALIDATION, figure.subplots(1, 2, sharey=True)):
        data = predictions[predictions.bearing == name]
        reference = data.groupby("file_idx").reference_rul.first()
        ax.plot(reference, color="black", ls="--", label="FPT-based RUL", zorder=5)
        for method, color in zip(METHODS, ["#2c728e", "#b85c0d", "#8c4890", "#318456"]):
            curve = data[data.method == method].groupby("file_idx").prediction.mean()
            ax.plot(curve, label=method, color=color, lw=1.5)
        ax.set(title=name, xlabel="File index", ylim=(-.04, 1.04), xlim=(1, len(reference)))
    figure.axes[0].set_ylabel("Normalized RUL")
    figure.legend(*figure.axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=5)
    figure.suptitle("Source validation | file predictions averaged across three seeds")
    figure.savefig(folder / "validation_predictions.png", dpi=160)


if __name__ == "__main__":
    report(VALIDATION_RESULTS)
