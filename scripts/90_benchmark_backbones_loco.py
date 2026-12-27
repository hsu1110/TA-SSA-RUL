"""Milestone 2: 4-backbone Source-Only benchmark on XJTU-SY Source LOCO (Condition 1 <-> Condition 2).

Compares B0 (resnet1d18), B1 (drsn1d), B2 (drsn_gru), B3 (drsn_mtcn) using identical
Welch overlapping spectra (50% overlap, Hann window), balanced sampling, and causal
sliding windows (seq_len=16 for temporal backbones). Condition 3 is strictly untouched.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.dual_scale_xjtu import build_causal_sequences, load_loco_fold
from src.methods.source_stats import source_statistics
from src.models.bearing_backbones import build_backbone
from src.utils.device import seed_everything
from src.utils.rul_robustness import penalties

OUT_DIR = Path("outputs/results/dual_scale/backbone_comparison")
CKPT_ROOT = Path("outputs/checkpoints/dual_scale")
OLD_REF_CSV = Path("outputs/results/task_a/source_loco/error_budget/summary.csv")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_metrics(truth: torch.Tensor, pred: torch.Tensor) -> dict[str, float]:
    t = truth.detach().cpu().double().numpy()
    p = pred.detach().cpu().double().numpy().clip(0.0, 1.0)
    if not np.isfinite(p).all():
        raise FloatingPointError("Nonfinite prediction in file_metrics")
    e = p - t
    healthy = t == 1.0
    pos, neg = penalties(e)
    total = pos + neg
    de = e[~healthy]
    return dict(
        health_mae=float(np.abs(e[healthy]).mean()),
        degrad_rmse=float(np.sqrt((de ** 2).mean())),
        rmse=float(np.sqrt((e ** 2).mean())),
        mae=float(np.abs(e).mean()),
        asymmetric_score=float(total.mean()),
        health_score=float(total[healthy].mean()),
        degrad_score=float(total[~healthy].mean()),
        degrad_over=float(pos[~healthy].mean()),
        degrad_under=float(neg[~healthy].mean()),
        over_010=float((de > 0.10).mean()),
        bias=float(de.mean()),
    )


def build_balanced_pools(fold: dict, seq_len: int, is_temporal: bool) -> tuple[list[tuple[str, np.ndarray]], dict[str, torch.Tensor]]:
    """Precompute training index pools (healthy & degraded) and optional sequence tensors."""
    train_data: dict[str, torch.Tensor] = {}
    pools: list[tuple[str, np.ndarray]] = []
    for name in fold["train_bearings"]:
        snaps = fold["snapshots"][name]
        train_data[name] = build_causal_sequences(snaps, seq_len=seq_len) if is_temporal else snaps
        fpt = fold["fpts"][name]
        n = len(snaps)
        pools.append((name, np.arange(0, fpt)))
        pools.append((name, np.arange(fpt, n)))
    return pools, train_data


def _prepare_batch(train_data: dict[str, torch.Tensor], labels: dict[str, torch.Tensor], chosen: list[tuple[str, int]]):
    xs = torch.stack([train_data[b][i] for b, i in chosen], dim=0)
    ys = torch.stack([labels[b][i] for b, i in chosen], dim=0)
    return xs, ys


def train_one_run(
    backbone_name: str,
    fold: dict,
    seed: int,
    cfg: dict,
    epochs: int,
    smoke_test: bool = False,
) -> dict:
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    seq_len = int(cfg["data"]["seq_len"])
    batch_size = int(cfg["train"]["batch_size"])
    half_n = int(cfg["train"]["samples_per_bearing_per_epoch"]) // 2

    model = build_backbone(backbone_name)
    is_temporal = model.is_temporal
    pools, train_data = build_balanced_pools(fold, seq_len=seq_len, is_temporal=is_temporal)

    optim = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"]["lr"]), weight_decay=float(cfg["train"]["weight_decay"]))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max(epochs, 1))

    ckpt_dir = CKPT_ROOT / backbone_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{fold['name']}_seed{seed}_source.pt"
    stats_path = ckpt_dir / f"{fold['name']}_seed{seed}_source_stats.pt"

    val_name = fold["val_bearings"][0]
    val_snaps = fold["snapshots"][val_name]
    val_y = fold["labels"][val_name]

    best_rmse = float("inf")
    best_epoch = 0
    best_state = None
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        chosen: list[tuple[str, int]] = []
        for bname, pool in pools:
            idx = rng.choice(pool, size=half_n, replace=len(pool) < half_n)
            chosen.extend((bname, int(i)) for i in idx)
        rng.shuffle(chosen)

        loss_sum = 0.0
        for start in range(0, len(chosen), batch_size):
            batch_items = chosen[start:start + batch_size]
            bx, by = _prepare_batch(train_data, fold["labels"], batch_items)
            optim.zero_grad(set_to_none=True)
            pred = model(bx).flatten()
            loss = torch.nn.functional.mse_loss(pred, by)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss: {backbone_name} {fold['name']} seed={seed} ep={epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            loss_sum += loss.item() * len(batch_items)

        schedule.step()
        model.eval()
        with torch.inference_mode():
            val_feats = model.encode_trajectory(val_snaps, seq_len=seq_len)
            val_pred = model.predict_from_features(val_feats).flatten()
            val_rmse = file_metrics(val_y, val_pred)["rmse"]
        if not np.isfinite(val_rmse):
            raise FloatingPointError(f"Nonfinite val_rmse: {backbone_name} {fold['name']} seed={seed} ep={epoch}")
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        ep_sec = time.perf_counter() - ep_t0
        if smoke_test or epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(
                f"[{backbone_name} | {fold['name']} | seed={seed}] "
                f"ep {epoch:02d}/{epochs} loss={loss_sum / len(chosen):.5f} "
                f"val={val_rmse:.5f} best={best_rmse:.5f}@{best_epoch} ({ep_sec:.2f}s/ep)",
                flush=True,
            )

    total_sec = time.perf_counter() - t_start
    if smoke_test:
        return dict(backbone=backbone_name, fold=fold["name"], seed=seed, epochs=epochs, total_sec=total_sec, sec_per_ep=total_sec / epochs, val_rmse=best_rmse)

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    saved = dict(
        backbone=backbone_name,
        fold=fold["name"],
        source_cond=fold["source_cond"],
        seed=seed,
        epoch=best_epoch,
        val_rmse=best_rmse,
        seq_len=seq_len,
        norm_mean=fold["norm_mean"],
        norm_std=fold["norm_std"],
        train_bearings=fold["train_bearings"],
        val_bearings=fold["val_bearings"],
        target_bearings=fold["target_bearings"],
        model_state_dict=best_state,
        config=cfg,
    )
    tmp_ckpt = ckpt_path.with_suffix(".tmp")
    torch.save(saved, tmp_ckpt)
    tmp_ckpt.replace(ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)

    # Extract equal-bearing PCA source statistics strictly on the 4 training bearings
    with torch.inference_mode():
        features = [model.encode_trajectory(fold["snapshots"][b], seq_len=seq_len) for b in fold["train_bearings"]]
        healthy_counts = [int(fold["fpts"][b]) for b in fold["train_bearings"]]
    stats = source_statistics(features, healthy_counts, model.head, k=int(cfg["subspace"]["pca_k"]))
    stats.update(
        backbone=backbone_name,
        train_bearings=fold["train_bearings"],
        seed=seed,
        epoch=best_epoch,
        seq_len=seq_len,
        checkpoint_sha256=ckpt_sha,
    )
    tmp_stats = stats_path.with_suffix(".tmp")
    torch.save(stats, tmp_stats)
    tmp_stats.replace(stats_path)
    stats_sha = sha256_file(stats_path)

    # Evaluate Source-Only on the 5 target bearings of the opposite condition
    rows = []
    preds_store = {}
    with torch.inference_mode():
        for b in fold["target_bearings"]:
            feats = model.encode_trajectory(fold["snapshots"][b], seq_len=seq_len)
            pred = model.predict_from_features(feats).flatten()
            m = file_metrics(fold["labels"][b], pred)
            rows.append(
                dict(
                    backbone=backbone_name,
                    fold=fold["name"],
                    seed=seed,
                    epoch=best_epoch,
                    val_rmse=best_rmse,
                    bearing=b,
                    fpt=fold["fpts"][b],
                    files=len(fold["labels"][b]),
                    **m,
                )
            )
            preds_store[b] = pred.cpu().numpy()

    rec_dir = Path("data/processed/dual_scale/source_eval") / backbone_name
    rec_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        rec_dir / f"{fold['name']}_seed{seed}.npz",
        **preds_store,
        checkpoint_sha256=ckpt_sha,
        stats_sha256=stats_sha,
        epoch=best_epoch,
    )
    return dict(
        backbone=backbone_name,
        fold=fold["name"],
        seed=seed,
        epoch=best_epoch,
        val_rmse=best_rmse,
        total_sec=total_sec,
        explained_var_ratio=stats["explained_var_ratio"],
        checkpoint_sha256=ckpt_sha,
        stats_sha256=stats_sha,
        rows=rows,
    )


def summarize_and_report(all_rows: list[dict], folds_data: dict[int, dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "per_seed_bearing.csv", index=False)

    metric_cols = ["health_mae", "degrad_rmse", "rmse", "mae", "asymmetric_score", "degrad_over", "degrad_under", "over_010", "bias"]
    per_bearing = df.groupby(["backbone", "fold", "bearing"], as_index=False)[metric_cols].mean()
    per_bearing.to_csv(OUT_DIR / "per_bearing.csv", index=False)

    # Seed-level macro averages per fold and balanced bidirectional
    seed_fold = df.groupby(["backbone", "fold", "seed"], as_index=False)[metric_cols].mean()
    seed_bal = seed_fold.groupby(["backbone", "seed"], as_index=False)[metric_cols].mean()
    seed_bal["fold"] = "balanced"
    seed_all = pd.concat([seed_fold, seed_bal], ignore_index=True)

    summary_rows = []
    for (bb, fld), grp in seed_all.groupby(["backbone", "fold"]):
        rec = dict(backbone=bb, fold=fld, n_seeds=len(grp))
        for c in metric_cols:
            rec[f"{c}_mean"] = grp[c].mean()
            rec[f"{c}_std"] = grp[c].std(ddof=1) if len(grp) > 1 else 0.0
        summary_rows.append(rec)

    # Attach archived non-overlapping ResNet1D18 Source-Only reference for comparison
    if OLD_REF_CSV.exists():
        old = pd.read_csv(OLD_REF_CSV)
        old_src = old[(old["method"] == "Source-Only") & (old["sample"] == "all") & (old["fold"].isin(["c1_to_c2", "c2_to_c1", "balanced"]))]
        for r in old_src.itertuples(index=False):
            summary_rows.append(
                dict(
                    backbone="archived_resnet1d18_no_overlap",
                    fold=r.fold,
                    n_seeds=3,
                    health_mae_mean=r.health_mae,
                    health_mae_std=0.0,
                    degrad_rmse_mean=r.degrad_rmse,
                    degrad_rmse_std=0.0,
                    rmse_mean=r.rmse,
                    rmse_std=0.0,
                    mae_mean=np.nan,
                    mae_std=np.nan,
                    asymmetric_score_mean=np.nan,
                    asymmetric_score_std=np.nan,
                    degrad_over_mean=r.degrad_over,
                    degrad_over_std=0.0,
                    degrad_under_mean=r.degrad_under,
                    degrad_under_std=0.0,
                    over_010_mean=r.over_010,
                    over_010_std=0.0,
                    bias_mean=np.nan,
                    bias_std=np.nan,
                )
            )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / "summary.csv", index=False)

    # Plot comparison figure
    order = ["archived_resnet1d18_no_overlap", "resnet1d18", "drsn1d", "drsn_gru", "drsn_mtcn"]
    labels = ["Archived\nResNet1D18\n(no overlap)", "B0\nResNet1D18\n(Welch)", "B1\nDRSN-1D\n(Welch)", "B2\nDRSN+GRU\n(L=16)", "B3\nDRSN+MTCN\n(L=16)"]
    present = [(o, l) for o, l in zip(order, labels) if o in set(summary["backbone"])]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=180)
    bal_df = summary[summary["fold"] == "balanced"].set_index("backbone")
    xs = np.arange(len(present))
    keys = [p[0] for p in present]
    tick_labels = [p[1] for p in present]
    colors = ["#94a3b8", "#64748b", "#3b82f6", "#0d9488", "#d97706"][:len(present)]

    ax_specs = [
        (axes[0, 0], "degrad_rmse", "Bidirectional Degrad RMSE ↓"),
        (axes[0, 1], "rmse", "Bidirectional Full RMSE ↓"),
        (axes[1, 0], "over_010", "Degrad Over > 0.10 Rate ↓"),
    ]
    for ax, col, title in ax_specs:
        vals = [bal_df.loc[k, f"{col}_mean"] for k in keys]
        errs = [bal_df.loc[k, f"{col}_std"] for k in keys]
        bars = ax.bar(xs, vals, yerr=errs, color=colors, capsize=4, edgecolor="#1e293b", linewidth=0.7)
        ax.set_xticks(xs)
        ax.set_xticklabels(tick_labels, fontsize=8.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        top_y = max(v + e for v, e in zip(vals, errs))
        ax.set_ylim(0, top_y * 1.18)
        for bar, val, err in zip(bars, vals, errs):
            text = f"{val*100:.1f}%" if col == "over_010" else f"{val:.4f}"
            ax.text(bar.get_x() + bar.get_width() / 2, val + err + top_y * 0.02, text, ha="center", va="bottom", fontsize=8)

    # Bottom-right: Sample prediction curves on Bearing1_4 (worst Source-Only overestimation case)
    ax = axes[1, 1]
    f2 = folds_data[2]
    b_demo = "Bearing1_4"
    t_axis = np.arange(1, len(f2["labels"][b_demo]) + 1)
    ax.plot(t_axis, f2["labels"][b_demo].numpy(), color="#0f172a", linewidth=2.0, linestyle="--", label="Piecewise RUL")
    for bb, col_hex in [("resnet1d18", "#64748b"), ("drsn1d", "#3b82f6"), ("drsn_gru", "#0d9488"), ("drsn_mtcn", "#d97706")]:
        if bb not in set(df["backbone"]):
            continue
        seed_preds = []
        for s in (42, 123, 2026):
            npz_path = Path("data/processed/dual_scale/source_eval") / bb / f"c2_to_c1_seed{s}.npz"
            if npz_path.exists():
                seed_preds.append(np.load(npz_path)[b_demo].clip(0, 1))
        if seed_preds:
            ax.plot(t_axis, np.mean(seed_preds, axis=0), color=col_hex, linewidth=1.6, label=bb)
    ax.axvline(f2["fpts"][b_demo], color="#e11d48", linestyle=":", linewidth=1.2, label=f"FPT={f2['fpts'][b_demo]}")
    ax.set_title("Bearing1_4 (c2→c1) Mean Prediction (3 seeds)", fontsize=11, fontweight="bold")
    ax.set_xlabel("File Index")
    ax.set_ylabel("RUL")
    ax.set_ylim(-0.05, 1.08)
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(alpha=0.3)

    fig.suptitle("Architecture 2.0 — Source-Only Backbone Comparison (LOCO C1 ↔ C2)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "comparison.png", dpi=180)
    plt.close(fig)

    # Write concise Traditional Chinese REPORT.md
    lines = [
        "# Architecture 2.0｜四組軸承 Backbone Source-Only 雙向留一工況比較",
        "",
        "本報告在 **XJTU-SY 來源端留一工況驗證（工況 1 ↔ 工況 2，3 seeds: 42 / 123 / 2026）** 上比較四組骨幹，統一使用檔內 50% 重疊 Hann 窗 Welch 對數頻譜 `(2, 1024)` 與平衡採樣，並對時序骨幹啟用跨檔因果滑動視窗 `seq_len = 16`。**工況 3 全程封鎖未參與。**",
        "",
        "## 雙向等權平均（Balanced Bidirectional）",
        "",
        "| Backbone | 健康 MAE ↓ | 退化 RMSE ↓ | 全期 RMSE ↓ | 退化高估 >0.10 ↓ | 退化高估懲罰 ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, _ in present:
        if k not in bal_df.index:
            continue
        r = bal_df.loc[k]
        lines.append(
            f"| `{k}` | {r.health_mae_mean:.6f} ± {r.health_mae_std:.6f} | "
            f"{r.degrad_rmse_mean:.6f} ± {r.degrad_rmse_std:.6f} | "
            f"{r.rmse_mean:.6f} ± {r.rmse_std:.6f} | "
            f"{r.over_010_mean*100:.2f}% | {r.degrad_over_mean:.4f} |"
        )
    lines.extend(["", "## 分方向退化 RMSE 與高估率", "", "| Backbone | c1→c2 健康 MAE | c1→c2 退化 RMSE | c1→c2 全期 RMSE | c2→c1 健康 MAE | c2→c1 退化 RMSE | c2→c1 全期 RMSE |", "|---|---:|---:|---:|---:|---:|---:|"])
    for k, _ in present:
        sub = summary[summary["backbone"] == k].set_index("fold")
        if "c1_to_c2" not in sub.index or "c2_to_c1" not in sub.index:
            continue
        a, b = sub.loc["c1_to_c2"], sub.loc["c2_to_c1"]
        lines.append(
            f"| `{k}` | {a.health_mae_mean:.5f} | {a.degrad_rmse_mean:.5f} | {a.rmse_mean:.5f} | "
            f"{b.health_mae_mean:.5f} | {b.degrad_rmse_mean:.5f} | {b.rmse_mean:.5f} |"
        )
    lines.extend([
        "",
        "## 圖表",
        "",
        "![Backbone 比較圖](comparison.png)",
        "",
        "## 檔案說明",
        "",
        "- `summary.csv`：雙向與分方向 3-seed 平均與樣本標準差（含舊版無重疊 `ResNet1D18` 存檔參考值）。",
        "- `per_bearing.csv`：十顆軸承各自 3-seed 平均。",
        "- `per_seed_bearing.csv`：逐 seed × 逐軸承明細。",
    ])
    (OUT_DIR / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dual_scale_loco.yaml"))
    parser.add_argument("--backbones", nargs="+", default=None)
    parser.add_argument("--folds", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    torch.set_num_threads(int(cfg["train"].get("num_threads", 8)))
    root = Path(cfg["data"]["root"])
    cache_path = Path(cfg["data"]["cache_path"])
    fpt_csv = Path(cfg["data"]["fpt_csv"])
    win_size = int(cfg["data"]["window_size"])
    win_stride = int(cfg["data"]["window_stride"])

    backbones = args.backbones or cfg["backbones"]
    seeds = args.seeds or cfg["train"]["seeds"]
    epochs = args.epochs or int(cfg["train"]["epochs"])

    folds_data = {
        s: load_loco_fold(root, fpt_csv, s, cache_path=cache_path, window_size=win_size, stride=win_stride)
        for s in args.folds
    }

    if args.smoke_test:
        res = train_one_run(backbones[-1], folds_data[args.folds[0]], seeds[0], cfg, epochs=2, smoke_test=True)
        print(f"SMOKE_TEST_DONE backbone={res['backbone']} sec_per_ep={res['sec_per_ep']:.3f} total={res['total_sec']:.3f}s", flush=True)
        return

    all_rows: list[dict] = []
    manifest_rows: list[dict] = []
    for bb in backbones:
        for s_cond in args.folds:
            fold = folds_data[s_cond]
            for seed in seeds:
                ckpt_path = CKPT_ROOT / bb / f"{fold['name']}_seed{seed}_source.pt"
                stats_path = CKPT_ROOT / bb / f"{fold['name']}_seed{seed}_source_stats.pt"
                eval_npz = Path("data/processed/dual_scale/source_eval") / bb / f"{fold['name']}_seed{seed}.npz"
                if args.resume and ckpt_path.exists() and stats_path.exists() and eval_npz.exists():
                    npz = np.load(eval_npz)
                    epoch = int(npz["epoch"])
                    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                    for b in fold["target_bearings"]:
                        pred = torch.from_numpy(npz[b])
                        m = file_metrics(fold["labels"][b], pred)
                        all_rows.append(
                            dict(
                                backbone=bb, fold=fold["name"], seed=seed, epoch=epoch,
                                val_rmse=float(saved["val_rmse"]), bearing=b,
                                fpt=fold["fpts"][b], files=len(fold["labels"][b]), **m,
                            )
                        )
                    print(f"[RESUME] {bb} | {fold['name']} | seed={seed} loaded", flush=True)
                    continue
                res = train_one_run(bb, fold, seed, cfg, epochs=epochs, smoke_test=False)
                all_rows.extend(res["rows"])
                manifest_rows.append(
                    dict(
                        backbone=bb, fold=fold["name"], seed=seed, epoch=res["epoch"],
                        val_rmse=res["val_rmse"], explained_var_ratio=res["explained_var_ratio"],
                        total_sec=round(res["total_sec"], 2),
                        checkpoint_sha256=res["checkpoint_sha256"], stats_sha256=res["stats_sha256"],
                    )
                )
    summarize_and_report(all_rows, folds_data)
    if manifest_rows:
        mpath = OUT_DIR / "manifest.csv"
        pd.DataFrame(manifest_rows).to_csv(mpath, index=False)
    print(f"BENCHMARK_COMPLETE results saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
