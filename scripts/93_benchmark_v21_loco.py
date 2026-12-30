"""Wave 1 (arch-v2.1): Stochastic Welch + Causal Delta4 Source-Only LOCO benchmark.

Features vs scripts/90_benchmark_backbones_loco.py:
  - Lazy per-batch Stochastic Welch sub-window sampling (k=12) + narrowband SpecAugment
    (ZERO global amplitude scaling).
  - Strictly causal 4-channel (S_t, ΔS_t) with fixed M_0=10 initial baseline vs 2-channel welch2.
  - Checkpoints isolated under outputs/checkpoints/dual_scale_v21/{input_mode}/{backbone}/.
  - Robust 3-epoch moving-average model selection with min_select_epoch=5 & weight_decay=1e-3.
  - Saves 128-dim equal-bearing unweighted snapshot_encoder PCA stats for temporal backbones.
  - Condition 3 (Bearing3_*) is strictly untouched.
"""

from __future__ import annotations

import argparse
from collections import deque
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
from src.datasets.dual_scale_xjtu import load_loco_fold_v21, sample_stochastic_batch
from src.methods.source_stats import source_statistics
from src.methods.ta_ssa_dual import append_snapshot_stats
from src.models.bearing_backbones import build_backbone
from src.utils.device import seed_everything
from src.utils.rul_robustness import penalties

CKPT_ROOT = Path("outputs/checkpoints/dual_scale_v21")
EVAL_ROOT = Path("data/processed/dual_scale_v21/source_eval")
DEFAULT_OUT = Path("outputs/results/dual_scale_v21/backbone_comparison")
OLD_REF_CSV = Path("outputs/results/task_a/source_loco/error_budget/summary.csv")
V20_REF_CSV = Path("outputs/results/dual_scale/backbone_comparison/summary.csv")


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


def build_balanced_pools(fold: dict) -> list[tuple[str, np.ndarray]]:
    pools: list[tuple[str, np.ndarray]] = []
    for name in fold["train_bearings"]:
        fpt = fold["fpts"][name]
        n = len(fold["labels"][name])
        pools.append((name, np.arange(0, fpt)))
        pools.append((name, np.arange(fpt, n)))
    return pools


def train_one_run(
    backbone_name: str,
    fold: dict,
    seed: int,
    cfg: dict,
    epochs: int,
    input_mode: str,
    smoke_test: bool = False,
) -> dict:
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    data_cfg = cfg["data"]
    tr_cfg = cfg["train"]

    seq_len = int(data_cfg["seq_len"])
    stochastic_k = int(data_cfg["stochastic_k"])
    spec_prob = float(data_cfg["spec_aug_prob"])
    spec_min_w = int(data_cfg["spec_aug_min_width"])
    spec_max_w = int(data_cfg["spec_aug_max_width"])

    batch_size = int(tr_cfg["batch_size"])
    half_n = int(tr_cfg["samples_per_bearing_per_epoch"]) // 2
    min_select_epoch = int(tr_cfg["min_select_epoch"])
    ma_window = int(tr_cfg["ma_window"])

    in_channels = int(fold["in_channels"])
    model = build_backbone(backbone_name, in_channels=in_channels)
    is_temporal = model.is_temporal
    pools = build_balanced_pools(fold)

    optim = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg["lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max(epochs, 1))

    ckpt_dir = CKPT_ROOT / input_mode / backbone_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{fold['name']}_seed{seed}_source.pt"
    stats_path = ckpt_dir / f"{fold['name']}_seed{seed}_source_stats.pt"

    val_name = fold["val_bearings"][0]
    val_snaps = fold["snapshots"][val_name]
    val_y = fold["labels"][val_name]

    val_hist: deque[float] = deque(maxlen=ma_window)
    best_ma = float("inf")
    best_val_single = float("inf")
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
            bx, by = sample_stochastic_batch(
                batch_items,
                subwindows=fold["subwindows"],
                baselines=fold["baselines"],
                labels=fold["labels"],
                norm_mean=fold["norm_mean"],
                norm_std=fold["norm_std"],
                seq_len=seq_len,
                is_temporal=is_temporal,
                input_mode=input_mode,
                stochastic_k=stochastic_k,
                spec_aug_prob=spec_prob,
                spec_aug_min_width=spec_min_w,
                spec_aug_max_width=spec_max_w,
                rng=rng,
            )
            optim.zero_grad(set_to_none=True)
            pred = model(bx).flatten()
            loss = torch.nn.functional.mse_loss(pred, by)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss: {input_mode}/{backbone_name} {fold['name']} seed={seed} ep={epoch}")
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
            raise FloatingPointError(f"Nonfinite val_rmse: {input_mode}/{backbone_name} {fold['name']} seed={seed} ep={epoch}")
        val_hist.append(val_rmse)

        # Save epoch e whenever e >= min_select_epoch and 3-epoch MA hits a new minimum
        if epoch >= min_select_epoch and len(val_hist) == ma_window:
            ma_val = float(sum(val_hist) / ma_window)
            if ma_val < best_ma:
                best_ma = ma_val
                best_val_single = val_rmse
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epochs < min_select_epoch and val_rmse < best_ma:
            # Smoke-test fallback only when epochs < min_select_epoch
            best_ma = val_rmse
            best_val_single = val_rmse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        ep_sec = time.perf_counter() - ep_t0
        if smoke_test or epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            ma_str = f"{sum(val_hist)/len(val_hist):.5f}" if len(val_hist) == ma_window else "n/a"
            print(
                f"[{input_mode} | {backbone_name} | {fold['name']} | seed={seed}] "
                f"ep {epoch:02d}/{epochs} loss={loss_sum / len(chosen):.5f} "
                f"val={val_rmse:.5f} ma3={ma_str} best_ma={best_ma:.5f}@{best_epoch} ({ep_sec:.2f}s/ep)",
                flush=True,
            )

    total_sec = time.perf_counter() - t_start
    if smoke_test:
        return dict(
            input_mode=input_mode,
            backbone=backbone_name,
            fold=fold["name"],
            seed=seed,
            epochs=epochs,
            total_sec=total_sec,
            sec_per_ep=total_sec / epochs,
            val_rmse=best_val_single,
        )

    assert best_state is not None
    assert best_epoch >= min_select_epoch, f"Selected epoch {best_epoch} < min_select_epoch {min_select_epoch}"
    model.load_state_dict(best_state)
    model.eval()

    saved = dict(
        version="arch-v2.1",
        input_mode=input_mode,
        in_channels=in_channels,
        init_baseline_files=int(fold["init_baseline_files"]),
        backbone=backbone_name,
        fold=fold["name"],
        source_cond=fold["source_cond"],
        seed=seed,
        epoch=best_epoch,
        val_rmse=best_val_single,
        val_ma_rmse=best_ma,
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

    # Equal-bearing CPU float64 PCA stats strictly on the 4 training bearings
    with torch.inference_mode():
        features = [model.encode_trajectory(fold["snapshots"][b], seq_len=seq_len) for b in fold["train_bearings"]]
        healthy_counts = [int(fold["fpts"][b]) for b in fold["train_bearings"]]
    stats = source_statistics(features, healthy_counts, model.head, k=int(cfg["subspace"]["pca_k"]))

    snap_evr = np.nan
    if model.is_temporal and hasattr(model.encoder, "snapshot_encoder"):
        with torch.inference_mode():
            snap_features = [
                model.encoder.snapshot_encoder.forward_snapshots(fold["snapshots"][b])
                for b in fold["train_bearings"]
            ]
        stats = append_snapshot_stats(
            stats,
            snap_features,
            healthy_counts,
            snap_k=int(cfg["subspace"].get("snap_pca_k", 16)),
        )
        snap_evr = stats["snap_explained_var_ratio"]

    stats.update(
        version="arch-v2.1",
        input_mode=input_mode,
        in_channels=in_channels,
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

    # Evaluate Source-Only on the 5 target bearings of the opposite condition (full 31-window mean)
    rows = []
    preds_store = {}
    with torch.inference_mode():
        for b in fold["target_bearings"]:
            feats = model.encode_trajectory(fold["snapshots"][b], seq_len=seq_len)
            pred = model.predict_from_features(feats).flatten()
            m = file_metrics(fold["labels"][b], pred)
            rows.append(
                dict(
                    input_mode=input_mode,
                    backbone=backbone_name,
                    fold=fold["name"],
                    seed=seed,
                    epoch=best_epoch,
                    val_rmse=best_val_single,
                    val_ma_rmse=best_ma,
                    bearing=b,
                    fpt=fold["fpts"][b],
                    files=len(fold["labels"][b]),
                    **m,
                )
            )
            preds_store[b] = pred.cpu().numpy()

    rec_dir = EVAL_ROOT / input_mode / backbone_name
    rec_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        rec_dir / f"{fold['name']}_seed{seed}.npz",
        **preds_store,
        checkpoint_sha256=ckpt_sha,
        stats_sha256=stats_sha,
        epoch=best_epoch,
    )
    return dict(
        input_mode=input_mode,
        backbone=backbone_name,
        fold=fold["name"],
        seed=seed,
        epoch=best_epoch,
        val_rmse=best_val_single,
        val_ma_rmse=best_ma,
        total_sec=total_sec,
        explained_var_ratio=stats["explained_var_ratio"],
        snap_explained_var_ratio=snap_evr,
        checkpoint_sha256=ckpt_sha,
        stats_sha256=stats_sha,
        rows=rows,
    )


def summarize_and_report(
    all_rows: list[dict],
    folds_by_mode: dict[str, dict[int, dict]],
    out_dir: Path,
    title_text: str,
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_rows)
    df["model_key"] = df["input_mode"] + "/" + df["backbone"]
    df.to_csv(out_dir / "per_seed_bearing.csv", index=False)

    metric_cols = [
        "health_mae",
        "degrad_rmse",
        "rmse",
        "mae",
        "asymmetric_score",
        "degrad_over",
        "degrad_under",
        "over_010",
        "bias",
    ]
    per_bearing = df.groupby(["model_key", "input_mode", "backbone", "fold", "bearing"], as_index=False)[metric_cols].mean()
    per_bearing.to_csv(out_dir / "per_bearing.csv", index=False)

    seed_fold = df.groupby(["model_key", "input_mode", "backbone", "fold", "seed"], as_index=False)[metric_cols].mean()
    seed_bal = seed_fold.groupby(["model_key", "input_mode", "backbone", "seed"], as_index=False)[metric_cols].mean()
    seed_bal["fold"] = "balanced"
    seed_all = pd.concat([seed_fold, seed_bal], ignore_index=True)

    summary_rows = []
    for (mk, im, bb, fld), grp in seed_all.groupby(["model_key", "input_mode", "backbone", "fold"]):
        rec = dict(model_key=mk, input_mode=im, backbone=bb, fold=fld, n_seeds=len(grp))
        for c in metric_cols:
            rec[f"{c}_mean"] = grp[c].mean()
            rec[f"{c}_std"] = grp[c].std(ddof=1) if len(grp) > 1 else 0.0
        summary_rows.append(rec)

    if OLD_REF_CSV.exists():
        old = pd.read_csv(OLD_REF_CSV)
        old_src = old[(old["method"] == "Source-Only") & (old["sample"] == "all") & (old["fold"].isin(["c1_to_c2", "c2_to_c1", "balanced"]))]
        for r in old_src.itertuples(index=False):
            summary_rows.append(
                dict(
                    model_key="ref_archived_no_overlap/resnet1d18",
                    input_mode="archived_no_overlap",
                    backbone="resnet1d18",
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
    if V20_REF_CSV.exists():
        v20 = pd.read_csv(V20_REF_CSV)
        v20_r = v20[(v20["backbone"].isin(["resnet1d18", "drsn_gru", "drsn_mtcn"])) & (v20["fold"].isin(["c1_to_c2", "c2_to_c1", "balanced"]))]
        for r in v20_r.itertuples(index=False):
            summary_rows.append(
                dict(
                    model_key=f"ref_v20_welch/{r.backbone}",
                    input_mode="v20_welch_fixed31",
                    backbone=r.backbone,
                    fold=r.fold,
                    n_seeds=int(r.n_seeds),
                    health_mae_mean=r.health_mae_mean,
                    health_mae_std=r.health_mae_std,
                    degrad_rmse_mean=r.degrad_rmse_mean,
                    degrad_rmse_std=r.degrad_rmse_std,
                    rmse_mean=r.rmse_mean,
                    rmse_std=r.rmse_std,
                    mae_mean=r.mae_mean,
                    mae_std=r.mae_std,
                    asymmetric_score_mean=r.asymmetric_score_mean,
                    asymmetric_score_std=r.asymmetric_score_std,
                    degrad_over_mean=r.degrad_over_mean,
                    degrad_over_std=r.degrad_over_std,
                    degrad_under_mean=r.degrad_under_mean,
                    degrad_under_std=r.degrad_under_std,
                    over_010_mean=r.over_010_mean,
                    over_010_std=r.over_010_std,
                    bias_mean=r.bias_mean,
                    bias_std=r.bias_std,
                )
            )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "summary.csv", index=False)

    # Plot comparison
    present_keys = sorted(df["model_key"].unique())
    bal_df = summary[summary["fold"] == "balanced"].set_index("model_key")
    plot_keys = [k for k in ["ref_archived_no_overlap/resnet1d18", "ref_v20_welch/resnet1d18"] if k in bal_df.index] + present_keys

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=180)
    xs = np.arange(len(plot_keys))
    palette = ["#94a3b8", "#64748b", "#2563eb", "#0d9488", "#d97706", "#7c3aed", "#dc2626", "#059669"]
    colors = [palette[i % len(palette)] for i in range(len(plot_keys))]
    tick_labels = [k.replace("/", "\n").replace("ref_archived_no_overlap", "ref_old").replace("ref_v20_welch", "ref_v2.0") for k in plot_keys]

    for ax, col, title in [
        (axes[0, 0], "degrad_rmse", "Bidirectional Degrad RMSE ↓"),
        (axes[0, 1], "rmse", "Bidirectional Full RMSE ↓"),
        (axes[1, 0], "over_010", "Degrad Over > 0.10 Rate ↓"),
    ]:
        vals = [bal_df.loc[k, f"{col}_mean"] for k in plot_keys]
        errs = [bal_df.loc[k, f"{col}_std"] for k in plot_keys]
        bars = ax.bar(xs, vals, yerr=errs, color=colors, capsize=4, edgecolor="#1e293b", linewidth=0.7)
        ax.set_xticks(xs)
        ax.set_xticklabels(tick_labels, fontsize=7.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        top_y = max(v + e for v, e in zip(vals, errs))
        ax.set_ylim(0, top_y * 1.20)
        for bar, val, err in zip(bars, vals, errs):
            text = f"{val*100:.1f}%" if col == "over_010" else f"{val:.4f}"
            ax.text(bar.get_x() + bar.get_width() / 2, val + err + top_y * 0.02, text, ha="center", va="bottom", fontsize=7.5)

    # Bearing1_4 saturation check
    ax = axes[1, 1]
    any_mode = next(iter(folds_by_mode))
    if 2 in folds_by_mode[any_mode]:
        f2 = folds_by_mode[any_mode][2]
        b_demo = "Bearing1_4"
        t_axis = np.arange(1, len(f2["labels"][b_demo]) + 1)
        ax.plot(t_axis, f2["labels"][b_demo].numpy(), color="#0f172a", lw=2.0, ls="--", label="Piecewise RUL")
        for i, mk in enumerate(present_keys):
            im, bb = mk.split("/")
            seed_preds = []
            for s in sorted(df["seed"].unique()):
                npz_p = EVAL_ROOT / im / bb / f"c2_to_c1_seed{s}.npz"
                if npz_p.exists():
                    seed_preds.append(np.load(npz_p)[b_demo].clip(0, 1))
            if seed_preds:
                ax.plot(t_axis, np.mean(seed_preds, axis=0), color=palette[(i + 2) % len(palette)], lw=1.6, label=mk)
        ax.axvline(f2["fpts"][b_demo], color="#e11d48", ls=":", lw=1.2, label=f"FPT={f2['fpts'][b_demo]}")
        ax.set_title("Bearing1_4 (c2→c1) Mean Prediction", fontsize=11, fontweight="bold")
        ax.set_xlabel("File Index")
        ax.set_ylabel("RUL")
        ax.set_ylim(-0.05, 1.08)
        ax.legend(fontsize=7.2, loc="lower left")
        ax.grid(alpha=0.3)

    fig.suptitle(title_text, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "comparison.png", dpi=180)
    plt.close(fig)

    # Write Traditional Chinese REPORT.md
    ep_stats = df.groupby("model_key")["epoch"].agg(["min", "median", "max"])
    b14 = per_bearing[per_bearing["bearing"] == "Bearing1_4"].set_index("model_key")
    lines = [
        f"# {title_text}",
        "",
        "本報告在 XJTU-SY 來源端留一工況驗證（工況 1 ↔ 工況 2，3 seeds: 42 / 123 / 2026）上評估 `arch-v2.1` 前處理與骨幹表現。**工況 3 全程封鎖未參與。**",
        "",
        "## 雙向等權平均（Balanced Bidirectional）",
        "",
        "| 模型鍵 | 健康 MAE ↓ | 退化 RMSE ↓ | 全期 RMSE ↓ | 退化高估 >0.10 ↓ | 退化高估懲罰 ↓ | 選模 epoch (min/med/max) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for k in plot_keys:
        if k not in bal_df.index:
            continue
        r = bal_df.loc[k]
        ep_txt = f"{int(ep_stats.loc[k, 'min'])}/{ep_stats.loc[k, 'median']:.1f}/{int(ep_stats.loc[k, 'max'])}" if k in ep_stats.index else "參考"
        lines.append(
            f"| `{k}` | {r.health_mae_mean:.6f} ± {r.health_mae_std:.6f} | "
            f"{r.degrad_rmse_mean:.6f} ± {r.degrad_rmse_std:.6f} | "
            f"{r.rmse_mean:.6f} ± {r.rmse_std:.6f} | "
            f"{r.over_010_mean*100:.2f}% | {r.degrad_over_mean:.4f} | {ep_txt} |"
        )
    lines.extend([
        "",
        "## 分方向與 `Bearing1_4` 診斷",
        "",
        "| 模型鍵 | c1→c2 退化 RMSE | c1→c2 全期 RMSE | c2→c1 退化 RMSE | c2→c1 全期 RMSE | `Bearing1_4` 退化高估懲罰 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for k in plot_keys:
        sub = summary[summary["model_key"] == k].set_index("fold")
        if "c1_to_c2" not in sub.index or "c2_to_c1" not in sub.index:
            continue
        a, b = sub.loc["c1_to_c2"], sub.loc["c2_to_c1"]
        b14_txt = f"{b14.loc[k, 'degrad_over']:.2f}" if k in b14.index else "參考"
        lines.append(
            f"| `{k}` | {a.degrad_rmse_mean:.5f} | {a.rmse_mean:.5f} | "
            f"{b.degrad_rmse_mean:.5f} | {b.rmse_mean:.5f} | {b14_txt} |"
        )
    lines.extend([
        "",
        "## 圖表",
        "",
        "![比較圖](comparison.png)",
    ])
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dual_scale_v21.yaml"))
    parser.add_argument("--input-mode", nargs="+", choices=["welch2", "delta4"], default=None)
    parser.add_argument("--backbones", nargs="+", default=None)
    parser.add_argument("--folds", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    torch.set_num_threads(int(cfg["train"].get("num_threads", 8)))

    data_cfg = cfg["data"]
    root = Path(data_cfg["root"])
    cache_path = Path(data_cfg["cache_path"])
    subwin_cache_path = Path(data_cfg["subwin_cache_path"])
    fpt_csv = Path(data_cfg["fpt_csv"])
    win_size = int(data_cfg["window_size"])
    win_stride = int(data_cfg["window_stride"])
    m0 = int(data_cfg["init_baseline_files"])

    input_modes = args.input_mode or [str(data_cfg["input_mode"])]
    backbones = args.backbones or list(cfg["backbones"])
    seeds = args.seeds or list(cfg["train"]["seeds"])
    epochs = args.epochs or int(cfg["train"]["epochs"])

    folds_by_mode: dict[str, dict[int, dict]] = {}
    for im in input_modes:
        folds_by_mode[im] = {
            s: load_loco_fold_v21(
                root,
                fpt_csv,
                s,
                cache_path=cache_path,
                subwin_cache_path=subwin_cache_path,
                window_size=win_size,
                stride=win_stride,
                init_baseline_files=m0,
                input_mode=im,
            )
            for s in args.folds
        }

    if args.smoke_test:
        im = input_modes[0]
        res = train_one_run(backbones[-1], folds_by_mode[im][args.folds[0]], seeds[0], cfg, epochs=2, input_mode=im, smoke_test=True)
        print(
            f"SMOKE_TEST_DONE input_mode={im} backbone={res['backbone']} "
            f"sec_per_ep={res['sec_per_ep']:.3f} total={res['total_sec']:.3f}s",
            flush=True,
        )
        return

    all_rows: list[dict] = []
    manifest_rows: list[dict] = []
    for im in input_modes:
        for bb in backbones:
            for s_cond in args.folds:
                fold = folds_by_mode[im][s_cond]
                for seed in seeds:
                    ckpt_path = CKPT_ROOT / im / bb / f"{fold['name']}_seed{seed}_source.pt"
                    stats_path = CKPT_ROOT / im / bb / f"{fold['name']}_seed{seed}_source_stats.pt"
                    eval_npz = EVAL_ROOT / im / bb / f"{fold['name']}_seed{seed}.npz"
                    if args.resume and ckpt_path.exists() and stats_path.exists() and eval_npz.exists():
                        npz = np.load(eval_npz)
                        epoch = int(npz["epoch"])
                        saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                        for b in fold["target_bearings"]:
                            pred = torch.from_numpy(npz[b])
                            m = file_metrics(fold["labels"][b], pred)
                            all_rows.append(
                                dict(
                                    input_mode=im,
                                    backbone=bb,
                                    fold=fold["name"],
                                    seed=seed,
                                    epoch=epoch,
                                    val_rmse=float(saved["val_rmse"]),
                                    val_ma_rmse=float(saved.get("val_ma_rmse", saved["val_rmse"])),
                                    bearing=b,
                                    fpt=fold["fpts"][b],
                                    files=len(fold["labels"][b]),
                                    **m,
                                )
                            )
                        print(f"[RESUME] {im}/{bb} | {fold['name']} | seed={seed} loaded (ep={epoch})", flush=True)
                        continue
                    res = train_one_run(bb, fold, seed, cfg, epochs=epochs, input_mode=im, smoke_test=False)
                    all_rows.extend(res["rows"])
                    manifest_rows.append(
                        dict(
                            input_mode=im,
                            backbone=bb,
                            fold=fold["name"],
                            seed=seed,
                            epoch=res["epoch"],
                            val_rmse=res["val_rmse"],
                            val_ma_rmse=res["val_ma_rmse"],
                            explained_var_ratio=res["explained_var_ratio"],
                            snap_explained_var_ratio=res["snap_explained_var_ratio"],
                            total_sec=round(res["total_sec"], 2),
                            checkpoint_sha256=res["checkpoint_sha256"],
                            stats_sha256=res["stats_sha256"],
                        )
                    )

    title = (
        "arch-v2.1 Step 1 — Stochastic Welch: welch2 vs delta4 Input Ablation"
        if len(input_modes) > 1
        else f"arch-v2.1 — Source-Only Backbone Comparison ({input_modes[0]}, LOCO C1 ↔ C2)"
    )
    summarize_and_report(all_rows, folds_by_mode, out_dir=args.out_dir, title_text=title)
    if manifest_rows:
        mpath = args.out_dir / "manifest.csv"
        if args.resume and mpath.exists():
            prev = pd.read_csv(mpath)
            cur = pd.DataFrame(manifest_rows)
            pd.concat([prev, cur], ignore_index=True).drop_duplicates(
                subset=["input_mode", "backbone", "fold", "seed"], keep="last"
            ).to_csv(mpath, index=False)
        else:
            pd.DataFrame(manifest_rows).to_csv(mpath, index=False)
    print(f"BENCHMARK_V21_COMPLETE results saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
