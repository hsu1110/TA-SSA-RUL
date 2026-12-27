"""Milestone 3: Clean Dual-Scale TTA & 3-Stage Orthogonal Alignment evaluation on Source LOCO.

Compares 8 clean methods strictly chronologically with per-bearing full reset:
  1. Source-Only
  2. BN-adapt
  3. FR
  4. Original SSA
  5. SSA (fixed BN)
  6. TA-SSA v1 (Soft Gate, pure healthy W2^2)
  7. TA-SSA v2 (Timing Gate)
  8. TA-SSA 3-Stage (Healthy full W2^2 -> Orthogonal V_perp -> Failure Lock)

Condition 3 is strictly untouched.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.dual_scale_xjtu import load_loco_fold
from src.methods.ta_ssa_dual import DualScaleOnlineBaseline, DualScaleTASSA
from src.models.bearing_backbones import build_backbone
from src.utils.rul_robustness import penalties

OUT_DIR = Path("outputs/results/dual_scale/tta_loco")
CKPT_ROOT = Path("outputs/checkpoints/dual_scale")
REPLAY_ROOT = Path("data/processed/dual_scale/replays")

METHODS = (
    "Source-Only",
    "BN-adapt",
    "FR",
    "SSA",
    "SSA (fixed BN)",
    "TA-SSA v1",
    "TA-SSA v2",
    "TA-SSA 3-Stage",
)


def file_metrics(truth: torch.Tensor, pred: np.ndarray) -> dict[str, float]:
    t = truth.detach().cpu().double().numpy()
    p = np.asarray(pred, dtype=np.float64).clip(0.0, 1.0)
    if not np.isfinite(p).all():
        raise FloatingPointError("Nonfinite prediction")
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
        degrad_score=float(total[~healthy].mean()),
        degrad_over=float(pos[~healthy].mean()),
        degrad_under=float(neg[~healthy].mean()),
        over_010=float((de > 0.10).mean()),
        bias=float(de.mean()),
    )


def _check_frozen(model: torch.nn.Module, ref_state: dict, check_buffers: bool = True) -> None:
    cur = model.state_dict()
    for name, p in model.named_parameters():
        if not p.requires_grad and not torch.equal(cur[name], ref_state[name]):
            raise AssertionError(f"Frozen param mutated: {name}")
    if check_buffers:
        for name, _ in model.named_buffers():
            if not torch.equal(cur[name], ref_state[name]):
                raise AssertionError(f"Frozen buffer mutated: {name}")


def replay_bearing(model, stats, snapshots: torch.Tensor, cfg: dict) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    seq_len = int(cfg["data"]["seq_len"])
    tta_cfg = cfg["tta"]
    adapt_bs = int(tta_cfg["adapt_batch_size"])
    base_state = model.state_dict()
    enc_state = model.encoder.state_dict()

    preds: dict[str, np.ndarray] = {}
    traces: dict[str, np.ndarray] = {}

    for method in METHODS:
        fresh = copy.deepcopy(model)
        if method in ("Source-Only", "BN-adapt", "FR", "SSA", "SSA (fixed BN)"):
            adapter = DualScaleOnlineBaseline(method, fresh, stats, seq_len=seq_len, adapt_batch_size=adapt_bs)
            out = []
            for t in range(len(snapshots)):
                p = adapter.adapt_and_predict(snapshots[t])
                out.append(p.item())
            _check_frozen(adapter.model, base_state, check_buffers=(method in ("Source-Only", "SSA (fixed BN)")))
            preds[method] = np.asarray(out, dtype=np.float32)
        else:
            mode = {"TA-SSA v1": "v1", "TA-SSA v2": "v2", "TA-SSA 3-Stage": "three_stage"}[method]
            adapter = DualScaleTASSA(
                fresh,
                stats,
                mode=mode,
                seq_len=seq_len,
                adapt_batch_size=adapt_bs,
                init_files=int(tta_cfg["init_files"]),
                steps_initial=int(tta_cfg["steps_initial"]),
                steps_later=int(tta_cfg["steps_later"]),
                lr=float(tta_cfg["lr"]),
                grad_clip=float(tta_cfg["grad_clip"]),
                bootstrap_samples=int(tta_cfg["bootstrap_samples"]),
                bootstrap_seed=int(tta_cfg["bootstrap_seed"]),
                sigma_floor_ratio=float(tta_cfg["sigma_floor_ratio"]),
                ema_beta=float(tta_cfg["ema_beta"]),
                threshold_c=float(tta_cfg["threshold_c"]),
                warning_c=float(tta_cfg["warning_c"]),
                sigmoid_k=float(tta_cfg["sigmoid_k"]),
                skip_threshold=float(tta_cfg["skip_threshold"]),
                stage1_c=float(tta_cfg["stage1_c"]),
                stage2_c=float(tta_cfg["stage2_c"]),
            )
            out = []
            tr = []
            for t in range(len(snapshots)):
                p, drift, gamma = adapter.adapt_and_predict(snapshots[t])
                out.append(p.item())
                tr.append([
                    adapter.raw_distance,
                    drift,
                    adapter.threshold,
                    adapter.delta1,
                    adapter.delta2,
                    gamma,
                    adapter.gamma_par,
                    adapter.gamma_perp,
                    float(len(adapter.last_steps)),
                    float(sum(s["step_l2"] for s in adapter.last_steps)),
                ])
            _check_frozen(adapter.model, base_state, check_buffers=True)
            _check_frozen(adapter.encoder_frozen, enc_state, check_buffers=True)
            preds[method] = np.asarray(out, dtype=np.float32)
            traces[method] = np.asarray(tr, dtype=np.float32)
        if not np.isfinite(preds[method]).all():
            raise FloatingPointError(f"Nonfinite prediction for {method}")
    return preds, traces


def evaluate_criteria(df_bb: pd.DataFrame, method: str) -> list[dict]:
    """Evaluate CRITERIA.md checks B, C, D, F on balanced and directional LOCO."""
    src = df_bb[df_bb["method"] == "Source-Only"]
    cand = df_bb[df_bb["method"] == method]
    tol = 1e-7
    checks = []

    # B: cross-seed full RMSE < Source-Only and directional health_mae < Source-Only
    b_ok = True
    for fld in ("c1_to_c2", "c2_to_c1"):
        s_fold = src[src["fold"] == fld].groupby("seed")[["rmse", "health_mae"]].mean()
        c_fold = cand[cand["fold"] == fld].groupby("seed")[["rmse", "health_mae"]].mean()
        if not (c_fold["rmse"] < s_fold["rmse"] - tol).all():
            b_ok = False
        if not (c_fold["health_mae"].mean() < s_fold["health_mae"].mean() - tol):
            b_ok = False
    checks.append(dict(criterion="B (Cross-seed RMSE & Health MAE)", passed=b_ok))

    # C: directional degrad_rmse <= Source-Only
    c_ok = True
    c_detail = []
    for fld in ("c1_to_c2", "c2_to_c1"):
        diff = cand[cand["fold"] == fld]["degrad_rmse"].mean() - src[src["fold"] == fld]["degrad_rmse"].mean()
        c_detail.append(f"{fld}:{diff:+.5f}")
        if diff > tol:
            c_ok = False
    checks.append(dict(criterion=f"C (Degrad RMSE <= Src) [{', '.join(c_detail)}]", passed=c_ok))

    # D: directional asymmetric_score, degrad_score, degrad_over <= Source-Only
    d_ok = True
    d_detail = []
    for fld in ("c1_to_c2", "c2_to_c1"):
        for col in ("asymmetric_score", "degrad_score", "degrad_over"):
            diff = cand[cand["fold"] == fld][col].mean() - src[src["fold"] == fld][col].mean()
            if diff > tol:
                d_ok = False
                d_detail.append(f"{fld}.{col}:{diff:+.4f}")
    checks.append(dict(criterion=f"D (Asymmetric & Over <= Src) [{', '.join(d_detail) if d_detail else 'ok'}]", passed=d_ok))

    # F: leave-one-bearing-out rmse < Source-Only on each direction
    f_ok = True
    for fld in ("c1_to_c2", "c2_to_c1"):
        bearings = sorted(src[src["fold"] == fld]["bearing"].unique())
        for b in bearings:
            diff = cand[(cand["fold"] == fld) & (cand["bearing"] != b)]["rmse"].mean() - src[(src["fold"] == fld) & (src["bearing"] != b)]["rmse"].mean()
            if diff >= -tol:
                f_ok = False
    checks.append(dict(criterion="F (Leave-one-bearing-out Full RMSE < Src)", passed=f_ok))
    return checks


def generate_plots(df_all: pd.DataFrame, primary_bb: str, folds_data: dict[int, dict]) -> None:
    df_p = df_all[df_all["backbone"] == primary_bb]
    metric_cols = ["health_mae", "degrad_rmse", "rmse", "over_010"]
    titles = ["Health MAE ↓", "Degrad RMSE ↓", "Full RMSE ↓", "Degrad Over > 0.10 ↓"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), dpi=180)
    x = np.arange(len(METHODS))
    width = 0.36
    c1 = df_p[df_p["fold"] == "c1_to_c2"].groupby(["method", "seed"])[metric_cols].mean().groupby("method").mean()
    c2 = df_p[df_p["fold"] == "c2_to_c1"].groupby(["method", "seed"])[metric_cols].mean().groupby("method").mean()

    for ax, col, title in zip(axes.ravel(), metric_cols, titles):
        v1 = [c1.loc[m, col] for m in METHODS]
        v2 = [c2.loc[m, col] for m in METHODS]
        ax.bar(x - width / 2, v1, width, label="c1→c2", color="#3b82f6", edgecolor="#1e293b", linewidth=0.6)
        ax.bar(x + width / 2, v2, width, label="c2→c1", color="#f59e0b", edgecolor="#1e293b", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(METHODS, rotation=28, ha="right", fontsize=8)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)

    fig.suptitle(f"Dual-Scale TTA Comparison on Primary Backbone: {primary_bb} (LOCO C1 ↔ C2)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "tta_comparison.png", dpi=180)
    plt.close(fig)

    # Stage gates diagnostic plot for two representative bearings (Bearing2_4 short, Bearing1_4 hard overest)
    demos = [(1, "Bearing2_4"), (2, "Bearing1_4")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), dpi=180)
    for row_i, (s_cond, bname) in enumerate(demos):
        fold = folds_data[s_cond]
        npz_path = REPLAY_ROOT / primary_bb / f"{fold['name']}_seed42_{bname}.npz"
        if not npz_path.exists():
            continue
        data = np.load(npz_path)
        t_axis = np.arange(1, len(fold["labels"][bname]) + 1)
        fpt = fold["fpts"][bname]
        tr3 = data["trace__TA-SSA 3-Stage"]  # cols: raw, drift, thr, d1, d2, g, g_par, g_perp, steps, disp

        ax_rul = axes[row_i, 0]
        ax_rul.plot(t_axis, fold["labels"][bname].numpy(), color="#0f172a", lw=2.0, ls="--", label="Piecewise RUL")
        ax_rul.plot(t_axis, data["pred__Source-Only"].clip(0, 1), color="#64748b", lw=1.5, label="Source-Only")
        ax_rul.plot(t_axis, data["pred__TA-SSA v1"].clip(0, 1), color="#2563eb", lw=1.5, label="TA-SSA v1")
        ax_rul.plot(t_axis, data["pred__TA-SSA 3-Stage"].clip(0, 1), color="#d97706", lw=1.8, label="TA-SSA 3-Stage")
        ax_rul.axvline(fpt, color="#e11d48", ls=":", lw=1.2, label=f"FPT={fpt}")
        ax_rul.set_title(f"{bname} ({fold['name']}, seed=42) RUL", fontsize=10.5, fontweight="bold")
        ax_rul.set_ylim(-0.05, 1.08)
        ax_rul.legend(fontsize=7.5)
        ax_rul.grid(alpha=0.3)

        ax_g = axes[row_i, 1]
        ax_g.plot(t_axis, tr3[:, 6], color="#e11d48", lw=1.8, label="gamma_par (along w)")
        ax_g.plot(t_axis, tr3[:, 7], color="#2563eb", lw=1.8, ls="--", label="gamma_perp (orthogonal)")
        ax_g.axvline(fpt, color="#0f172a", ls=":", lw=1.2, label=f"FPT={fpt}")
        ax_g.set_title(f"{bname} 3-Stage Orthogonal Gates", fontsize=10.5, fontweight="bold")
        ax_g.set_ylim(-0.05, 1.08)
        ax_g.legend(fontsize=7.5)
        ax_g.grid(alpha=0.3)

    fig.suptitle(f"3-Stage Orthogonal Alignment Gate Dynamics ({primary_bb}, seed=42)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_DIR / "stage_gates.png", dpi=180)
    plt.close(fig)


def write_reports(df_all: pd.DataFrame, primary_bb: str, evaluated_bbs: list[str]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(OUT_DIR / "per_seed.csv", index=False)
    metric_cols = ["health_mae", "degrad_rmse", "rmse", "mae", "asymmetric_score", "degrad_score", "degrad_over", "degrad_under", "over_010", "bias"]
    per_b = df_all.groupby(["backbone", "fold", "bearing", "method"], as_index=False)[metric_cols].mean()
    per_b.to_csv(OUT_DIR / "per_bearing.csv", index=False)

    seed_fold = df_all.groupby(["backbone", "fold", "method", "seed"], as_index=False)[metric_cols].mean()
    seed_bal = seed_fold.groupby(["backbone", "method", "seed"], as_index=False)[metric_cols].mean()
    seed_bal["fold"] = "balanced"
    seed_all = pd.concat([seed_fold, seed_bal], ignore_index=True)

    sum_rows = []
    for (bb, fld, m), grp in seed_all.groupby(["backbone", "fold", "method"]):
        rec = dict(backbone=bb, fold=fld, method=m)
        for c in metric_cols:
            rec[f"{c}_mean"] = grp[c].mean()
            rec[f"{c}_std"] = grp[c].std(ddof=1) if len(grp) > 1 else 0.0
        sum_rows.append(rec)
    summary = pd.DataFrame(sum_rows)
    summary.to_csv(OUT_DIR / "summary.csv", index=False)

    # Criteria check markdown
    crit_lines = ["# Architecture 2.0 鎖定準則檢核（CRITERIA.md B / C / D / F）", ""]
    for bb in evaluated_bbs:
        crit_lines.append(f"## Backbone: `{bb}`")
        crit_lines.append("")
        df_bb = df_all[df_all["backbone"] == bb]
        for m in ("TA-SSA v1", "TA-SSA v2", "TA-SSA 3-Stage"):
            res = evaluate_criteria(df_bb, m)
            passed_n = sum(r["passed"] for r in res)
            crit_lines.append(f"### {m}（{passed_n}/{len(res)} 通過）")
            for r in res:
                mark = "PASS" if r["passed"] else "FAIL"
                crit_lines.append(f"- [{mark}] {r['criterion']}")
            crit_lines.append("")
    (OUT_DIR / "criteria_check.md").write_text("\n".join(crit_lines) + "\n", encoding="utf-8")

    # Main report markdown
    rep = [
        "# Architecture 2.0｜乾淨版 TA-SSA 與三階段正交對齊（LOCO 工況 1 ↔ 2）",
        "",
        f"本輪**完全不導入 `v3`–`v6.5` 輸出後處理補丁**，在雙尺度重疊架構上以嚴格保序串流（每顆軸承獨立重置）評估 8 組乾淨方法。主力 Backbone：`{primary_bb}`；對照 Backbone：{', '.join(f'`{b}`' for b in evaluated_bbs)}。**工況 3 全程封鎖未參與。**",
        "",
    ]
    for bb in evaluated_bbs:
        rep.extend([
            f"## Backbone: `{bb}`（雙向等權平均，3 seeds）",
            "",
            "| 方法 | 健康 MAE ↓ | 退化 RMSE ↓ | 全期 RMSE ↓ | 退化高估 >0.10 ↓ | 退化高估懲罰 ↓ |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        bal = summary[(summary["backbone"] == bb) & (summary["fold"] == "balanced")].set_index("method")
        for m in METHODS:
            r = bal.loc[m]
            rep.append(
                f"| {m} | {r.health_mae_mean:.6f} ± {r.health_mae_std:.6f} | "
                f"{r.degrad_rmse_mean:.6f} ± {r.degrad_rmse_std:.6f} | "
                f"{r.rmse_mean:.6f} ± {r.rmse_std:.6f} | "
                f"{r.over_010_mean*100:.2f}% | {r.degrad_over_mean:.4f} |"
            )
        rep.extend([
            "",
            f"### `{bb}` 分方向比較",
            "",
            "| 方法 | c1→c2 健康 MAE | c1→c2 退化 RMSE | c1→c2 全期 RMSE | c2→c1 健康 MAE | c2→c1 退化 RMSE | c2→c1 全期 RMSE |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        c1 = summary[(summary["backbone"] == bb) & (summary["fold"] == "c1_to_c2")].set_index("method")
        c2 = summary[(summary["backbone"] == bb) & (summary["fold"] == "c2_to_c1")].set_index("method")
        for m in METHODS:
            a, b = c1.loc[m], c2.loc[m]
            rep.append(
                f"| {m} | {a.health_mae_mean:.5f} | {a.degrad_rmse_mean:.5f} | {a.rmse_mean:.5f} | "
                f"{b.health_mae_mean:.5f} | {b.degrad_rmse_mean:.5f} | {b.rmse_mean:.5f} |"
            )
        rep.append("")
    rep.extend([
        "## 圖表與明細",
        "",
        "![TTA 八法比較](tta_comparison.png)",
        "",
        "![三階段正交門控動態](stage_gates.png)",
        "",
        "- [準則檢核](criteria_check.md) · [摘要 CSV](summary.csv) · [逐顆 CSV](per_bearing.csv) · [逐 seed CSV](per_seed.csv)",
    ])
    (OUT_DIR / "REPORT.md").write_text("\n".join(rep) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dual_scale_loco.yaml"))
    parser.add_argument("--backbones", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    torch.set_num_threads(int(cfg["train"].get("num_threads", 8)))
    root = Path(cfg["data"]["root"])
    cache_path = Path(cfg["data"]["cache_path"])
    fpt_csv = Path(cfg["data"]["fpt_csv"])
    win_size = int(cfg["data"]["window_size"])
    win_stride = int(cfg["data"]["window_stride"])
    seeds = args.seeds or cfg["train"]["seeds"]

    folds_data = {
        s: load_loco_fold(root, fpt_csv, s, cache_path=cache_path, window_size=win_size, stride=win_stride)
        for s in (1, 2)
    }

    rows = []
    for bb in args.backbones:
        rec_dir = REPLAY_ROOT / bb
        rec_dir.mkdir(parents=True, exist_ok=True)
        for s_cond in (1, 2):
            fold = folds_data[s_cond]
            for seed in seeds:
                ckpt_path = CKPT_ROOT / bb / f"{fold['name']}_seed{seed}_source.pt"
                stats_path = CKPT_ROOT / bb / f"{fold['name']}_seed{seed}_source_stats.pt"
                saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                stats = torch.load(stats_path, map_location="cpu", weights_only=True)
                model = build_backbone(bb).eval()
                model.load_state_dict(saved["model_state_dict"])

                for b in fold["target_bearings"]:
                    npz_path = rec_dir / f"{fold['name']}_seed{seed}_{b}.npz"
                    if args.resume and npz_path.exists():
                        data = np.load(npz_path)
                        preds = {m: data[f"pred__{m}"] for m in METHODS}
                        print(f"[RESUME] {bb} | {fold['name']} | seed={seed} | {b}", flush=True)
                    else:
                        preds, traces = replay_bearing(model, stats, fold["snapshots"][b], cfg)
                        save_dict = {f"pred__{m}": v for m, v in preds.items()}
                        save_dict.update({f"trace__{m}": v for m, v in traces.items()})
                        tmp = npz_path.with_suffix(".tmp.npz")
                        np.savez_compressed(tmp, **save_dict)
                        tmp.replace(npz_path)
                        print(f"[DONE] {bb} | {fold['name']} | seed={seed} | {b}", flush=True)
                    for m in METHODS:
                        sc = file_metrics(fold["labels"][b], preds[m])
                        rows.append(
                            dict(backbone=bb, fold=fold["name"], seed=seed, bearing=b, method=m, fpt=fold["fpts"][b], **sc)
                        )

    df_all = pd.DataFrame(rows)
    primary_bb = args.backbones[0]
    write_reports(df_all, primary_bb=primary_bb, evaluated_bbs=args.backbones)
    generate_plots(df_all, primary_bb=primary_bb, folds_data=folds_data)
    print(f"TTA_EVAL_COMPLETE saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
