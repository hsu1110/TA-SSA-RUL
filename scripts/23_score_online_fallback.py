"""Audit online v2 fallback against the offline probe, including switch discontinuity."""
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure

report = import_module("20_report_loco_v31")
from src.utils.metrics import metrics

OUT = report.OUT
FIELDS = report.base.FIELDS


def main():
    offline = pd.read_csv(OUT / "fallback.csv").query("method == 'TA-SSA v2'")
    assert len(offline) == 30
    rows = []
    for row in offline.itertuples():
        name = f"{row.bearing}_{row.seed}.npz"
        with np.load(Path("data/processed/loco_fallback") / name) as live:
            assert live["bearing"].item() == row.bearing and live["seed"].item() == row.seed
            pred, skip = live["pred"], live["switched"]
        with np.load(report.base.OUT / row.fold / "replays" / name) as data:
            baseline, retained = data["predictions"][[0, -1]]
            np.testing.assert_array_equal(pred, np.where(skip[:, None], baseline, retained))
        n, h = len(pred), row.fpt
        truth = ((n - torch.arange(1, n+1)) / (n-h)).clamp_max(1).repeat_interleave(16)
        score = metrics(truth, torch.from_numpy(pred).flatten())
        values = {key: score[key] for key in FIELDS}
        for key in FIELDS:
            np.testing.assert_allclose(score[key], getattr(row, key), rtol=0, atol=1e-7)
            for suffix, ref in [("source", baseline), ("v2", retained)]:
                values[f"delta_{key}_vs_{suffix}"] = score[key] - metrics(truth, torch.from_numpy(ref).flatten())[key]
        if skip.any():
            k = int(np.flatnonzero(skip)[0])
            assert k+1 == row.first_skip and k > 0
            current = pred.clip(0, 1).mean(axis=1)
            kept = retained.clip(0, 1).mean(axis=1)
            values.update(jump=current[k]-current[k-1], retained_jump=kept[k]-kept[k-1],
                          switch_effect=current[k]-kept[k])
        rows.append(dict(fold=row.fold, bearing=row.bearing, seed=row.seed, fpt=h,
                         first_skip=row.first_skip, **values))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "online.csv", index=False)
    per = frame.groupby(["fold", "bearing"])[FIELDS].mean()
    per.to_csv(OUT / "online_per_bearing.csv")
    print(per.round(5).to_string())
    for fold, group in frame.groupby("fold"):
        print(fold, "wins vs source", (group.filter(regex="_vs_source$") < 0).sum().tolist())
        print(group.groupby("seed")[FIELDS].mean().round(5))
        print(group[["jump", "retained_jump", "switch_effect"]].abs().agg(["mean", "max"]).round(5))
        print(group.loc[group.jump.abs().idxmax(), ["bearing","seed","first_skip","fpt","jump","retained_jump"]])
    plot(frame)


def plot(frame):
    refs = pd.read_csv(OUT / "per_seed.csv")
    names = ["Source-Only", "TA-SSA v2", "v31_10", "Fallback"]
    labels = ["Source-Only", "v2", "v3.1 (λ = 10)", "v2 → source"]
    both = pd.concat([refs[refs.method.isin(names)], frame.assign(method="Fallback")])
    fig = Figure(figsize=(11, 4.5), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, (fold, group) in zip(axes, both.groupby("fold"), strict=True):
        scores = group.groupby(["method", "seed"])[FIELDS].mean()
        for i, (method, color) in enumerate(zip(names, ["#646d79", "#bf6626", "#71569b", "#00756c"])):
            x = np.arange(3) + .2*(i-1.5)
            runs = scores.loc[method].to_numpy()
            ax.bar(x, runs.mean(0), .18, color=color, label=labels[i])
            ax.scatter(np.tile(x, (3, 1)), runs, s=16, color="#202a35", edgecolors="white", linewidths=.5)
        ax.set_xticks(range(3), ["Healthy MAE", "Degrad. RMSE", "Full RMSE"])
        ax.set_title("Condition " + fold.replace("c","").replace("_to_", " → "))
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.04, -.12), ncol=4, frameon=False)
    fig.suptitle("Exploratory online fallback   /   Lower is better   •   Dots show seed means")
    fig.savefig(OUT / "fallback.png", dpi=150)


if __name__ == "__main__":
    main()
