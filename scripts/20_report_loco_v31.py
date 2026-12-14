"""Compare initial calibration with delaying the same loss by three files."""
from importlib import import_module

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure

run = import_module("19_replay_loco_v31")
prior = import_module("18_report_loco_v3")
base = prior.base
from src.utils.metrics import metrics

OUT = base.OUT / "v31"
METHODS = ["Source-Only", "TA-SSA v2", "v3_1", "v3_10", "delay_10", "v31_10", "v31_1", "positive_10"]
KEY = base.KEY
FIELDS = prior.FIELDS


def evaluate():
    controls = prior.evaluate()
    controls = controls[controls.method.isin(METHODS)].copy()
    truth_index = pd.read_csv(run.fit.RESULTS / "source_fpt.csv").set_index("bearing")
    rows = []
    for source in (1, 2):
        cfg = run.fit.fold(source)
        fold = cfg["name"]
        folder = base.OUT / fold
        selection = pd.read_csv(folder / "selection.csv")
        assert selection.seed.tolist() == cfg["seeds"]
        for bearing in cfg["target_bearings"]:
            n = run.fit.SOURCE_LENGTHS[bearing]
            fpt = int(truth_index.at[bearing, "fpt"])
            assert n == truth_index.at[bearing, "files"] and 3 < fpt < n
            truth = ((n - torch.arange(1, n+1)) / (n-fpt)).clamp_max(1).repeat_interleave(16)
            for record in selection.itertuples():
                name = f"{bearing}_{record.seed}.npz"
                with np.load(run.CACHE / name) as new, np.load(folder / "replays" / name) as ref:
                    assert new["fold"].item() == fold and new["bearing"].item() == bearing
                    assert new["methods"].tolist() == list(run.VARIANTS)
                    assert new["columns"].tolist() == run.TRACE
                    np.testing.assert_array_equal(new["settings"], list(run.VARIANTS.values()))
                    for k in ("checkpoint_sha256", "stats_sha256", "seed"):
                        assert new[k].item() == getattr(record, k)
                    pred, trace = new["pred"], new["trace"]
                    offsets, margins = new["offsets"], new["margins"]
                    run.check(pred, trace, offsets, margins, ref)
                for i, method in enumerate(run.VARIANTS):
                    t = trace[i]
                    p = torch.from_numpy(pred[i]).flatten()
                    scores = metrics(truth, p)
                    d = p.clamp(0, 1)[16*fpt:]
                    skip = np.flatnonzero(t[:, 4] == 0)
                    rows.append(dict(fold=fold, bearing=bearing, seed=record.seed, method=method, fpt=fpt,
                                     **{k: scores[k] for k in base.FIELDS}, bias=(d-truth[fpt*16:]).mean().item(),
                                     saturation=(d == 1).float().mean().item(), offset=offsets[i], margin=margins[i],
                                     first_skip=int(skip[0]+1) if len(skip) else None, steps=int(t[:, 4].sum()),
                                     step_path=t[:, 5].sum(), degradation_path=t[fpt:, 5].sum(),
                                     upward_sum=t[:, 6].sum(), penalized_files=int((t[:, 6] > 0).sum())))
    fresh = pd.DataFrame(rows)
    # This variant is exactly one of the two observed paths, selected solely
    # by the pre-penalty offset on file 3. No selection by scores or FPT.
    pos = fresh[((fresh.method == "v31_10") & (fresh.offset >= 0)) |
                ((fresh.method == "delay_10") & (fresh.offset < 0))].copy()
    assert len(pos) == 30
    np.testing.assert_allclose(pos.margin, run.v3.MARGIN + pos.offset.clip(lower=0))
    pos["method"] = "positive_10"
    frame = pd.concat([controls, fresh, pos], ignore_index=True)
    assert len(frame) == 30*len(METHODS) and not frame.duplicated(KEY+["method"]).any()
    for short, method in [("source", "Source-Only"), ("v2", "TA-SSA v2"), ("delay", "delay_10"),
                          ("v3", "v3_10")]:
        ref = frame[frame.method == method].set_index(KEY).reindex(pd.MultiIndex.from_frame(frame[KEY]))
        for field in base.FIELDS + ["bias"]:
            frame[f"delta_{field}_vs_{short}"] = frame[field] - ref[field].to_numpy()
    return frame.sort_values(KEY + ["method"])


def report(frame):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "per_seed.csv", index=False)
    cols = FIELDS + ["offset", "margin", "penalized_files"] + [k for k in frame if k.startswith("delta_")]
    per = frame.groupby(["fold", "bearing", "method"])[cols].mean()
    per.to_csv(OUT / "per_bearing.csv")
    seeds = []
    for scope, group in [("all", frame), ("exclude_design", frame[~frame.bearing.isin(run.fit.VALIDATION)])]:
        by_seed = group.groupby(["fold", "method", "seed"])[cols].mean().reset_index()
        seeds.append(by_seed.assign(scope=scope))
    seeds = pd.concat(seeds, ignore_index=True)
    seeds.to_csv(OUT / "fold_per_seed.csv", index=False)
    grouped = seeds.groupby(["scope", "fold", "method"])
    summary = grouped[cols].mean().join(grouped[base.FIELDS].std().add_suffix("_sd"))
    summary.to_csv(OUT / "fold_summary.csv")
    print(summary[FIELDS].round(5).to_string())
    counts = []
    for (fold, variant), part in frame[frame.method.isin([*run.VARIANTS, "positive_10"])].groupby(["fold", "method"]):
        for comparator in ("source", "v2", "v3", "delay"):
            changes = part[[f"delta_{field}_vs_{comparator}" for field in base.FIELDS]]
            assert changes.shape == (15, 3) and changes.notna().all().all()
            for field, col in zip(base.FIELDS, changes):
                counts.append(dict(fold=fold, variant=variant, comparator=comparator, metric=field,
                                   lower=int((changes[col] < 0).sum()), same=int((changes[col] == 0).sum()),
                                   higher=int((changes[col] > 0).sum()), delta=changes[col].mean()))
    pd.DataFrame(counts).to_csv(OUT / "paired_counts.csv", index=False)
    draw(per)


def draw(per):
    fig = Figure(figsize=(13, 7.2), layout="constrained")
    axes = fig.subplots(2, 3)
    colors = ["#677286", "#b95422", "#71569b", "#007c71"]
    methods = ["Source-Only", "TA-SSA v2", "delay_10", "v31_10"]
    labels = ["Source-Only", "v2", "Delay only", "v3.1 calibrated"]
    fig.suptitle("Task A   /   Initial calibration at λ = 10    •    Three-seed means", fontsize=16)
    for i, fold in enumerate(["c1_to_c2", "c2_to_c1"]):
        for j, title in enumerate(["Healthy MAE", "Degradation RMSE", "Full-life RMSE"]):
            ax = axes[i, j]
            values = per.loc[fold][base.FIELDS[j]].unstack()[methods]
            y = np.arange(len(values))
            ax.hlines(y, values.min(axis=1), values.max(axis=1), color="#c1c6cc")
            for k, method in enumerate(methods):
                ax.scatter(values[method], y + (k-1.5)*.115, color=colors[k], marker=["s", "o", "^", "D"][k],
                           label=labels[k], s=38)
            ax.set_yticks(y, [b.replace("Bearing", "") for b in values.index])
            ax.set_ylim(len(y)-.5, -.5)
            ax.set_xlim(left=0)
            if j == 0:
                ax.set_ylabel(f"Condition {i+1} → {2-i}    /    Bearing")
            if i == 0:
                ax.set_title(title + "   ↓", fontsize=13)
            ax.grid(axis="x", alpha=.22)
            ax.spines[["top", "right"]].set_visible(False)
    axes[1, 1].legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=4, frameon=False)
    fig.savefig(OUT / "paired.png", dpi=140)


if __name__ == "__main__":
    report(evaluate())
