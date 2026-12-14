"""Audit v3 against archived streams, then score without feeding labels to adaptation."""
from importlib import import_module

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure

v3 = import_module("17_replay_loco_v3")
base = import_module("14_report_source_loco")
from src.utils.metrics import metrics

OUT = base.OUT / "v3"
MAIN = f"v3_{v3.MAIN}"
FIELDS = base.FIELDS + ["bias", "saturation", "step_path", "degradation_path"]


def evaluate():
    audit = pd.read_csv(base.fit.RESULTS / "source_fpt.csv").set_index("bearing")
    baseline = pd.read_csv(base.OUT / "per_seed.csv").set_index(base.KEY + ["method"])
    rows = []
    for source in (1, 2):
        cfg = base.fit.fold(source)
        fold = cfg["name"]
        folder = base.OUT / fold
        selection = pd.read_csv(folder / "selection.csv")
        assert selection.seed.tolist() == cfg["seeds"]
        for bearing in cfg["target_bearings"]:
            n = base.fit.SOURCE_LENGTHS[bearing]
            fpt = int(audit.at[bearing, "fpt"])
            assert n == audit.at[bearing, "files"] and 3 < fpt < n
            truth = ((n - torch.arange(1, n+1)) / (n-fpt)).clamp_max(1).repeat_interleave(16)
            for record in selection.itertuples():
                filename = f"{bearing}_{record.seed}.npz"
                with np.load(folder / "replays" / filename) as old, np.load(v3.CACHE / filename) as new:
                    for archive in (old, new):
                        for key in ("checkpoint_sha256", "stats_sha256", "seed"):
                            assert archive[key].item() == getattr(record, key)
                        assert archive["bearing"].item() == bearing
                    assert new["fold"].item() == fold and new["margin"].item() == v3.MARGIN
                    assert new["strengths"].tolist() == list(v3.STRENGTHS)
                    assert new["columns"].tolist() == v3.TRACE
                    assert old["methods"].tolist() == base.METHODS
                    assert old["columns"].tolist() == base.run.TRACE
                    assert old["trace_methods"].tolist() == base.METHODS[1:]
                    refs, traces = old["predictions"], old["traces"]
                    pred, events = new["pred"], new["trace"]
                base.audit_gates(traces, refs, fpt)
                assert pred.shape == (len(v3.STRENGTHS), n, 16) and np.isfinite(pred).all()
                assert events.shape == (len(pred), n, len(v3.TRACE))
                for t in events:
                    np.testing.assert_array_equal(t[:, :5], traces[-1, :, :5])
                    assert np.isfinite(t[:, 3:]).all() and (t[:, 5:] >= 0).all()
                    assert (t[t[:, 4] == 0, 5:] == 0).all()
                methods = base.METHODS + [f"v3_{w}" for w in v3.STRENGTHS]
                for method, windows, t in zip(methods, [*refs, *pred], [None, *traces, *events], strict=True):
                    p = torch.from_numpy(windows).flatten()
                    score = metrics(truth, p)
                    if method in base.METHODS:
                        row = baseline.loc[(fold, bearing, record.seed, method)]
                        np.testing.assert_allclose([score[k] for k in base.FIELDS],
                                                   row[base.FIELDS].to_numpy(float), atol=1e-7, rtol=0)
                    d = p.clamp(0, 1)[16*fpt:]
                    timing = {}
                    if t is not None:
                        skip = np.flatnonzero(t[:, 4] == 0)
                        timing = dict(first_skip=int(skip[0]+1) if len(skip) else None,
                                      steps=int(t[:, 4].sum()), step_path=t[:, 5].sum(),
                                      degradation_path=t[fpt:, 5].sum())
                        if method.startswith("v3_"):
                            timing["upward_sum"] = t[:, 6].sum()
                    rows.append(dict(fold=fold, bearing=bearing, seed=record.seed, method=method, fpt=fpt,
                                     **{k: score[k] for k in base.FIELDS}, **timing,
                                     bias=(d-truth[16*fpt:]).mean().item(),
                                     saturation=(d == 1).float().mean().item()))
    frame = pd.DataFrame(rows)
    assert len(frame) == 30 * len(methods) and not frame.duplicated(base.KEY+["method"]).any()
    for short, method in [("v2", "TA-SSA v2"), ("source", "Source-Only")]:
        ref = frame[frame.method == method].set_index(base.KEY)
        paired = ref.reindex(pd.MultiIndex.from_frame(frame[base.KEY]))
        for field in base.FIELDS + ["bias"]:
            frame[f"delta_{field}_vs_{short}"] = frame[field] - paired[field].to_numpy()
    return frame


def report(frame):
    OUT.mkdir(exist_ok=True)
    frame.to_csv(OUT / "per_seed.csv", index=False)
    cols = FIELDS + [k for k in frame if k.startswith("delta_")]
    per = frame.groupby(["fold", "bearing", "method"], sort=False)[cols].mean()
    per.to_csv(OUT / "per_bearing.csv")
    seeds = []
    for scope, part in [("all", frame), ("exclude_design", frame[~frame.bearing.isin(base.fit.VALIDATION)])]:
        seed = part.groupby(["fold", "method", "seed"], sort=False)[cols].mean().reset_index()
        seeds.append(seed.assign(scope=scope))
    seeds = pd.concat(seeds, ignore_index=True)
    seeds.to_csv(OUT / "fold_per_seed.csv", index=False)
    grouped = seeds.groupby(["scope", "fold", "method"], sort=False)
    summary = grouped[cols].mean().join(grouped[base.FIELDS].std().add_suffix("_sd"))
    summary.to_csv(OUT / "fold_summary.csv")
    print(summary[FIELDS].round(5).to_string())
    draw(per)
    tradeoff(summary.loc["all"], seeds[seeds.scope == "all"])


def tradeoff(summary, seeds):
    fig = Figure(figsize=(11, 5), layout="constrained")
    axes = fig.subplots(1, 2)
    methods = ["TA-SSA v2"] + [f"v3_{w}" for w in sorted(v3.STRENGTHS)] + ["Source-Only"]
    colors = ["#be6117", "#5e91b2", "#00766f", "#82529a", "#40434b"]
    for i, (ax, fold) in enumerate(zip(axes, ["c1_to_c2", "c2_to_c1"])):
        group = summary.loc[fold].loc[methods]
        by_seed = seeds[seeds.fold == fold]
        path = group.iloc[:-1]
        ax.plot(path.health_mae, path.degrad_rmse, color="#a1a8b1", lw=1.5)
        for method, color in zip(methods, colors):
            avg = group.loc[method]
            runs = by_seed[by_seed.method == method]
            label = method.replace("TA-SSA ", "").replace("v3_", "λ = ")
            ax.scatter(runs.health_mae, runs.degrad_rmse, s=25, color=color, alpha=.4)
            ax.scatter(avg.health_mae, avg.degrad_rmse, marker="D", s=85, color=color, label=label)
        ax.set_title(f"Condition {i+1} → {2-i}")
        ax.set_xlabel("Healthy MAE   (lower is better)")
        ax.set_ylabel("Degradation RMSE   (lower is better)")
        ax.margins(.10)
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("One-sided penalty    /    diamonds: three-seed mean     •     dots: individual seeds")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.08, -.18), ncol=5, frameon=False)
    fig.savefig(OUT / "tradeoff.png", dpi=150)


def draw(per):
    fig = Figure(figsize=(13, 7.2), layout="constrained")
    axes = fig.subplots(2, 3)
    fig.suptitle("Task A  |  Source-only LOCO development     •     Three-seed means", fontsize=16)
    for i, fold in enumerate(["c1_to_c2", "c2_to_c1"]):
        group = per.loc[fold]
        methods = ["Source-Only", "TA-SSA v2", MAIN]
        labels = ["Source-Only", "v2", f"v3  (λ = {v3.MAIN})"]
        for j, (field, title) in enumerate(zip(["health_mae", "degrad_rmse", "bias"],
                                               ["Healthy MAE", "Degradation RMSE", "Degradation bias"])):
            ax = axes[i, j]
            table = group[field].unstack()[methods]
            y = np.arange(len(table))
            ax.hlines(y, table.min(axis=1), table.max(axis=1), color="#c1c6cc", linewidth=2)
            for k, (method, color, marker) in enumerate(zip(methods, ["#70777f", "#ce7421", "#007c75"],
                                                         ["s", "o", "D"])):
                ax.scatter(table[method], y+(k-1)*.115, color=color, marker=marker, label=labels[k], s=40)
            ax.set_yticks(y, [b.replace("Bearing", "") for b in table.index])
            ax.set_ylim(len(table)-.5, -.5)
            if j == 0:
                ax.set_ylabel(f"Condition {i+1} → {2-i}     /     Bearing")
            if j == 2:
                ax.axvline(0, color="#555555", ls="--", lw=1)
            else:
                ax.set_xlim(left=0)
            if i == 0:
                ax.set_title(title, fontsize=13)
            ax.grid(axis="x", alpha=.2)
            ax.spines[["right", "top"]].set_visible(False)
    axes[1, 1].legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3, frameon=False)
    axes[1, 2].set_xlabel("Positive bias = overprediction")
    fig.savefig(OUT / "paired.png", dpi=165)


if __name__ == "__main__":
    report(evaluate())
