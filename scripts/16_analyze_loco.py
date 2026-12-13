"""Score matched LOCO interventions and decompose degradation error and PCA shifts."""
from importlib import import_module

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

probe = import_module("15_probe_loco")
OUT = probe.OUT
KEYS = ["fold", "bearing", "seed"]
PROBES = ["source", "after3", "capped", "v2", "ten", "pc_restore"]


def scores(pred, truth, fpt):
    clipped = np.clip(pred, 0, 1)
    e = clipped - truth
    d = e[fpt:]
    return dict(health_mae=np.abs(e[:fpt]).mean(), degrad_rmse=np.sqrt(np.mean(d**2)),
                rmse=np.sqrt(np.mean(e**2)), bias=d.mean(), centered_mse=d.var(),
                saturation=(clipped[fpt:] == 1).mean())


def norm(delta, weights):
    return np.sqrt((weights * delta**2).sum(axis=-1))


def features(pc, anchor, within, weights, fpt):
    h = pc[:fpt].reshape(-1, len(weights))
    d = pc[fpt:].reshape(-1, len(weights))
    result = dict(separation=norm(d.mean(0)-h.mean(0), weights))
    for label, phase in [("h", h), ("d", d)]:
        mean, std = phase.mean(0), np.sqrt(phase.var(0)+1e-6)
        result[label+"_to_anchor"] = norm(mean-anchor, weights)
        result[label+"_w2"] = np.sqrt(np.sum(weights*((mean-anchor)**2+(std-within)**2)))
    return result


def calibration(data, m, fpt):
    center, bootstrap, scale, threshold, file_sd = data[f"calib{m}"]
    trace = data[f"trace{m}"]
    z = (trace[:,0]-center)/scale
    assert np.isnan(z[:m]).all() and np.isfinite(z[m:]).all()
    np.testing.assert_allclose(center+4.5*scale, threshold)
    spike = z >= 4.5
    persistent = pd.Series(z >= 3).rolling(3).sum().eq(3).to_numpy()
    np.testing.assert_array_equal(trace[:,3] == 0, np.maximum.accumulate(spike | persistent))
    stops = np.flatnonzero(trace[:,3] == 0)
    stop = stops[0]+1 if len(stops) else None
    reason = "never" if stop is None else ("spike" if spike[stop-1] else "sustained")
    # Compare both calibrations on the same post-initialization healthy files.
    healthy = z[10:fpt]
    # Common start at file 11 isolates reference location from scale and warm-up.
    # For a 3-file reference, reuse its original raw distances after file 10.
    same_start = trace[10:,0] - center
    swaps = {}
    for length in (3, 10):
        alternate = same_start / data[f"calib{length}"][2]
        hits = (alternate >= 4.5) | pd.Series(alternate >= 3).rolling(3).sum().eq(3).to_numpy()
        first = np.flatnonzero(hits)
        swaps[f"from11_scale{length}"] = int(first[0]+11) if len(first) else np.nan
    return dict(files=m, center=center, bootstrap=bootstrap, scale=scale, ratio=scale/center,
                floor_active=bootstrap < .1*center, initial_file_sd=file_sd, threshold=threshold,
                healthy_z_max=healthy.max(), healthy_z_sd=healthy.std(), healthy_z_mean=healthy.mean(),
                first_skip=stop, offset=stop-fpt if stop else np.nan, early=stop is not None and stop < fpt,
                reason=reason, degradation_steps=trace[fpt:,3].sum(), **swaps)


def analyze(saved, key):
    fpt = int(saved["fpt"])
    src, v2 = saved["source"].astype(float), saved["v2"].astype(float)
    n = len(src)
    truth = np.minimum(1, (n-np.arange(1,n+1))/(n-fpt))[:,None]
    pc0, pc1 = saved["source_pc"].astype(float), saved["v2_pc"].astype(float)
    projected = (pc1-pc0) @ saved["readout"].astype(float)
    # Swap back only the readout contribution from the 32 aligned PCs.
    predictions = {m:saved[m].astype(float) for m in PROBES[:-1]}
    predictions["pc_restore"] = v2 - projected
    errors = {method:scores(pred, truth, fpt) for method, pred in predictions.items()}
    score_rows = []
    for method, row in errors.items():
        score_rows.append(dict(**key, method=method, **row, delta_vs_source=row["degrad_rmse"]-errors["source"]["degrad_rmse"],
                               delta_vs_v2=row["degrad_rmse"]-errors["v2"]["degrad_rmse"]))
    calib = [dict(**key, fpt=fpt, **calibration(saved, m, fpt)) for m in (3,10)]
    info = dict(**key, fpt=fpt, n=n, stop=calib[0]["first_skip"], early=calib[0]["early"])
    for label, pc in (("source",pc0), ("v2",pc1)):
        summary = features(pc, saved["anchor"], saved["within"], saved["weights"], fpt)
        info.update({label+"_"+k:v for k,v in summary.items()})
    lift = v2.clip(0,1) - src.clip(0,1)
    raw = v2 - src
    source_e = src.clip(0,1)-truth
    change = lift[fpt:]
    info.update(lift=change.mean(), upward_fraction=(change>0).mean(),
                raw_shift=raw[fpt:].mean(), pc_shift=projected[fpt:].mean(),
                residual_shift=(raw-projected)[fpt:].mean(),
                cross_term=2*(source_e[fpt:]*change).mean(), shift_squared=(change**2).mean(),
                delta_bias_squared=errors["v2"]["bias"]**2-errors["source"]["bias"]**2,
                delta_centered_mse=errors["v2"]["centered_mse"]-errors["source"]["centered_mse"],
                delta_mse=errors["v2"]["degrad_rmse"]**2-errors["source"]["degrad_rmse"]**2)
    np.testing.assert_allclose(info["cross_term"]+info["shift_squared"], info["delta_mse"], atol=1e-10)
    np.testing.assert_allclose(info["delta_bias_squared"]+info["delta_centered_mse"],info["delta_mse"],atol=1e-10)
    return score_rows, calib, info


def collect():
    score_rows, calibrations, feature_rows = [], [], []
    for source in (1,2):
        cfg = probe.fit.fold(source)
        records = pd.read_csv(probe.fit.OUT / cfg["name"] / "selection.csv")
        for bearing in cfg["target_bearings"]:
            for r in records.itertuples():
                key = dict(fold=cfg["name"], bearing=bearing, seed=r.seed)
                with np.load(probe.CACHE / f"{bearing}_{r.seed}.npz") as saved:
                    assert saved["checkpoint"].item() == r.checkpoint_sha256 and saved["stats"].item() == r.stats_sha256
                    scores_, cal, features_ = analyze(saved, key)
                score_rows.extend(scores_)
                calibrations.extend(cal)
                feature_rows.append(features_)
    scores_df = pd.DataFrame(score_rows)
    cal = pd.DataFrame(calibrations)
    feat = pd.DataFrame(feature_rows)
    assert len(feat) == 30 and not feat.duplicated(KEYS).any()
    old = pd.read_csv(probe.fit.OUT / "per_seed.csv")
    for label, method in (("source","Source-Only"), ("v2","TA-SSA v2")):
        ref = old[old.method == method].set_index(KEYS).sort_index()
        new = scores_df[scores_df.method == label].set_index(KEYS).sort_index()
        fields = ["health_mae","degrad_rmse","rmse"]
        pd.testing.assert_frame_equal(ref[fields], new[fields], rtol=2e-6, atol=1e-7)
        if label == "v2":
            np.testing.assert_array_equal(ref.first_skip, feat.set_index(KEYS).sort_index().stop)
    OUT.mkdir(exist_ok=True)
    for name, table in [("scores",scores_df),("calibration",cal),("features",feat)]:
        table.to_csv(OUT / f"{name}.csv",index=False)
    score_fields = ["health_mae", "degrad_rmse", "rmse", "bias", "delta_vs_source"]
    scores_df.groupby(["fold","bearing","method"])[score_fields].mean().to_csv(OUT / "per_bearing.csv")
    scores_df.groupby(["fold","method"])[score_fields].mean().to_csv(OUT / "per_direction.csv")
    return scores_df, cal, feat


def plot(scores, cal, feat):
    fig = Figure(figsize=(14, 7.8), layout="constrained")
    axes = fig.subplots(2, 3, width_ratios=[1.1, 1, 1], sharey="row")
    colors = ["#4f6684", "#c04a26"]
    for row, fold in enumerate(["c2_to_c1", "c1_to_c2"]):
        timing, distance, bias = axes[row]
        c = cal[cal.fold == fold]
        f = feat[feat.fold == fold]
        s = scores[scores.fold == fold]
        names = sorted(f.bearing.unique())
        for j, name in enumerate(names):
            for k, length in enumerate((3, 10)):
                runs = c[(c.bearing == name) & (c.files == length)].sort_values("seed")
                timing.scatter(runs.offset, j + (k-.5)*.22 + np.array([-.05,0,.05]),
                               color=colors[k], s=25, label=f"{length} files" if j == 0 else None)
            pair = f[f.bearing == name][["source_d_to_anchor","v2_d_to_anchor"]].mean().values
            bias_pair = s[s.bearing == name].groupby("method").bias.mean().loc[["source","v2"]].values
            for ax, values in ((distance, pair), (bias, bias_pair)):
                ax.plot(values, [j,j], lw=1.8, color="#b7c2ca", zorder=1)
                for k, method in enumerate(["Source-Only","v2"]):
                    ax.scatter(values[k], j, color=colors[k], s=47, label=method if j == 0 else None, zorder=2)
        timing.set_yticks(range(5), names)
        timing.set_ylabel(fold.upper().replace("_TO_", " → "), fontweight="bold")
        timing.axvline(0, ls=":", color="#565e6b")
        bias.axvline(0, ls=":", color="#565e6b")
        for ax in axes[row]:
            ax.set_ylim(4.5,-.5)
            ax.grid(axis="x", alpha=.2)
            ax.set_axisbelow(True)
            if row == 1:
                ax.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(.5,-.14))
    for ax, title in zip(axes[0], ["First skip − FPT (files)", "Degraded centroid to healthy anchor", "Mean RUL error during degradation"]):
        ax.set_title(title, fontsize=11)
    fig.suptitle("Source LOCO   |   Calibration, PCA displacement and prediction bias", fontsize=15)
    fig.savefig(OUT / "diagnostics.png", dpi=175)


if __name__ == "__main__":
    plot(*collect())
