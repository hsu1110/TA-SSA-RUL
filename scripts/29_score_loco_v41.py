"""Phase-separated scoring for the online adaptive handoff and signal ablations."""
from importlib import import_module

import numpy as np
import pandas as pd
import torch

live = import_module("28_replay_loco_v41")
v4 = import_module("26_score_loco_v4")
OUT = live.fit.OUT/"v41"
METHODS, KEY, FIELDS = live.METHODS, v4.KEY, v4.FIELDS


def evaluate():
    labels = pd.read_csv(live.fit.RESULTS/"source_fpt.csv").set_index("bearing")
    baseline = pd.read_csv(v4.OUT/"per_seed.csv").set_index(KEY+["method"])
    rows, curves = [], []
    for source in (1, 2):
        cfg = live.fit.fold(source)
        fold = cfg["name"]
        selection = pd.read_csv(live.fit.OUT/fold/"selection.csv")
        assert selection.seed.tolist() == cfg["seeds"]
        for bearing in cfg["target_bearings"]:
            n = live.fit.SOURCE_LENGTHS[bearing]
            h = int(labels.at[bearing, "fpt"])
            assert n == labels.at[bearing, "files"] and 3 < h < n
            truth = ((n-torch.arange(1, n+1))/(n-h)).clamp_max(1)[:, None].expand(n, 16)
            for record in selection.itertuples():
                key = (fold, bearing, record.seed)
                name = f"{bearing}_{record.seed}.npz"
                with np.load(live.CACHE/name) as data, np.load(live.v4.CACHE/name) as old:
                    for archive in (data, old):
                        for k in ("checkpoint_sha256", "stats_sha256", "seed"):
                            assert archive[k].item() == getattr(record, k)
                        assert archive["bearing"].item() == bearing and archive["fold"].item() == fold
                    assert data["methods"].tolist() == METHODS and data["inputs"].tolist() == live.INPUTS
                    assert data["columns"].tolist() == live.run.TRACE
                    pred, weights, trace, signals = (data[k] for k in ("pred", "weights", "trace", "signals"))
                    live.audit(pred, weights, trace, signals, old)
                start = int(np.flatnonzero(trace[:, 4] == 0)[0])
                assert 3 <= start <= n-10 and start+1 == baseline.loc[(*key, "v2"), "first_skip"]
                curve = dict(fold=fold, bearing=bearing, seed=record.seed, file=np.arange(1, n+1),
                             fpt=h, first_skip=start+1, truth=truth[:, 0].numpy(),
                             gamma=trace[:, 3], steps=trace[:, 4], step_path=trace[:, 5],
                             **dict(zip(live.INPUTS, signals.T, strict=True)))
                for i, (method, windows) in enumerate(zip(METHODS, pred, strict=True)):
                    w = weights[i-2] if i >= 2 else np.full(n, int(i == 0), dtype=np.float32)
                    curve[method] = windows.clip(0, 1).astype(float).mean(1)
                    curve["w_"+method] = w
                    values = v4.score(windows, truth, h, start, w, pred[0], pred[1])
                    if i < 4:
                        ref = baseline.loc[(*key, method)]
                        np.testing.assert_allclose([values[k] for k in FIELDS], ref[FIELDS].to_numpy(float),
                                                   rtol=0, atol=1e-7)
                    details = {}
                    if i >= 2:
                        complete = int(np.flatnonzero(w >= 1)[0])
                        length = complete-start+1
                        if i >= 4:
                            assert 3 <= length <= 10
                        details = dict(length=length, complete_file=complete+1,
                                       initial_weight=w[start], mean_weight10=w[start:start+10].mean())
                    rows.append(dict(fold=fold, bearing=bearing, seed=record.seed, method=method, files=n,
                                     fpt=h, first_skip=start+1, skip_minus_fpt=start+1-h,
                                     initial_z=signals[start, 0], initial_gap=signals[start, 1],
                                     **details, **values))
                curves.append(pd.DataFrame(curve))
    frame = pd.DataFrame(rows)
    assert len(frame) == 30*len(METHODS) and not frame.duplicated(KEY+["method"]).any()
    assert np.isfinite(frame[FIELDS]).all().all()
    return frame, pd.concat(curves, ignore_index=True)


def report(frame, curves):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT/"per_seed.csv", index=False)
    curves.to_csv(OUT/"streams.csv.gz", index=False, compression={"method":"gzip", "mtime":0})
    # Descriptive means within the intersection of the common comparison
    # window and the offline degradation phase. Keep empty groups explicit.
    focus = curves[(curves.file > curves.fpt) & (curves.file >= curves.first_skip)
                   & (curves.file < curves.first_skip+10)]
    local_means = focus.groupby(KEY)[["truth", "z", "gap", *METHODS]].mean()
    local_means["observed_files"] = focus.groupby(KEY).size()
    local_means = local_means.reindex(pd.MultiIndex.from_frame(frame[frame.method=="v41"][KEY]))
    local_means["observed_files"] = local_means.observed_files.fillna(0).astype(int)
    local_means.to_csv(OUT/"switch_interval.csv")
    cols = FIELDS+["length", "initial_weight", "mean_weight10"]
    per = frame.groupby(["fold", "bearing", "method"], sort=False)[cols].mean()
    per.to_csv(OUT/"per_bearing.csv")
    seeds = []
    for scope, subset in [("all", frame), ("exclude_design", frame[~frame.bearing.isin(live.fit.VALIDATION)])]:
        by_seed = subset.groupby(["fold", "seed", "method"], sort=False)[cols].mean().reset_index()
        seeds.append(by_seed.assign(scope=scope))
    seeds = pd.concat(seeds, ignore_index=True)
    seeds.to_csv(OUT/"fold_per_seed.csv", index=False)
    grouped = seeds.groupby(["scope", "fold", "method"], sort=False)[cols]
    summary = grouped.mean().join(grouped.std().add_suffix("_sd"))
    summary.to_csv(OUT/"fold_summary.csv")
    print(summary[["length", *v4.ERRORS, "peak10", "weight_peak10", "bias", "positive_mean", "over_010"]].round(6))
    changes = []
    for fold, g in frame.groupby("fold"):
        for ref in METHODS:
            if ref == "v41":
                continue
            delta = g[g.method=="v41"].set_index(KEY)[FIELDS] - g[g.method==ref].set_index(KEY)[FIELDS]
            assert len(delta) == 15 and delta.notna().all().all()
            for field, v in delta.items():
                changes.append(dict(fold=fold, reference=ref, metric=field, delta=v.mean(),
                                    lower=(v < -1e-7).sum(), tied=(v.abs() <= 1e-7).sum(), higher=(v > 1e-7).sum()))
    pd.DataFrame(changes).to_csv(OUT/"paired.csv", index=False)
    omitted = []
    for name in frame.bearing.unique():
        x = per.drop(name, level="bearing").groupby(level=["fold", "method"])[FIELDS].mean()
        omitted.append(x.groupby(level="method").mean().reset_index().assign(excluded=name))
    pd.concat(omitted, ignore_index=True).to_csv(OUT/"leave_one_out.csv", index=False)


if __name__ == "__main__":
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    report(*evaluate())
