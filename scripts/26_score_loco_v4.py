"""Offline Task A v4 scoring. Align all six methods on the same v2 trigger."""
from importlib import import_module

import numpy as np
import pandas as pd
import torch

live = import_module("25_replay_loco_v4")
from src.utils.metrics import metrics

OUT = live.fit.OUT / "v4"
KEY = ["fold", "bearing", "seed"]
ERRORS = ["health_mae", "degrad_rmse", "rmse"]
JUMPS = ["trigger_jump", "peak3", "peak10", "variation10", "weight_peak10"]
RISK = ["bias", "positive_mean", "over_rate", "over_010", "over_p95"]
FIELDS = ERRORS + JUMPS + RISK
REFS = {"source": "Source-Only", "v2": "v2", "immediate": "v4_1"}


def score(p, truth, h, start, weights, source, retained):
    result = metrics(truth.flatten(), torch.from_numpy(p).flatten())
    clipped = np.clip(p, 0, 1).astype(float)
    residual = (clipped - truth.numpy())[h:].ravel()
    jumps = np.abs(np.diff(clipped[start-1:start+10].mean(1)))
    assert len(jumps) == 10
    # At fixed current inputs, isolate the effect of the change in mixing weight.
    region = slice(start, start+10)
    prev = weights[start-1:start+9, None]
    no_change = np.clip((1-prev)*retained[region]+prev*source[region], 0, 1)
    effect = np.abs((clipped[region] - no_change).mean(1))
    return dict(**{k: result[k] for k in ERRORS}, trigger_jump=jumps[0], peak3=jumps[:3].max(),
                peak10=jumps.max(), variation10=jumps.sum(), weight_peak10=effect.max(),
                bias=residual.mean(), positive_mean=residual.clip(min=0).mean(),
                over_rate=(residual > 0).mean(), over_010=(residual > .10).mean(),
                over_p95=np.quantile(residual.clip(min=0), .95))


def evaluate():
    audit = pd.read_csv(live.fit.RESULTS / "source_fpt.csv").set_index("bearing")
    old_scores = pd.read_csv(live.fit.OUT / "per_seed.csv").set_index(KEY+["method"])
    previous = live.fit.OUT / "v31" / "transition.csv"
    probe = pd.read_csv(previous).set_index(KEY+["method"]) if previous.exists() else None
    rows, curves = [], []
    for src in (1, 2):
        cfg = live.fit.fold(src)
        fold = cfg["name"]
        folder = live.fit.OUT / fold
        selection = pd.read_csv(folder / "selection.csv")
        assert selection.seed.tolist() == cfg["seeds"]
        for bearing in cfg["target_bearings"]:
            n = live.fit.SOURCE_LENGTHS[bearing]
            h = int(audit.at[bearing, "fpt"])
            assert n == audit.at[bearing, "files"] and 3 < h < n
            truth = ((n-torch.arange(1, n+1))/(n-h)).clamp_max(1)[:, None].expand(n, 16)
            for row in selection.itertuples():
                key = (fold, bearing, row.seed)
                name = f"{bearing}_{row.seed}.npz"
                with np.load(live.CACHE/name) as data, np.load(folder/"replays"/name) as old:
                    assert data["fold"].item() == fold
                    for a in (old, data):
                        assert a["bearing"].item() == bearing
                        for k in ("checkpoint_sha256", "stats_sha256", "seed"):
                            assert a[k].item() == getattr(row, k)
                    assert data["lengths"].tolist() == list(live.LENGTHS)
                    assert data["methods"].tolist() == live.METHODS and data["columns"].tolist() == live.run.TRACE
                    pred, weights, trace = data["pred"], data["weights"], data["trace"]
                    live.audit(pred, weights, trace, old)
                idx = np.flatnonzero(trace[:, 4] == 0)
                if not len(idx) or not 0 < idx[0] <= n-10:
                    raise ValueError(f"Missing complete 10-file comparison window for {key}")
                start = int(idx[0])
                assert start+1 == old_scores.loc[(*key, "TA-SSA v2"), "first_skip"]
                curve = dict(fold=fold, bearing=bearing, seed=row.seed, file=np.arange(1, n+1),
                             fpt=h, first_skip=start+1, truth=truth[:, 0].numpy(),
                             gamma=trace[:, 3], steps=trace[:, 4], step_path=trace[:, 5])
                for i, (method, p) in enumerate(zip(live.METHODS, pred, strict=True)):
                    w = weights[i-2] if i >= 2 else np.full(n, int(i == 0), dtype=np.float32)
                    curve[method] = p.clip(0, 1).astype(float).mean(1)
                    curve["source_weight_"+method] = w
                    values = score(p, truth, h, start, w, pred[0], pred[1])
                    if i < 2:
                        prior = old_scores.loc[(*key, ["Source-Only", "TA-SSA v2"][i])]
                        for k in ERRORS:
                            np.testing.assert_allclose(values[k], prior[k], rtol=0, atol=1e-7)
                    if probe is not None and i in (2, 3):
                        prior = probe.loc[(*key, "immediate" if i == 2 else "ramp3")]
                        for k in ERRORS + ["peak3", "trigger_jump"]:
                            ref = {"peak3": "peak_jump", "trigger_jump": "first_jump"}.get(k, k)
                            np.testing.assert_allclose(values[k], prior[ref], rtol=0, atol=3e-7)
                    rows.append(dict(fold=fold, bearing=bearing, seed=row.seed, method=method, files=n,
                                     fpt=h, first_skip=start+1, skip_minus_fpt=start+1-h, **values))
                curves.append(pd.DataFrame(curve))
    frame = pd.DataFrame(rows)
    assert len(frame) == 180 and not frame.duplicated(KEY+["method"]).any()
    assert np.isfinite(frame[FIELDS]).all().all()
    return frame, pd.concat(curves, ignore_index=True)


def report(frame, curves):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT/"per_seed.csv", index=False)
    curves.to_csv(OUT/"streams.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    per = frame.groupby(["fold", "bearing", "method"], sort=False)[FIELDS].mean()
    per.to_csv(OUT/"per_bearing.csv")
    omitted = []
    for fold, group in per.groupby(level="fold"):
        for bearing in group.index.get_level_values("bearing").unique():
            others = group.drop(bearing, level="bearing").groupby(level="method").mean()
            omitted.append(others.reset_index().assign(fold=fold, excluded=bearing))
    pd.concat(omitted, ignore_index=True).to_csv(OUT/"leave_one_bearing_out.csv", index=False)
    seeds = []
    for scope, subset in [("all", frame), ("exclude_design", frame[~frame.bearing.isin(live.fit.VALIDATION)])]:
        by_seed = subset.groupby(["fold", "seed", "method"], sort=False)[FIELDS].mean().reset_index()
        seeds.append(by_seed.assign(scope=scope))
    seeds = pd.concat(seeds, ignore_index=True)
    seeds.to_csv(OUT/"fold_per_seed.csv", index=False)
    grouped = seeds.groupby(["scope", "fold", "method"], sort=False)[FIELDS]
    summary = grouped.mean().join(grouped.std().add_suffix("_sd"))
    summary.to_csv(OUT/"fold_summary.csv")
    print(summary[FIELDS].round(5).to_string())
    rows = []
    for (fold, method), group in frame.groupby(["fold", "method"]):
        if method not in live.METHODS[2:]:
            continue
        for ref in REFS.values():
            delta = group.set_index(KEY)[FIELDS] - frame[(frame.fold == fold) & (frame.method == ref)].set_index(KEY)[FIELDS]
            assert len(delta) == 15 and delta.notna().all().all()
            for field, values in delta.items():
                rows.append(dict(fold=fold, method=method, reference=ref, metric=field, delta=values.mean(),
                                 lower=(values < -1e-7).sum(), tied=(values.abs() <= 1e-7).sum(),
                                 higher=(values > 1e-7).sum()))
    pd.DataFrame(rows).to_csv(OUT/"paired.csv", index=False)


if __name__ == "__main__":
    report(*evaluate())
