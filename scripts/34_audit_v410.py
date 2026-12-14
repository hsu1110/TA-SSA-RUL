"""Apply CRITERIA.md only to the prespecified v4-10 candidate."""
from importlib import import_module
import numpy as np
import pandas as pd

comp = import_module("33_compare_loco_versions")
from src.utils.rul_robustness import penalties

OUT, SO, V, KEY, MET = comp.OUT, comp.SO, comp.CAND, comp.KEY, comp.METRICS
TOL = 1e-7


def delta(frame, keys, ref=SO):
    values = frame.set_index(keys+["method"])[MET]
    diff = values.xs(V, level="method")-values.xs(ref, level="method")
    assert np.isfinite(diff).all().all()
    return diff.reset_index()


def omissions(d, ref):
    rows = []
    for fold, g in d.groupby("fold"):
        for unit in ("bearing", "seed"):
            for omit in g[unit].unique():
                keep = g[g[unit] != omit]
                rows.append(dict(fold=fold, reference=ref, unit=unit, excluded=omit, n=len(keep),
                                 **keep[MET].mean()))
    # Reweight directions equally even when the number of bearings differs.
    for omit in [*d.bearing.unique(), "both_5"]:
        mask = d.bearing.str.endswith("_5") if omit == "both_5" else d.bearing.eq(omit)
        keep = d[~mask]
        rows.append(dict(fold="both", reference=ref, unit="bearing", excluded=omit, n=len(keep),
                         **keep.groupby("fold")[MET].mean().mean()))
    return pd.DataFrame(rows)


def segment_decomposition(df, paired):
    rows = []
    for r in df[df.method == V].itertuples():
        path = comp.DATA/"loco_v4"/f"{r.bearing}_{r.seed}.npz"
        with np.load(path) as a:
            p = dict(zip(a["methods"], a["pred"], strict=True))
        t = np.arange(r.fpt+1, r.files+1)
        start = r.first_skip_v2
        true = (r.files-t[:, None])/(r.files-r.fpt)
        effects = {}
        for m in [V, SO, "v4_1"]:
            residual = p[m][r.fpt:].astype(float).clip(0, 1)-true
            pos, neg = penalties(residual)
            effects[m] = np.stack([pos, neg, residual**2, (residual>.10).astype(float)])
        for label, mask in [("before", t < start), ("mix", (t >= start) & (t < start+9)),
                            ("returned", t >= start+9)]:
            diff = effects[V][:, mask]-effects[SO][:, mask]
            if label == "returned":
                assert not diff.any()
            ref = V if label == "before" else SO
            np.testing.assert_array_equal(effects["v4_1"][:, mask], effects[ref][:, mask])
            contrib = diff.sum(axis=(1, 2))/true.size/16
            rows.append(dict(fold=r.fold, bearing=r.bearing, seed=r.seed, segment=label,
                             files=mask.sum(), degrad_files=len(t),
                             **dict(zip(["degrad_over","degrad_under","degrad_mse","over_010"], contrib))))
    out = pd.DataFrame(rows)
    cols = ["degrad_over", "degrad_under", "over_010"]
    sums = out.groupby(KEY)[cols].sum()
    np.testing.assert_allclose(sums, paired.set_index(KEY).loc[sums.index, cols], atol=1e-10)
    return out


def decide(replay, seeds, means, omitted, *, candidate=V, replay_tolerance=0.):
    rows = []

    def log(test, fold, metric, difference, strict=False):
        rows.append(dict(test=test, fold=fold, metric=metric, value=difference,
                         passed=difference < -TOL if strict else difference <= TOL))

    assert len(replay) == 30 and replay.trajectory_exact.all()
    assert replay.checkpoint_sha256.nunique() == replay.stats_sha256.nunique() == 6
    if replay_tolerance == 0.:
        assert replay.weights_exact.all() and replay.max_abs_error.eq(0).all()
    else:
        assert replay.weight_error.le(replay_tolerance).all()
    error = replay.max_abs_error.max()
    rows.append(dict(test="A", fold="both", metric="replay_error", value=error,
                     passed=error <= replay_tolerance))
    for fold in ("c1_to_c2", "c2_to_c1"):
        group = seeds[seeds.fold == fold]
        assert set(group.seed) == {42, 123, 2026}
        log("B", fold, "max_seed_delta_rmse", group.rmse.max(), True)
        log("B", fold, "delta_health_mae", group.health_mae.mean(), True)
        log("C", fold, "delta_degrad_rmse", group.degrad_rmse.mean())
        for k in ("asymmetric_score", "degrad_score", "degrad_over"):
            log("D", fold, "delta_"+k, group[k].mean())
        j = means[means.fold == fold].set_index("method").peak10
        log("E", fold, "delta_peak10_vs_immediate", j[candidate]-j["v4_1"], True)
        loo = omitted[(omitted.fold == fold) & (omitted.unit == "bearing") & (omitted.reference == SO)]
        assert len(loo) == 5
        log("F", fold, "max_omit_one_delta_rmse", loo.rmse.max(), True)
        log("F", fold, "omit_5_delta_rmse", loo[loo.excluded.str.endswith("_5")].rmse.item(), True)
    return pd.DataFrame(rows).sort_values(["test", "fold"])


def audit(df):
    bearing, seeds, summary = comp.aggregate(df)
    paired = delta(df, KEY)
    seed_diff = delta(seeds, ["fold", "seed"])
    omit = pd.concat([omissions(delta(df, KEY, ref), ref) for ref in (SO, "v4_1", "v41")])
    stats = []
    for fold, part in seed_diff.groupby("fold"):
        raw = paired if fold == "both" else paired[paired.fold == fold]
        for k in MET:
            x = raw[k]
            stats.append(dict(fold=fold, metric=k, delta=part[k].mean(), seed_sd=part[k].std(),
                              seed_min=part[k].min(), seed_max=part[k].max(),
                              lower=(x < -TOL).sum(), tied=(x.abs() <= TOL).sum(), higher=(x > TOL).sum()))
    gates = decide(pd.read_csv(OUT/"replay_check.csv"), seed_diff, summary, omit)
    return dict(paired=paired, paired_seed=seed_diff, paired_bearing=delta(bearing, ["fold", "bearing"]),
                stability=pd.DataFrame(stats), omissions=omit, criteria_check=gates,
                attribution=segment_decomposition(df, paired))


if __name__ == "__main__":
    results = audit(pd.read_csv(OUT/"per_seed.csv"))
    for name, table in results.items():
        table.to_csv(OUT/f"{name}.csv", index=False)
    print(results["criteria_check"].to_string(index=False))
    print("Eligible to lock:", results["criteria_check"].passed.all())
