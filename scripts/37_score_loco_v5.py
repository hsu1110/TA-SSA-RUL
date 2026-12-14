"""Evaluate frozen source-only replays after inference. FPT is used here only."""
from importlib import import_module

import numpy as np
import pandas as pd

live = import_module("36_replay_loco_v5")
audit = import_module("34_audit_v410")
from src.utils.rul_robustness import scores, penalties

OUT, METHODS = live.OUT, live.METHODS
SO, FIXED, V = "Source-Only", "v4_10", "v5"
KEY, MET = audit.KEY, audit.MET


def evaluate():
    fpt = pd.read_csv(live.fit.RESULTS/"source_fpt.csv").set_index("bearing")
    old_scores = pd.read_csv(audit.OUT/"per_seed.csv").set_index(KEY+["method"])
    rows, curves, checks, parts = [], [], [], []
    for src in (1, 2):
        cfg = live.fit.fold(src)
        fold = cfg["name"]
        templates = pd.read_csv(live.fit.OUT/fold/"selection.csv")
        assert templates.seed.tolist() == [42, 123, 2026]
        for row in templates.itertuples():
            model, stats = live.fit.paths(cfg, row.seed)
            assert live.fit.digest(model) == row.checkpoint_sha256 and live.fit.digest(stats) == row.stats_sha256
            for b in cfg["target_bearings"]:
                key = dict(fold=fold, bearing=b, seed=row.seed)
                h, n = int(fpt.at[b, "fpt"]), live.fit.SOURCE_LENGTHS[b]
                assert fpt.at[b, "files"] == n and 3 < h < n
                name = f"{b}_{row.seed}.npz"
                with np.load(live.CACHE/name) as new, np.load(live.prior.CACHE/name) as old:
                    for a in (new, old):
                        for k in ("checkpoint_sha256", "stats_sha256", "seed"):
                            assert a[k].item() == getattr(row, k)
                        assert a["fold"].item() == fold and a["bearing"].item() == b
                    assert new["methods"].tolist() == list(METHODS) and new["inputs"].tolist() == list(live.SIGNALS)
                    pred, trace, w, signals = (new[k] for k in ("pred","trace","weights","signals"))
                    err, werr = live.audit(old, pred, w, trace, signals)
                assert pred.shape[1] == n
                start = np.flatnonzero(trace[:, 4] == 0)[0]+1
                t = np.arange(1, n+1)
                truth = np.minimum(1., (n-t)/(n-h))
                curve = dict(**key, file=t, fpt=h, first_skip=start, truth=truth, gamma=trace[:, 3],
                             step_path=trace[:, 5], fixed_weight=w[1], v41_weight=w[2],
                             **dict(zip(live.SIGNALS, signals.T, strict=True)))
                curve["limit_strength"] = curve.pop("limit")
                assert set(curve).isdisjoint(METHODS)
                checks.append(dict(**key, trajectory_exact=True, max_abs_error=err, weight_error=werr,
                                   files=n, checkpoint_sha256=row.checkpoint_sha256, stats_sha256=row.stats_sha256,
                                   cache_sha256=live.fit.digest(live.CACHE/name)))
                for m, p in zip(METHODS, pred, strict=True):
                    values = scores(p, h, start)
                    if m in METHODS[:5]:
                        ref = old_scores.loc[(fold, b, row.seed, m)]
                        np.testing.assert_allclose([values[k] for k in MET], ref[MET].astype(float),
                                                   rtol=0, atol=1e-12)
                    curve[m] = p.astype(float).clip(0, 1).mean(axis=1)
                    clock = {"v4_1":w[0], FIXED:w[1], "v41":w[2], "limit":w[1],
                             "handoff":signals[:,4], V:signals[:,4]}.get(m)
                    length = np.flatnonzero(clock==1)[0]+2-start if clock is not None else np.nan
                    rows.append(dict(**key, method=m, files=n, fpt=h, first_skip=start, length=length,
                                     full_peak=np.abs(np.diff(curve[m])).max(), **values))
                    if m in (SO, FIXED, "limit", "handoff", V):
                        e = p.astype(float).clip(0, 1)-truth[:, None]
                        pos, neg = penalties(e)
                        curve["over_"+m] = pos.mean(axis=1)
                        curve["under_"+m] = neg.mean(axis=1)
                        for stage, mask in [("before",t<start),("mix",(t>=start)&(t<start+9)),
                                            ("returned",t>=start+9)]:
                            use = mask & (t>h)
                            den = (n-h)*16
                            parts.append(dict(**key, method=m, stage=stage, files=use.sum(),
                                              degrad_over=pos[use].sum()/den, degrad_under=neg[use].sum()/den,
                                              degrad_mse=(e[use]**2).sum()/den, over_010=(e[use]>.10).sum()/den))
                curves.append(pd.DataFrame(curve))
    df, stage = pd.DataFrame(rows), pd.DataFrame(parts)
    assert len(df) == 30*len(METHODS) and not df.duplicated(KEY+["method"]).any()
    assert np.isfinite(df[MET]).all().all()
    cols = ["degrad_over","degrad_under","over_010"]
    sums = stage.groupby(KEY+["method"])[cols].sum()
    np.testing.assert_allclose(sums, df.set_index(KEY+["method"]).loc[sums.index, cols], atol=1e-10)
    return df, pd.DataFrame(checks), pd.concat(curves, ignore_index=True), stage


def delta(data, keys, ref, method=V):
    values = data.set_index(keys+["method"])[MET]
    diff = values.xs(method, level="method")-values.xs(ref, level="method")
    return diff.reset_index().assign(reference=ref, method=method)


def report(df, checks, curves, stage):
    bearing, seeds, summary = audit.comp.aggregate(df)
    for k in ("length", "full_peak"):
        extra = df.groupby(["fold","method"])[k].mean().reset_index()
        both = extra.groupby("method")[k].mean().reset_index().assign(fold="both")
        summary = summary.merge(pd.concat([extra,both]), on=["fold","method"], validate="1:1")
    refs = [SO, FIXED, "v41", "v4_1", "limit", "handoff"]
    paired = pd.concat([delta(df, KEY, ref) for ref in refs])
    per_seed = pd.concat([delta(seeds, ["fold","seed"], ref) for ref in refs])
    per_b = pd.concat([delta(bearing, ["fold","bearing"], ref) for ref in refs])
    omit = pd.concat([audit.omissions(paired[paired.reference==ref], ref) for ref in refs])
    criteria = audit.decide(checks, per_seed[per_seed.reference==SO], summary, omit,
                            candidate=V, replay_tolerance=3e-7)
    stats = []
    for (fold, ref), sub in per_seed.groupby(["fold","reference"]):
        block = paired[paired.reference==ref]
        if fold != "both":
            block = block[block.fold==fold]
        for k in MET:
            stats.append(dict(fold=fold, reference=ref, metric=k, delta=sub[k].mean(), seed_sd=sub[k].std(),
                              lower=(block[k]<-audit.TOL).sum(), tied=(block[k].abs()<=audit.TOL).sum(),
                              higher=(block[k]>audit.TOL).sum()))
    ablations = pd.concat([delta(summary, ["fold"], ref, method) for ref, method in
                           [(FIXED,"limit"),(FIXED,"handoff"),(FIXED,V),("limit",V),("handoff",V)]])
    # Split the entire degradation denominator, including zero-contribution streams.
    residuals = []
    for key, g in curves.groupby(KEY):
        pre = (g.file > g.fpt) & (g.file < g.first_skip)
        count = (g.file > g.fpt).sum()
        for active in (False, True):
            sub = g[pre & ((g.limit_strength > 0) == active)]
            residuals.append(dict(zip(KEY,key), active=active, files=len(sub),
                                  over_v5=(sub.over_v5-sub["over_Source-Only"]).sum()/count,
                                  over_fixed=(sub.over_v4_10-sub["over_Source-Only"]).sum()/count))
    precheck = pd.DataFrame(residuals)
    pre = stage[stage.stage=="before"].pivot(index=KEY, columns="method", values="degrad_over")
    for m, k in [(V,"over_v5"),(FIXED,"over_fixed")]:
        np.testing.assert_allclose(precheck.groupby(KEY)[k].sum(), pre[m]-pre[SO], atol=1e-10)
    for name, frame in dict(per_seed=df, replay_check=checks, curves=curves, attribution=stage,
                            per_bearing=bearing, fold_seed=seeds, summary=summary, paired=paired,
                            paired_seed=per_seed, paired_bearing=per_b, omissions=omit,
                            criteria_check=criteria, stability=pd.DataFrame(stats), ablations=ablations,
                            precheck=precheck).items():
        frame.to_csv(OUT/f"{name}.csv", index=False)
    print(summary[["fold","method","health_mae","degrad_rmse","rmse","asymmetric_score",
                   "degrad_score","degrad_over","over_010","peak10","length"]].round(6).to_string(index=False))
    print(criteria.to_string(index=False))


if __name__ == "__main__":
    report(*evaluate())
