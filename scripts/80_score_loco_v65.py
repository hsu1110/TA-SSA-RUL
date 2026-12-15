"""Evaluate trust discounting and release on the v6.4 source trajectories."""
from importlib import import_module
import numpy as np
import pandas as pd

live = import_module("79_replay_loco_v65")
old = import_module("51_score_loco_v54")
common = old.common
OUT,KEY = live.OUT,common.KEY
ARMS = ("age_only65","vibration_only65","no_release65")


def actions(curves):
    parts, clocks = [], []
    for keys,g in curves.groupby(KEY):
        with np.load(live.CACHE/f"{keys[1]}_{keys[2]}.npz") as a:
            pred = dict(zip(live.METHODS,a["pred"].astype(float).clip(0,1),strict=True))
        src,base,x = (pred[m] for m in ("Source-Only","v64","v65"))
        truth = g.truth.to_numpy()[:,None]
        def mse(y):
            return ((y-truth)**2).mean(axis=1)
        d = g[KEY+["file","risk63","clock","clock63","pre_fraction","post_fraction",
                   "history64","baseline64","gap63","excess64","pre64","clock64","lead64","post64",
                   "last_update65","age65","dose65","trust65","baseline65","pre65"]].copy()
        d["stage"] = np.where(g.file<g.first_skip,"before","handoff")
        d["phase"] = np.where(g.file<=g.fpt,"health","degradation")
        d["changed"] = (base-x).max(axis=1)>1e-7
        d["delta_mse"] = mse(x)-mse(base)
        d["better"] = d.changed&(d.delta_mse< -1e-10)
        d["worse"] = d.changed&(d.delta_mse>1e-10)
        d["old_negative"] = mse(base)-mse(src)>1e-10
        d["negative_transfer"] = mse(x)-mse(src)>1e-10
        d["avoided_high"] = (base-truth>.1).sum(axis=1)-(x-truth>.1).sum(axis=1)
        d["still_avoided"] = (pred["v62"]-truth>.1).sum(axis=1)-(x-truth>.1).sum(axis=1)
        d["release"] = (g.clock63-g.clock64)>1e-10
        d["adjustment"] = (x-base).mean(axis=1)
        active = (g.file>3)&(g.clock<1)
        assert not d.loc[~active,"changed"].any() and (d.avoided_high>=0).all() and (d.still_avoided>=0).all()
        parts.append(d[active])
        start = g.first_skip.iloc[0]
        clocks.append(dict(zip(KEY,keys,strict=True),first_skip=start,
                           original=int(g.loc[g.clock>=1,"file"].min()-start+1),
                           v63=int(g.loc[g.clock63>=1,"file"].min()-start+1),
                           v64=int(g.loc[g.clock64>=1,"file"].min()-start+1)))
    frame = pd.concat(parts,ignore_index=True)
    assert len(frame)==1992 and frame.old_negative.sum()==229
    frame.to_csv(OUT/"actions.csv",index=False)
    pd.DataFrame(clocks).to_csv(OUT/"duration.csv",index=False)
    cols = ["changed","better","worse","old_negative","negative_transfer","avoided_high","still_avoided","release"]
    frame.groupby(["fold","stage","phase"])[cols].sum().to_csv(OUT/"change_counts.csv")


def stability(raw):
    fields = ["health_mae","degrad_rmse","rmse","pre_peak","trigger_jump","peak10","full_peak",
              "over_010","degrad_over","degrad_under","degrad_score","asymmetric_score"]
    x = raw.set_index(KEY+["method"])[fields]
    rows = []
    for ref in ("Source-Only","v62","v63","v64",*ARMS):
        pair = (x.xs("v65",level="method")-x.xs(ref,level="method")).reset_index()
        for unit in ("bearing","seed"):
            for name in sorted(pair[unit].unique()):
                rest = pair[pair[unit]!=name]
                assert len(rest)==(27 if unit=="bearing" else 20)
                by = rest.groupby("fold")[fields].mean()
                options = {"pooled":rest[fields].mean(),"balanced":by.mean()}
                for fold in pair.loc[pair[unit]==name,"fold"].unique():
                    options[fold] = by.loc[fold]
                for scope,vals in options.items():
                    rows.append(dict(reference=ref,scope=scope,unit=unit,excluded=name,**vals))
    out = pd.DataFrame(rows)
    assert len(out)==294 and out[fields].notna().all().all()
    out.to_csv(OUT/"stability.csv",index=False)
    checks = []
    for ref,scopes,metrics in [
        ("Source-Only",["c1_to_c2","c2_to_c1"],["rmse","degrad_rmse","degrad_over"]),
        ("v62",["pooled"],["rmse","degrad_rmse"])]:
        for (scope,unit),g in out[(out.reference==ref)&out.scope.isin(scopes)].groupby(["scope","unit"]):
            for metric in metrics:
                checks.append(dict(reference=ref,scope=scope,unit=unit,metric=metric,n=len(g),
                                   failures=int((g[metric]>1e-7).sum()),worst=g[metric].max(),
                                   excluded=g.loc[g[metric].idxmax(),"excluded"]))
    pd.DataFrame(checks).to_csv(OUT/"stability_check.csv",index=False)


def without_b24(raw):
    """Absolute scores and paired changes, including joint removal of one seed."""
    fields = ["health_mae","degrad_rmse","rmse","pre_peak","trigger_jump","peak10","full_peak",
              "over_010","over_rate","positive_mean","degrad_over","degrad_under","degrad_score"]
    methods = ["Source-Only","v62","v63","v64",*ARMS,"v65"]
    subset = raw[raw.method.isin(methods)&(raw.bearing!="Bearing2_4")]
    assert len(subset)==27*len(methods)
    parts = []
    groups = [("all",subset)]
    for seed in (42,123,2026):
        groups.extend([(f"only_{seed}",subset[subset.seed==seed]),
                       (f"omit_{seed}",subset[subset.seed!=seed])])
    for seeds,g in groups:
        balanced = g.groupby(["fold","method"])[fields].mean().groupby("method").mean()
        affected = g[g.fold=="c1_to_c2"]
        for scope,avg in (("pooled",g.groupby("method")[fields].mean()),
                          ("balanced",balanced),("c1_to_c2",affected.groupby("method")[fields].mean())):
            scores = avg.loc[methods].copy()
            for key in fields:
                scores["v65_minus_"+key] = scores.at["v65",key]-scores[key]
            parts.append(scores.reset_index().assign(scope=scope,seeds=seeds))
    out = pd.concat(parts,ignore_index=True)
    check = pd.read_csv(OUT/"stability.csv").query("excluded=='Bearing2_4'")
    for r in check.itertuples():
        row = out[(out.scope==r.scope)&(out.seeds=="all")&(out.method==r.reference)].iloc[0]
        for key in ("rmse","health_mae","degrad_rmse","degrad_over","peak10","over_010"):
            np.testing.assert_allclose(row["v65_minus_"+key],getattr(r,key),atol=1e-12,rtol=0)
    out.to_csv(OUT/"without_bearing2_4.csv",index=False)


def decompose(raw,curves):
    """Per-file contributions sum to each stream's paired degradation deltas."""
    from src.utils.rul_robustness import penalties
    x = raw.set_index(KEY+["method"])
    parts = []
    for keys,g in curves.groupby(KEY):
        with np.load(live.CACHE/f"{keys[1]}_{keys[2]}.npz") as a:
            pred = dict(zip(live.METHODS,a["pred"].astype(float).clip(0,1),strict=True))
        de = g.file>g.fpt
        for ref in ("Source-Only","v62","v63","v64"):
            a,b = x.loc[keys+("v65",)],x.loc[keys+(ref,)]
            u,v = (pred[m][de]-g.loc[de,"truth"].to_numpy()[:,None] for m in ("v65",ref))
            d = g.loc[de,KEY+["file"]].copy()
            d["reference"] = ref
            d["degrad_rmse"] = (u*u-v*v).mean(axis=1)/len(d)/(a.degrad_rmse+b.degrad_rmse)
            d["degrad_over"] = (penalties(u)[0]-penalties(v)[0]).mean(axis=1)/len(d)
            d["extra_large_over_windows"] = (u>.10).sum(axis=1)-(v>.10).sum(axis=1)
            for name in ("degrad_rmse","degrad_over"):
                np.testing.assert_allclose(d[name].sum(),a[name]-b[name],atol=1e-10,rtol=0)
            parts.append(d)
    pd.concat(parts,ignore_index=True).to_csv(OUT/"degradation_by_file.csv",index=False)


if __name__=="__main__":
    raw,checks,events,curves = common.evaluate(live,bidirectional=live.METHODS[10:])
    actions(curves)
    stability(raw)
    without_b24(raw)
    decompose(raw,curves)
    old.split_risk(raw,curves,experiment=live,reference="v64")
    common.report(raw,checks,events,curves,experiment=live,arms=ARMS,parent="v64",comparison="v64",
                  extra_fields=("health_mae","degrad_rmse","rmse","pre_peak","peak10","degrad_over"))
