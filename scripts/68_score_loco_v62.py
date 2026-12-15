"""Score drift and trend relaxation on paired v6.1 windows."""
from importlib import import_module
import numpy as np
import pandas as pd

live = import_module("67_replay_loco_v62")
old = import_module("51_score_loco_v54")
common = old.common
OUT,KEY = live.OUT,common.KEY
ARMS = ("drift_relief","trend_relief")


def actions(curves):
    parts = []
    for keys,g in curves.groupby(KEY):
        with np.load(live.CACHE/f"{keys[1]}_{keys[2]}.npz") as a:
            pred = dict(zip(live.METHODS,a["pred"].astype(float).clip(0,1),strict=True))
        src,up,base = (pred[m] for m in ("Source-Only","raise_only","v61"))
        truth = g.truth.to_numpy()[:,None]
        def mse(x):
            return ((x-truth)**2).mean(axis=1)
        active = (g.file>3)&(g.clock<1)
        for m in ("v6","v61","reset_only",*ARMS,"v62"):
            x = pred[m]
            diff = mse(x)-mse(up)
            d = g[KEY+["file"]].copy()
            d["method"] = m
            d["stage"] = np.where(g.file<g.first_skip,"before","handoff")
            d["phase"] = np.where(g.file<=g.fpt,"health","degradation")
            d["lowered"] = (up-x).max(axis=1)>1e-7
            d["harmful"] = d.lowered&(diff>1e-10)
            d["useful"] = d.lowered&(diff< -1e-10)
            d["magnitude"] = (up-x).mean(axis=1)
            d["cost"] = diff
            d["negative_transfer"] = mse(x)-mse(src)>1e-10
            d["changed"] = (base-x).max(axis=1)>1e-7
            d["better"] = d.changed&(mse(x)-mse(base)<-1e-10)
            d["worse"] = d.changed&(mse(x)-mse(base)>1e-10)
            d["high"] = (x-truth>.10).sum(axis=1)
            assert not d.loc[~active,"changed"].any()
            parts.append(d[active])
    frame = pd.concat(parts,ignore_index=True)
    key = KEY+["file"]
    assert not frame.duplicated(key+["method"]).any() and len(frame)==1992*6
    baseline = frame.query("method=='v61'").set_index(key).sort_index()
    diagnosis = pd.read_csv(live.prior.OUT/"actions.csv").query("method=='v61'").set_index(key).sort_index()
    np.testing.assert_array_equal(baseline.harmful,diagnosis.harmful)
    np.testing.assert_array_equal(baseline.useful,diagnosis.useful)
    assert baseline.negative_transfer.sum()==229
    out = frame.join(baseline[["useful","harmful"]].add_prefix("was_"),on=key)
    out["removed_harm"] = out.was_harmful&~out.harmful
    out["lost_benefit"] = out.was_useful&~out.useful
    out.to_csv(OUT/"actions.csv",index=False)
    metrics = ["lowered","harmful","useful","negative_transfer","changed","better","worse",
               "removed_harm","lost_benefit","magnitude","cost"]
    out.groupby(["fold","stage","phase","method"])[metrics].sum().to_csv(OUT/"change_counts.csv")
    print(out.groupby("method")[metrics].sum().to_string())


def decompose(raw,curves):
    """Per-file contributions sum to each stream's paired degradation deltas."""
    from src.utils.rul_robustness import penalties
    x = raw.set_index(KEY+["method"])
    parts = []
    for keys,g in curves.groupby(KEY):
        with np.load(live.CACHE/f"{keys[1]}_{keys[2]}.npz") as a:
            pred = dict(zip(live.METHODS,a["pred"].astype(float).clip(0,1),strict=True))
        de = g.file>g.fpt
        for ref in ("v6","v61"):
            a,b = x.loc[keys+("v62",)],x.loc[keys+(ref,)]
            u,v = (pred[m][de]-g.loc[de,"truth"].to_numpy()[:,None] for m in ("v62",ref))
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
    decompose(raw,curves)
    old.split_risk(raw,curves,experiment=live,reference="v61")
    common.report(raw,checks,events,curves,experiment=live,arms=ARMS,parent="v61",comparison="v61",
                  extra_fields=("health_mae","degrad_rmse","rmse","pre_peak","peak10","degrad_over"))
