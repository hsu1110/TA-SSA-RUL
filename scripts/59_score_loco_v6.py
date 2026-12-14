"""Paired metrics, stage attribution and offline risk coverage for v6."""
from importlib import import_module

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score

live = import_module("58_replay_loco_v6")
old = import_module("51_score_loco_v54")
common = old.common
OUT,KEY = live.OUT,common.KEY


def changes(curves):
    parts = []
    for keys,g in curves.groupby(KEY):
        with np.load(live.CACHE/f"{keys[1]}_{keys[2]}.npz") as data:
            pred = dict(zip(live.METHODS,data["pred"].astype(float).clip(0,1),strict=True))
        base,src,new = pred["v54"],pred["Source-Only"],pred["v6"]
        truth = g.truth.to_numpy()[:,None]
        mse = lambda arr: ((arr-truth)**2).mean(axis=1)
        pre = (g.file<g.first_skip).to_numpy()
        np.testing.assert_array_equal(np.where(pre[:,None],pred["pre_only"],pred["post_only"]),new)
        np.testing.assert_allclose(pred["lower_only"]+pred["raise_only"]-base,new,atol=1e-10,rtol=0)
        out = g[KEY+["file","lower_weight","raise_weight"]].copy()
        out["stage"] = np.where(pre,"before","handoff")
        out["phase"] = np.where(g.file<=g.fpt,"health","degradation")
        out["general"] = mse(base)-mse(src)>1e-10
        out["remaining_v6"] = mse(new)-mse(src)>1e-10
        out["remaining_v55"] = mse(pred["v55"])-mse(src)>1e-10
        out["lower_risk"] = mse(base)-mse(np.minimum(base,src))>1e-10
        out["raise_risk"] = mse(base)-mse(np.maximum(base,src))>1e-10
        out["can_lower"] = np.maximum(base-src,0).mean(axis=1)>1e-7
        out["can_raise"] = np.maximum(src-base,0).mean(axis=1)>1e-7
        out["lowered"] = (base-new).max(axis=1)>1e-7
        out["raised"] = (new-base).max(axis=1)>1e-7
        out["delta_mse"] = mse(new)-mse(base)
        out["changed"] = out.lowered|out.raised
        out["better"] = out.changed&(out.delta_mse < -1e-10)
        out["worse"] = out.changed&(out.delta_mse > 1e-10)
        out["joint_score"] = np.maximum(out.lower_weight*out.can_lower,out.raise_weight*out.can_raise)
        parts.append(out[(g.file>3)&(g.clock<1)])
    diag = pd.concat(parts,ignore_index=True)
    screen = pd.read_csv(OUT/"risk_features.csv")
    screen = screen[(screen.file>3)&(screen.clock<1)]
    merged = diag.merge(screen,on=KEY+["file"],validate="one_to_one")
    assert len(merged)==len(diag)==len(screen)
    assert (merged.general==(merged.vs_source>1e-10)).all()
    assert (merged.eligible==merged.can_lower).all()
    diag.to_csv(OUT/"actions.csv",index=False)
    metrics = []
    for label,group in [("both",diag),*diag.groupby("fold"),*diag.groupby("stage"),
                        *diag.groupby("bearing"),*diag.groupby("seed")]:
        for target,score,mask in [("general","joint_score",group.index),
                      ("lower_risk","lower_weight",group.can_lower),
                      ("raise_risk","raise_weight",group.can_raise)]:
            sub = group.loc[mask]
            y,x = sub[target].astype(int),sub[score]
            ok = y.nunique()==2
            metrics.append(dict(scope=label,target=target,files=len(y),positives=int(y.sum()),
                                prevalence=y.mean(),auroc=roc_auc_score(y,x) if ok else np.nan,
                                ap=average_precision_score(y,x) if ok else np.nan,
                                flagged=int((x>=.5).sum()),true_flags=int(y[x>=.5].sum())))
    pd.DataFrame(metrics).to_csv(OUT/"risk_performance.csv",index=False)
    cols = ["changed","raised","lowered","better","worse"]
    diag.groupby(["fold","stage","phase"])[cols].sum().to_csv(OUT/"change_counts.csv")


if __name__=="__main__":
    raw,checks,events,curves = common.evaluate(live,bidirectional=live.METHODS[10:])
    changes(curves)
    old.split_risk(raw,curves,experiment=live,reference="v54")
    common.report(raw,checks,events,curves,experiment=live,arms=live.METHODS[10:-1],
                  parent="v54",comparison="v54",
                  extra_fields=("health_mae","degrad_rmse","rmse","peak10","degrad_over"))
