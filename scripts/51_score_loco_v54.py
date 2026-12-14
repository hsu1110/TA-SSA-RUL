"""Use the v5.3 scoring protocol and audit the files affected by the new controls."""
from importlib import import_module

import numpy as np
import pandas as pd

live = import_module("50_replay_loco_v54")
common = import_module("47_score_loco_v53")
from src.utils.rul_robustness import penalties

OUT, KEY = live.OUT,common.KEY


def attribution(raw, curves):
    rows = []
    for keys, group in curves.groupby(KEY):
        fold,bearing,seed = keys
        with np.load(live.CACHE/f"{bearing}_{seed}.npz") as data:
            streams = dict(zip(live.METHODS,data["pred"].astype(float).clip(0,1),strict=True))
        truth = group.truth.to_numpy()[:,None]
        pre = (group.file<group.first_skip).to_numpy()
        health = (group.file<=group.fpt).to_numpy()
        p = group.pressure.to_numpy()
        for m in ("decay","fast","v54"):
            ref,new = streams["v53"],streams[m]
            np.testing.assert_array_equal(ref[~pre],new[~pre])
            assert (new<=ref+2e-7).all()
            changed = np.abs(ref-new).max(axis=1)>1e-7
            old_pos,old_neg = penalties(ref-truth)
            new_pos,new_neg = penalties(new-truth)
            for phase,mask in [("health",health),("degradation",~health)]:
                region = pre & mask
                rows.append(dict(fold=fold,bearing=bearing,seed=seed,method=m,phase=phase,
                    files=int(region.sum()),changed=int((changed&region).sum()),
                    mean_pressure=p[region].mean() if region.any() else np.nan,
                    delta_mae=(np.abs(new-truth)-np.abs(ref-truth))[mask].mean(),
                    delta_over=(new_pos-old_pos)[mask].mean(),delta_under=(new_neg-old_neg)[mask].mean(),
                    delta_mse=((new-truth)**2-(ref-truth)**2)[mask].mean()))
    result = pd.DataFrame(rows)
    x = raw.set_index(KEY+["method"])
    for phase,k,metric in [("health","delta_mae","health_mae"),("degradation","delta_over","degrad_over"),
                           ("degradation","delta_under","degrad_under")]:
        for m in ("decay","fast","v54"):
            expected = x.xs(m,level="method")[metric]-x.xs("v53",level="method")[metric]
            actual = result[(result.phase==phase)&(result.method==m)].set_index(KEY)[k]
            np.testing.assert_allclose(expected.sort_index(),actual.sort_index(),atol=1e-10,rtol=0)
    result.to_csv(OUT/"effects.csv",index=False)


def split_risk(raw,curves,*,experiment=live,reference="v53"):
    """Decompose paired degradation deltas exactly, preserving each stream's denominator."""
    rows = []
    candidate = experiment.METHODS[-1]
    x = raw.set_index(KEY+["method"])
    for keys,g in curves.groupby(KEY):
        with np.load(experiment.CACHE/f"{keys[1]}_{keys[2]}.npz") as data:
            streams = dict(zip(experiment.METHODS,data["pred"].astype(float).clip(0,1),strict=True))
        pre = (g.file<g.first_skip).to_numpy()
        done = g.clock.to_numpy()>=1
        assert not (pre&done).any()
        de = (g.file>g.fpt).to_numpy()
        np.testing.assert_array_equal(streams[candidate][done],streams["Source-Only"][done])
        for ref in ("Source-Only",reference):
            new,old = (streams[m]-g.truth.to_numpy()[:,None] for m in (candidate,ref))
            a,b = x.loc[keys+(candidate,)],x.loc[keys+(ref,)]
            # (R_new - R_old) = (MSE_new - MSE_old)/(R_new + R_old)
            delta = (new**2-old**2)/(a.degrad_rmse+b.degrad_rmse)
            over = penalties(new)[0]-penalties(old)[0]
            parts = []
            for stage,mask in [("before",pre),("handoff",~pre&~done),("source",done)]:
                take = mask&de
                record = dict(zip(KEY,keys,strict=True),reference=ref,stage=stage,files=int(take.sum()),
                              degrad_rmse=delta[take].sum()/delta[de].size,
                              degrad_over=over[take].sum()/over[de].size)
                rows.append(record)
                parts.append(record)
            for name in ("degrad_rmse","degrad_over"):
                np.testing.assert_allclose(sum(r[name] for r in parts),a[name]-b[name],atol=1e-10,rtol=0)
    pd.DataFrame(rows).to_csv(experiment.OUT/"risk_stages.csv",index=False)


if __name__=="__main__":
    raw,checks,events,curves = common.evaluate(live)
    attribution(raw,curves)
    split_risk(raw,curves)
    common.report(raw,checks,events,curves,experiment=live,arms=("decay","fast"),
                  parent="v53",comparison="v53",extra_fields=("health_mae","degrad_rmse","pre_peak"))
