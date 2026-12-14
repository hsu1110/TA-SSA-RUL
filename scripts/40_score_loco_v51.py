"""Score v5.1 after the source-only replay. Separate the new effects by phase."""
from importlib import import_module

import numpy as np
import pandas as pd

live = import_module("39_replay_loco_v51")
base = import_module("37_score_loco_v5")
from src.utils.rul_robustness import scores, penalties

OUT, METHODS = live.OUT, live.METHODS
KEY, MET, V, SO = base.KEY, base.MET, "v51", base.SO


def evaluate():
    fpts = pd.read_csv(live.fit.RESULTS/"source_fpt.csv").set_index("bearing")
    refs = pd.read_csv(base.OUT/"per_seed.csv").set_index(KEY+["method"])
    rows, checks, changes, curves = [], [], [], []
    for direction in (1,2):
        cfg = live.fit.fold(direction)
        fold = cfg["name"]
        selection = pd.read_csv(live.fit.OUT/fold/"selection.csv")
        assert selection.seed.tolist()==[42,123,2026]
        for rec in selection.itertuples():
            model, stats = live.fit.paths(cfg,rec.seed)
            assert live.fit.digest(model)==rec.checkpoint_sha256 and live.fit.digest(stats)==rec.stats_sha256
            for b in cfg["target_bearings"]:
                key = dict(fold=fold, bearing=b, seed=rec.seed)
                name = f"{b}_{rec.seed}.npz"
                with np.load(live.CACHE/name) as a, np.load(live.prior.CACHE/name) as old:
                    for data in (a,old):
                        assert data["bearing"].item()==b and data["fold"].item()==fold
                        for k in ("checkpoint_sha256","stats_sha256","seed"):
                            assert data[k].item()==getattr(rec,k)
                    assert a["methods"].tolist()==list(METHODS) and a["inputs"].tolist()==list(live.SIGNALS)
                    pred, trace, w, sig = (a[k] for k in ("pred","trace","weights","signals"))
                    error,werr = live.audit(old,pred,w,trace,sig)
                n,h = len(trace),int(fpts.at[b,"fpt"])
                assert n==live.fit.SOURCE_LENGTHS[b]==fpts.at[b,"files"]
                t = np.arange(1,n+1)
                start = np.flatnonzero(trace[:,4]==0)[0]+1
                truth = np.minimum(1.,(n-t)/(n-h))
                checks.append(dict(**key, trajectory_exact=True,max_abs_error=error,weight_error=werr,
                                   files=n,checkpoint_sha256=rec.checkpoint_sha256,stats_sha256=rec.stats_sha256,
                                   cache_sha256=live.fit.digest(live.CACHE/name)))
                curve = dict(**key,file=t,fpt=h,first_skip=start,truth=truth,
                             **dict(zip(live.SIGNALS,sig.T,strict=True)))
                curve["effective_positive"] = sig[:,4]+(1-sig[:,4])*sig[:,-1]
                arms = {}
                for m,p in zip(METHODS,pred,strict=True):
                    values = scores(p,h,start)
                    if m in METHODS[:6]:
                        ref = refs.loc[(fold,b,rec.seed,m)]
                        np.testing.assert_allclose([values[k] for k in MET],ref[MET].astype(float),
                                                   rtol=0,atol=1e-12)
                    q = p.astype(float).clip(0,1)
                    curve[m] = q.mean(axis=1)
                    jumps = np.abs(np.diff(curve[m]))
                    rows.append(dict(**key,method=m,files=n,fpt=h,first_skip=start,
                                     trigger_jump=jumps[start-2],full_peak=jumps.max(),**values))
                    if m in ("v5",V):
                        arms[m] = q
                pre = t < start
                active = (sig[:,-1] > sig[:,2]+1e-10) & pre
                changed = (np.abs(arms[V]-arms["v5"]).max(axis=1)>1e-7)
                assert not changed[~pre].any()
                assert np.all(arms[V] <= arms["v5"]+1e-7)
                p1,n1 = penalties(arms[V]-truth[:,None])
                p0,n0 = penalties(arms["v5"]-truth[:,None])
                for phase,mask in (("health",t<=h),("degradation",t>h)):
                    for onset,gate in (("missed",sig[:,2]==0),("active",sig[:,2]>0)):
                        sub = pre & mask & gate
                        den = mask.sum()*16
                        changes.append(dict(**key,phase=phase,v5_limit=onset,files=int(sub.sum()),
                                    stronger=int((active & sub).sum()),changed=int((changed & sub).sum()),
                                    over=((p1-p0)[sub]).sum()/den,under=((n1-n0)[sub]).sum()/den,
                                    mae=(np.abs(arms[V]-truth[:,None])-np.abs(arms["v5"]-truth[:,None]))[sub].sum()/den))
                curves.append(pd.DataFrame(curve))
    raw = pd.DataFrame(rows)
    assert len(raw)==30*len(METHODS) and not raw.duplicated(KEY+["method"]).any()
    assert np.isfinite(raw[MET]).all().all()
    return raw,pd.DataFrame(checks),pd.DataFrame(changes),pd.concat(curves,ignore_index=True)


def report(raw,checks,changes,curves):
    per,seeds,summary = base.audit.comp.aggregate(raw)
    for field in ("trigger_jump","full_peak"):
        x = raw.groupby(["fold","method"])[field].mean().reset_index()
        both = x.groupby("method")[field].mean().reset_index().assign(fold="both")
        summary = summary.merge(pd.concat([x,both]),on=["fold","method"],validate="1:1")
    def deltas(data,keys):
        return pd.concat([base.delta(data,keys,ref,V) for ref in METHODS[:-1]])
    pairs = deltas(raw,KEY)
    seed_diff = deltas(seeds,["fold","seed"])
    bearing_diff = deltas(per,["fold","bearing"])
    omit = pd.concat([base.audit.omissions(pairs[pairs.reference==ref],ref) for ref in METHODS[:-1]])
    checks_ab = base.audit.decide(checks,seed_diff[seed_diff.reference==SO],summary,omit,
                                   candidate=V,replay_tolerance=3e-7)
    vs = pairs[pairs.reference=="v5"].set_index(KEY)
    for phase,k,ref in (("health","mae","health_mae"),("degradation","over","degrad_over"),
                        ("degradation","under","degrad_under")):
        x = changes[changes.phase==phase].groupby(KEY)[k].sum()
        np.testing.assert_allclose(vs.loc[x.index,ref],x,atol=1e-10,rtol=0)
    for name,data in dict(per_seed=raw,per_bearing=per,fold_seed=seeds,summary=summary,
                          paired=pairs,paired_seed=seed_diff,paired_bearing=bearing_diff,
                          omissions=omit,criteria_check=checks_ab,replay_check=checks,
                          changes=changes,curves=curves).items():
        data.to_csv(OUT/f"{name}.csv",index=False)
    print(summary[summary.method.isin([SO,"v4_10","v5","pre_none","pre_drift",V])][[
          "fold","method","health_mae","degrad_rmse","rmse","degrad_score","degrad_over",
          "over_010","peak10","trigger_jump","full_peak"]].round(6).to_string(index=False))
    print(checks_ab[~checks_ab.passed].to_string(index=False))


if __name__=="__main__":
    report(*evaluate())
