"""Offline scoring of the pre-stop persistence experiment."""
from importlib import import_module
import numpy as np
import pandas as pd

live = import_module("42_replay_loco_v52")
base = import_module("37_score_loco_v5")
from src.utils.rul_robustness import scores, penalties

OUT, METHODS = live.OUT, live.METHODS
KEY, MET, V, SO = base.KEY, base.MET, "v52", base.SO
TESTED = ("v51", *live.ARMS)


def evaluate():
    fpts = pd.read_csv(live.fit.RESULTS/"source_fpt.csv").set_index("bearing")
    refs = pd.read_csv(live.prior.OUT/"per_seed.csv").set_index(KEY+["method"])
    rows, checks, effects, curves = [], [], [], []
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
                start = int(np.flatnonzero(trace[:,4]==0)[0])+1
                pre = t < start
                truth = np.minimum(1.,(n-t)/(n-h))
                checks.append(dict(**key, trajectory_exact=True,max_abs_error=error,weight_error=werr,
                                   files=n,checkpoint_sha256=rec.checkpoint_sha256,stats_sha256=rec.stats_sha256,
                                   cache_sha256=live.fit.digest(live.CACHE/name)))
                curve = dict(**key,file=t,fpt=h,first_skip=start,truth=truth,
                             **dict(zip(live.SIGNALS,sig.T,strict=True)))
                curve["weight_v51"] = curve["combined_strength"]
                paths = dict(zip(METHODS,pred.astype(float).clip(0,1),strict=True))
                pos0,neg0 = penalties(paths["v5"]-truth[:,None])
                affected = {}
                for m,p in zip(METHODS,pred,strict=True):
                    values = scores(p,h,start)
                    if m in METHODS[:7]:
                        ref = refs.loc[(fold,b,rec.seed,m)]
                        np.testing.assert_allclose([values[k] for k in MET],ref[MET].astype(float),rtol=0,atol=1e-12)
                    q = paths[m]
                    curve[m] = q.mean(axis=1)
                    jumps = np.abs(np.diff(curve[m]))
                    rows.append(dict(**key,method=m,files=n,fpt=h,first_skip=start,
                                     trigger_jump=jumps[start-2],full_peak=jumps.max(),**values))
                    if m not in TESTED:
                        continue
                    changed = np.max(np.abs(q-paths["v5"]),axis=1)>1e-7
                    affected[m] = changed
                    assert not changed[~pre].any() and (q <= paths["v5"]+1e-7).all()
                    pos,neg = penalties(q-truth[:,None])
                    if m==V:
                        curve["changed_v52"] = changed
                        curve["changed_v51"] = affected["v51"]
                    for phase,mask in (("health",t<=h),("degradation",t>h)):
                        sub = pre & mask
                        first = np.flatnonzero(sub & changed)
                        missed = sub & (curve["limit_strength"]==0)
                        effects.append(dict(**key,method=m,phase=phase,files=int(sub.sum()),
                            changed=int((changed & sub).sum()), missed=int(missed.sum()),
                            newly_changed=int((missed & changed).sum()),
                            first=int(first[0]+1) if len(first) else np.nan,
                            delta_over=(pos-pos0)[mask].mean(),delta_under=(neg-neg0)[mask].mean(),
                            delta_mae=(np.abs(q-truth[:,None])-np.abs(paths["v5"]-truth[:,None]))[mask].mean()))
                for lo,hi in [("raw5",V),(V,"raw2"),("raw2","raw1"),("raw1","v51"),("smooth3","v51")]:
                    assert not (affected[lo] & ~affected[hi]).any()
                curves.append(pd.DataFrame(curve))
    raw = pd.DataFrame(rows)
    assert len(raw)==30*len(METHODS) and not raw.duplicated(KEY+["method"]).any()
    assert np.isfinite(raw[MET]).all().all()
    return raw,pd.DataFrame(checks),pd.DataFrame(effects),pd.concat(curves,ignore_index=True)


def transitions(curves):
    events = []
    for _, g in curves.groupby(KEY):
        mask = g.file < g.first_skip
        pre = g[mask].copy()
        active = pre.raw_count >= 3
        previous = active.shift(fill_value=False)
        pre["event"] = np.select([active & ~previous, ~active & previous],["on","reset"],default="none")
        pre["phase"] = np.where(pre.file<=pre.fpt,"health","degradation")
        for name in ["v5","v51",V]:
            pre["jump_"+name] = pre[name].diff().abs()
        pre["delta_jump"] = pre.jump_v52-pre.jump_v51
        events.append(pre[pre.event!="none"])
    return pd.concat(events,ignore_index=True)


def report(raw,checks,effects,curves):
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
    criteria = base.audit.decide(checks,seed_diff[seed_diff.reference==SO],summary,omit,
                                candidate=V,replay_tolerance=3e-7)
    vs = pairs[pairs.reference=="v5"].set_index(KEY)
    for phase,k,ref in (("health","delta_mae","health_mae"),("degradation","delta_over","degrad_over"),
                        ("degradation","delta_under","degrad_under")):
        x = effects[(effects.phase==phase)&(effects.method==V)].set_index(KEY)[k]
        np.testing.assert_allclose(vs.loc[x.index,ref],x,atol=1e-10,rtol=0)
    fields = ["files","changed","missed","newly_changed"]
    agg = effects.groupby(["fold","phase","method"])[fields].sum().reset_index()
    combined = effects.groupby(["phase","method"])[fields].sum().reset_index().assign(fold="both")
    count = pd.concat([agg,combined],ignore_index=True)
    count["rate"] = count.changed/count.files.replace(0,np.nan)
    agg_ref = pd.read_csv(live.prior.OUT/"changes.csv").groupby(["fold","phase"])[["files","changed"]].sum()
    pd.testing.assert_frame_equal(agg[agg.method=="v51"].set_index(["fold","phase"])[["files","changed"]]
                                  .sort_index(),agg_ref.sort_index())
    for name,data in dict(per_seed=raw,per_bearing=per,fold_seed=seeds,summary=summary,
                          paired=pairs,paired_seed=seed_diff,paired_bearing=bearing_diff,
                          omissions=omit,criteria_check=criteria,replay_check=checks,
                          effects=effects,counts=count,curves=curves,transitions=transitions(curves)).items():
        data.to_csv(OUT/f"{name}.csv",index=False)
    print(summary[summary.method.isin([SO,"v4_10","v5",*TESTED])][[
          "fold","method","health_mae","degrad_rmse","rmse","degrad_score","degrad_over",
          "over_010","peak10","trigger_jump","full_peak"]].round(6).to_string(index=False))
    print(criteria[~criteria.passed].to_string(index=False))


if __name__=="__main__":
    report(*evaluate())
