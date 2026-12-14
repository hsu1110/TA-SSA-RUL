"""Offline evaluation, keeping the original macro and asymmetric risk definitions."""
from importlib import import_module
import numpy as np
import pandas as pd

live = import_module("46_replay_loco_v53")
base = import_module("37_score_loco_v5")
from src.utils.rul_robustness import scores, penalties

OUT, METHODS = live.OUT, live.METHODS
KEY, V, SO = base.KEY, "v53", base.SO
MET = base.MET + ["trigger_jump","full_peak","pre_peak","pre_mean_jump","long_mae_contrib",
                  "health_mae_extra","health_changed","degrad_changed","long_changed","late_over"]


def evaluate(live=live,*,bidirectional=()):
    METHODS = live.METHODS
    fpts = pd.read_csv(live.fit.RESULTS/"source_fpt.csv").set_index("bearing")
    refs = pd.read_csv(live.prior.OUT/"per_seed.csv").set_index(KEY+["method"])
    rows, checks, events, curves = [], [], [], []
    for src in (1,2):
        cfg = live.fit.fold(src)
        fold = cfg["name"]
        selection = pd.read_csv(live.fit.OUT/fold/"selection.csv")
        assert selection.seed.tolist()==[42,123,2026]
        for rec in selection.itertuples():
            model, stats = live.fit.paths(cfg,rec.seed)
            assert live.fit.digest(model)==rec.checkpoint_sha256 and live.fit.digest(stats)==rec.stats_sha256
            for b in cfg["target_bearings"]:
                key = dict(fold=fold,bearing=b,seed=rec.seed)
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
                checks.append(dict(**key,trajectory_exact=True,max_abs_error=error,weight_error=werr,
                                   files=n,checkpoint_sha256=rec.checkpoint_sha256,stats_sha256=rec.stats_sha256,
                                   cache_sha256=live.fit.digest(live.CACHE/name)))
                curve = dict(**key,file=t,fpt=h,first_skip=start,truth=truth,
                             **dict(zip(live.SIGNALS,sig.T,strict=True)))
                count = curve["raw_count"]
                if METHODS[-1] not in bidirectional:
                    curve["effective_positive"] = curve["clock"]+(1-curve["clock"])*curve["weight_"+METHODS[-1]]
                active = count>=3
                prev = np.r_[False,active[:-1]]
                curve["event"] = np.select([pre & active & ~prev,pre & prev & ~active],
                                           ["on","reset"],default="none")
                long = pre & (t<=h) & (count>=10)
                paths = dict(zip(METHODS,pred.astype(float).clip(0,1),strict=True))
                v5 = paths["v5"]
                for m,p in zip(METHODS,pred,strict=True):
                    values = scores(p,h,start)
                    if m in live.prior.METHODS:
                        ref = refs.loc[(fold,b,rec.seed,m)]
                        np.testing.assert_allclose([values[k] for k in base.MET],ref[base.MET].astype(float),
                                                   rtol=0,atol=1e-12)
                    q = paths[m]
                    curve[m] = q.mean(axis=1)
                    jump = np.abs(np.diff(curve[m],prepend=curve[m][0]))
                    changed = (np.abs(q-v5).max(axis=1)>1e-7) & pre
                    if m in bidirectional:
                        lo,hi = paths["Source-Only"],paths["v54"]
                        assert (q>=np.minimum(lo,hi)-3e-7).all() and (q<=np.maximum(lo,hi)+3e-7).all()
                    elif m in METHODS[5:]:
                        assert (q<=v5+3e-7).all()
                    over = penalties(q-truth[:,None])[0]
                    rows.append(dict(**key,method=m,files=n,fpt=h,first_skip=start,
                           trigger_jump=jump[start-1],full_peak=jump.max(),pre_peak=jump[pre].max(),
                           pre_mean_jump=jump[1:start-1].mean(),
                           long_mae_contrib=(v5-q)[long].sum()/(h*16),
                           health_mae_extra=(v5-q)[:h].mean(),health_changed=int(changed[:h].sum()),
                           degrad_changed=int(changed[h:].sum()),long_changed=int(changed[long].sum()),
                           late_over=over[(~pre)&(t>h)].sum()/((n-h)*16),**values))
                    for i in np.flatnonzero(curve["event"]!="none"):
                        events.append(dict(**key,method=m,file=t[i],event=curve["event"][i],
                                           phase="health" if i<h else "degradation",jump=jump[i]))
                curves.append(pd.DataFrame(curve))
    raw = pd.DataFrame(rows)
    assert len(raw)==30*len(METHODS) and not raw.duplicated(KEY+["method"]).any()
    assert np.isfinite(raw[MET]).all().all()
    old = raw[raw.method=="v52"]
    assert old.long_changed.sum()==441 and old.health_changed.sum()==693
    np.testing.assert_allclose(old.set_index(KEY).long_mae_contrib.sort_index(),
        pd.read_csv(OUT/"drift_streams.csv").set_index(KEY).long_mae_contribution.sort_index(),atol=1e-10)
    return raw,pd.DataFrame(checks),pd.DataFrame(events),pd.concat(curves,ignore_index=True)


def report(raw,checks,events,curves,*,experiment=live,arms=("baseline","gradual"),
           parent="v51",comparison="v52",extra_fields=("health_mae","degrad_rmse")):
    OUT, METHODS = experiment.OUT, experiment.METHODS
    V = METHODS[-1]
    per = raw.groupby(["fold","bearing","method"])[MET].mean().reset_index()
    seeds = raw.groupby(["fold","seed","method"])[MET].mean().reset_index()
    both = seeds.groupby(["seed","method"])[MET].mean().reset_index().assign(fold="both")
    seeds = pd.concat([seeds,both],ignore_index=True)
    by = seeds.groupby(["fold","method"])[MET]
    summary = by.mean().join(by.std().add_suffix("_sd")).reset_index()
    def deltas(data,keys):
        values = data.set_index(keys+["method"])[MET]
        return pd.concat([(values.xs(V,level="method")-values.xs(ref,level="method"))
                          .reset_index().assign(reference=ref,method=V) for ref in METHODS[:-1]])
    paired = deltas(raw,KEY)
    sd = deltas(seeds,["fold","seed"])
    bd = deltas(per,["fold","bearing"])
    omit = pd.concat([base.audit.omissions(paired[paired.reference==ref],ref) for ref in METHODS[:-1]])
    criteria = base.audit.decide(checks,sd[sd.reference==SO],summary,omit,
                                candidate=V,replay_tolerance=3e-7)
    counts = raw[raw.method.isin(METHODS[4:])].groupby(["fold","method"])[
        ["health_changed","degrad_changed","long_changed"]].sum().reset_index()
    counts = pd.concat([counts,counts.groupby("method").sum(numeric_only=True).reset_index().assign(fold="both")])
    ab = summary.set_index(["fold","method"])[MET]
    mech = []
    for m,ref in ([(arm,parent) for arm in arms]+[(V,arm) for arm in arms]+[(V,parent)]):
        mech.append((ab.xs(m,level="method")-ab.xs(ref,level="method")).reset_index().assign(method=m,reference=ref))
    checks_extra = []
    for fold in ("c1_to_c2","c2_to_c1"):
        targets = [(comparison,k) for k in extra_fields]
        if fold=="c2_to_c1":
            targets.append(("v51","degrad_over"))
        for ref,k in targets:
            d = ab.loc[(fold,V),k]-ab.loc[(fold,ref),k]
            checks_extra.append(dict(fold=fold,reference=ref,metric=k,delta=d,passed=d<=1e-7))
    for name,data in dict(per_seed=raw,per_bearing=per,fold_seed=seeds,summary=summary,
                          paired=paired,paired_seed=sd,paired_bearing=bd,omissions=omit,
                          criteria_check=criteria,extra_check=pd.DataFrame(checks_extra),replay_check=checks,
                          transitions=events,counts=counts,curves=curves,ablations=pd.concat(mech)).items():
        data.to_csv(OUT/f"{name}.csv",index=False)
    print(summary[~summary.method.isin(["v2","v4_1"])][[
        "fold","method","health_mae","degrad_rmse","rmse","degrad_score","degrad_over",
        "over_010","peak10","trigger_jump","full_peak","pre_peak"]].round(6).to_string(index=False))
    print(criteria[~criteria.passed].to_string(index=False))
    print(pd.DataFrame(checks_extra).to_string(index=False))


if __name__=="__main__":
    report(*evaluate())
