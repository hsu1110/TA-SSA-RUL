"""Offline decomposition of source and adaptation errors on frozen Task A LOCO outputs."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.utils.rul_oracle import best_file_mix, project, rmse_contribution, split_cost
from src.utils.rul_robustness import scores, penalties

BASE = ROOT/"outputs/results/task_a/source_loco"
OUT = BASE/"error_budget"
CACHE = ROOT/"data/processed/loco_v65"
KEY = ["fold","bearing","seed"]
SO = "Source-Only"
REAL = (SO,"v2","v62","v63","v64","v65")
MET = ["health_mae","degrad_rmse","rmse","positive_mean","over_010","degrad_over",
       "degrad_under","degrad_score","peak10"]
SEEDS = [42,123,2026]


def check_close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-11)


def load_stream(row,ref):
    key = row.fold,row.bearing,row.seed
    path = CACHE/f"{row.bearing}_{row.seed}.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row.cache_sha256
    with np.load(path) as data:
        for field in KEY+["checkpoint_sha256","stats_sha256"]:
            assert data[field].item()==getattr(row,field)
        pred = dict(zip(data["methods"],data["pred"].astype(float),strict=True))
        f = dict(zip(data["inputs"],data["signals"].T,strict=True))
        stopped = data["trace"][:,4]==0
    h = int(ref.loc[key+("v65",),"fpt"])
    t = np.arange(1,row.files+1)
    start = int(np.flatnonzero(stopped)[0])+1
    assert start==ref.loc[key+("v65",),"first_skip"]
    assert np.array_equal(stopped,t>=start) and np.array_equal(stopped,f["clock"]>0)
    assert np.all(np.diff(f["clock"])>=0)
    assert all(pred[m].shape==(len(t),16) and np.isfinite(pred[m]).all() for m in REAL)
    y = np.minimum(1.,(len(t)-t)/(len(t)-h))
    return pred,f["clock"],h,start,t,y


def outputs(pred,clock,t,y):
    paths = {m:pred[m].clip(0,1) for m in REAL}
    s,r,p = (paths[m] for m in (SO,"v2","v65"))
    done = clock>=1
    active = (t>3)&~done
    handoff = (clock>0)&~done
    np.testing.assert_array_equal(p[done],s[done])
    assert np.all((p>=np.minimum(s,r))&(p<=np.maximum(s,r)))
    free = project(y[:,None],s,r)
    whole,weight = best_file_mix(pred[SO],pred["v2"],y)
    paths.update(back=project(y[:,None],s,p),handoff=np.where(handoff[:,None],free,p),
                 pre=np.where(((t>3)&(clock==0))[:,None],free,p),
                 post=np.where((clock>0)[:,None],free,p),
                 active=np.where(active[:,None],free,p),free=free,file=whole)
    def error(x):
        return (x-y[:,None])**2
    for left,right in [("free","post"),("post","handoff"),("active","pre"),("pre","v65"),
                       ("free","file"),("free","active"),("active","handoff"),
                       ("handoff","v65"),("back","v65"),("back",SO),("free","back")]:
        assert np.all(error(paths[left])<=error(paths[right])+1e-13)
    for m in (SO,"v2"):
        assert np.all(error(whole).sum(axis=1)<=error(paths[m]).sum(axis=1)+1e-11)
    return paths,weight


def attribution(paths,y,h):
    # All per-file terms below use the WHOLE stream's degradation denominator.
    es,er,ep,ef = [paths[m][h:]-y[h:,None] for m in (SO,"v2","v65","free")]
    n = es.size
    data = {}
    for name,fun in [("amount",lambda x:np.maximum(x,0)),
                     ("high",lambda x:(x>.1).astype(float)),
                     ("penalty",lambda x:penalties(x)[0])]:
        s,p = fun(es),fun(ep)
        shared,added,removed = split_cost(s,p)
        check_close(shared+added,p)
        check_close(shared+removed,s)
        for col,x in zip(("source","final","shared","added","removed"),(s,p,shared,added,removed)):
            data[name+"_"+col] = x.sum(axis=1)/n
            if name=="high":
                data["count_"+col] = x.sum(axis=1).astype(int)
    data["both_above"] = ((es>0)&(er>0)).sum(axis=1)/n
    data["both_below"] = ((es<0)&(er<0)).sum(axis=1)/n
    data["covered"] = (ef==0).sum(axis=1)/n
    check_close(sum(data[k].sum() for k in ("both_above","both_below","covered")),1.)
    data["both_high"] = ((es>.10)&(er>.10)).sum(axis=1)/n
    data["rmse_delta"] = rmse_contribution(ep,es).sum(axis=1)
    denom = n*(np.sqrt((ep**2).mean())+np.sqrt((es**2).mean()))
    for k,sign in (("over",1),("under",-1)):
        data[k+"_rmse_delta"] = (np.maximum(sign*ep,0)**2-np.maximum(sign*es,0)**2).sum(axis=1)/denom
        data[k+"_floor_mse"] = (np.maximum(sign*ef,0)**2).sum(axis=1)/n
    check_close(data["over_rmse_delta"]+data["under_rmse_delta"],data["rmse_delta"])
    for m in ("free","back"):
        data[m+"_gain"] = rmse_contribution(ep,paths[m][h:]-y[h:,None]).sum(axis=1)
    return pd.DataFrame(data)


def subsets(frame):
    yield "all",frame
    for key in ("bearing","seed"):
        for name in sorted(frame[key].unique()):
            yield "omit_"+str(name),frame[frame[key]!=name]
    nine = frame[frame.bearing!="Bearing2_4"]
    for seed in SEEDS:
        yield "omit_Bearing2_4_and_"+str(seed),nine[nine.seed!=seed]


def summarize(raw,fields,group):
    parts = []
    for omit,frame in subsets(raw):
        average = frame.groupby(["fold",group])[fields].mean().reset_index()
        balanced = average.groupby(group)[fields].mean().reset_index().assign(fold="balanced")
        pooled = frame.groupby(group)[fields].mean().reset_index().assign(fold="both")
        parts.append(pd.concat([pooled,balanced,average]).assign(sample=omit))
    return pd.concat(parts,ignore_index=True)


def main():
    OUT.mkdir(exist_ok=True)
    checks = pd.read_csv(BASE/"v65/replay_check.csv")
    expected = {(f"c{3-c}_to_c{c}",f"Bearing{c}_{i}",seed)
                for c in (1,2) for i in range(1,6) for seed in SEEDS}
    assert len(checks)==30 and set(checks[KEY].itertuples(index=False,name=None))==expected
    ref = pd.read_csv(BASE/"v65/per_seed.csv").set_index(KEY+["method"])
    rows,files,audits = [],[],[]
    for row in checks.itertuples():
        key = row.fold,row.bearing,row.seed
        meta = dict(zip(KEY,key,strict=True))
        pred,c,h,start,t,y = load_stream(row,ref)
        paths,w = outputs(pred,c,t,y)
        results = {}
        for m,x in paths.items():
            results[m] = scores(x,h,start)
            if m in REAL:
                old = ref.loc[key+(m,)]
                assert old.fpt==h and old.first_skip==start and old.files==len(t)
                check_close(list(results[m].values()),old[list(results[m])].to_numpy(dtype=float))
            rows.append(dict(**meta,method=m,**results[m]))
        a = attribution(paths,y,h)
        p,s = results["v65"],results[SO]
        for col,metric in (("amount","positive_mean"),("high","over_010"),("penalty","degrad_over")):
            check_close(a[col+"_final"].sum(),p[metric])
            check_close(a[col+"_source"].sum(),s[metric])
        check_close(a.rmse_delta.sum(),p["degrad_rmse"]-s["degrad_rmse"])
        check_close(a.free_gain.sum(),p["degrad_rmse"]-results["free"]["degrad_rmse"])
        check_close(a.both_high.sum(),results["free"]["over_010"])
        stage = np.select([t<start,c<1],["before","handoff"],default="source")
        files.append(a.assign(**meta,file=t[h:],fpt=h,first_skip=start,stage=stage[h:],
                              truth=y[h:],source=paths[SO][h:].mean(1),retained=paths["v2"][h:].mean(1),
                              final=paths["v65"][h:].mean(1),file_oracle_weight=w[h:]))
        audits.append(dict(**meta,cache_sha256=row.cache_sha256,files=len(t),degradation_files=len(a),
                           controls_verified=len(REAL),fpt=h,first_skip=start))
    raw = pd.DataFrame(rows)
    detail = pd.concat(files,ignore_index=True)
    cols = list(a.columns)
    index = pd.MultiIndex.from_tuples([(*k,stage) for k in sorted(expected)
                                      for stage in ("before","handoff","source")],names=KEY+["stage"])
    stages = detail.groupby(KEY+["stage"])[cols].sum().reindex(index,fill_value=0).reset_index()
    full = stages.groupby(KEY)[cols].sum().reset_index().assign(stage="all")
    stages = pd.concat([stages,full],ignore_index=True)
    assert len(raw)==390 and len(stages)==120 and not detail.duplicated(KEY+["file"]).any()
    summary = summarize(raw,MET,"method")
    differences = summary.set_index(["sample","fold","method"])[MET]
    source = differences.xs(SO,level="method")
    paired = pd.concat([(differences.xs(m,level="method")-source).reset_index().assign(method=m)
                        for m in paths if m!=SO],ignore_index=True)
    tables = dict(per_seed=raw,per_bearing=raw.groupby(["fold","bearing","method"])[MET].mean(),
                  summary=summary,versus_source=paired,checks=pd.DataFrame(audits),
                  by_file=detail,stage_stream=stages,attribution=summarize(stages,cols,"stage"),
                  attribution_bearing=full.groupby(["fold","bearing"])[cols].mean(),
                  counts=detail.groupby(["fold","bearing"])[[k for k in cols if k.startswith("count_")]].sum())
    for name,frame in tables.items():
        frame.to_csv(OUT/(name+".csv"),index=not isinstance(frame.index,pd.RangeIndex))
    print("Verified",len(audits),"source streams and",len(detail)*16,"degradation windows")


if __name__=="__main__":
    main()
