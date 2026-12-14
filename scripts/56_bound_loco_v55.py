"""Offline lower bound only. Project the label into each allowed post-stop interval."""
from importlib import import_module

import numpy as np
import pandas as pd

sc = import_module("54_score_loco_v55")
from src.utils.rul_robustness import scores

OUT = sc.OUT
FIELDS = ["health_mae","degrad_rmse","rmse","degrad_over","degrad_score"]


def main():
    data = pd.read_csv(OUT/"per_seed.csv")
    rows, diagnostics = [],[]
    for keys,frame in data.groupby(sc.KEY):
        x = frame.set_index("method")
        h,k = int(x.at["v54","fpt"]),int(x.at["v54","first_skip"])
        with np.load(sc.live.CACHE/f"{keys[1]}_{keys[2]}.npz") as a:
            streams = dict(zip(sc.live.METHODS,a["pred"].astype(float).clip(0,1),strict=True))
        b,s = streams["v54"],streams["Source-Only"]
        n = len(b)
        truth = np.minimum(1.,(n-np.arange(1,n+1))/(n-h))[:,None]
        lo = np.minimum(b,s)
        lo[:k-1] = b[:k-1]
        oracle = np.clip(truth,lo,b)
        np.testing.assert_array_equal(oracle[:k-1],b[:k-1])
        result = scores(oracle,h,k)
        for method in ("v54","v55","no_level","pos_now"):
            path = streams[method]
            assert np.all(path>=lo-3e-7) and np.all(path<=b+3e-7)
            assert all(result[f]<=x.at[method,f]+1e-7 for f in FIELDS)
        def record(values):
            return dict(zip(sc.KEY,keys,strict=True),
                        **{f:values[f] for f in FIELDS},
                        **{"delta_"+f:values[f]-x.at["Source-Only",f] for f in FIELDS})
        rows.append(record(result))
        # Exploratory diagnostic only. Keep calibration, model and stop indices fixed.
        t = np.arange(1,n+1)
        for scope,mask in (("pre_only",(t>3)&(t<k)),("post_only",t>=k),("both",t>3)):
            lower = np.where(mask[:,None],np.minimum(b,s),b)
            projected = np.clip(truth,lower,b)
            if scope=="post_only":
                np.testing.assert_array_equal(projected,oracle)
            diagnostics.append(dict(scope=scope,**record(scores(projected,h,k))))
    out = pd.DataFrame(rows)
    assert len(out)==30
    out.to_csv(OUT/"offline_bound.csv",index=False)
    all_scopes = pd.DataFrame(diagnostics)
    all_scopes.to_csv(OUT/"offline_scopes.csv",index=False)
    print(all_scopes.groupby(["fold","scope"]).mean(numeric_only=True).drop(columns="seed").to_string())


if __name__=="__main__":
    main()
