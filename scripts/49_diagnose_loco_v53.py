"""Offline, label-assisted attribution only. Excluded from every method selection."""
from importlib import import_module
import numpy as np
import pandas as pd

sc = import_module("47_score_loco_v53")
from src.utils.rul_robustness import scores

OUT = sc.OUT


def diagnose():
    rows = []
    for record in pd.read_csv(OUT/"replay_check.csv").itertuples():
        path = sc.live.CACHE/f"{record.bearing}_{record.seed}.npz"
        assert sc.live.fit.digest(path)==record.cache_sha256
        with np.load(path) as a:
            pred = dict(zip(sc.METHODS,a["pred"],strict=True))
            s = dict(zip(sc.live.SIGNALS,a["signals"].T,strict=True))
            start = np.flatnonzero(a["trace"][:,4]==0)[0]+1
        n = len(pred["v53"])
        h = int(pd.read_csv(sc.live.fit.RESULTS/"source_fpt.csv").set_index("bearing").at[record.bearing,"fpt"])
        pre_degrad = (np.arange(n)>=h)&(np.arange(n)<start-1)
        allowed = pre_degrad & (s["update_allowed"]>0)
        # Hold b at the value produced by the last healthy file. Preserve EMA state.
        frozen = pred["v53"].copy()
        b = s["offset_after"][h-1]
        prev = s["smooth_extra"][h-1]
        for i in np.flatnonzero(pre_degrad):
            q = np.clip((s["drop"][i]-.02)/.10,0.,1.)
            d = np.clip((s["mean_z"][i]-b*(1-q)-1)/2,0.,1.)
            r = s["limit_strength"][i]
            prev = .5*(prev+max(0.,s["source_level"][i]*d-r))
            weight = np.float32(min(1.,r+prev))
            p = pred["v2"][i]
            frozen[i] = p-weight*np.maximum(p-pred["Source-Only"][i],0.)
        np.testing.assert_array_equal(frozen[~pre_degrad],pred["v53"][~pre_degrad])
        if not allowed.any():
            np.testing.assert_allclose(frozen,pred["v53"],rtol=0,atol=2e-7)
        row = dict(fold=record.fold,bearing=record.bearing,seed=record.seed,fpt=h,first_skip=start,
                   degrad_before_stop=pre_degrad.sum(),updates=allowed.sum(),
                   increases=(allowed&(s["offset_after"]>s["offset"])).sum(),offset_at_fpt=b)
        for m,p in (("v52",pred["v52"]),("v53",pred["v53"]),("oracle_freeze",frozen)):
            values = scores(p,h,start)
            for k in ("degrad_rmse","degrad_over","over_010","rmse"):
                row[m+"_"+k] = values[k]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"offline_freeze.csv",index=False)
    print(df.groupby("fold").mean(numeric_only=True).T.round(7))
    print(df.groupby("bearing")[["updates","v52_degrad_over","v53_degrad_over","oracle_freeze_degrad_over"]]
          .mean().round(7).to_string())


if __name__=="__main__":
    diagnose()
