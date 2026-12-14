"""Score v5.5 on the same windows and trace changes during v5.4's handoff."""
from importlib import import_module

import numpy as np
import pandas as pd

live = import_module("53_replay_loco_v55")
old = import_module("51_score_loco_v54")
common = old.common
OUT,KEY = live.OUT,common.KEY


def handoffs(curves):
    rows = []
    for keys,g in curves.groupby(KEY):
        with np.load(live.CACHE/f"{keys[1]}_{keys[2]}.npz") as data:
            paths = dict(zip(live.METHODS,data["pred"].astype(float).clip(0,1),strict=True))
        k = int(g.first_skip.iloc[0])
        stop = g.file.to_numpy()>=k
        health = g.file.to_numpy()<=g.fpt.to_numpy()
        original = g.clock.to_numpy()
        for m,c in [("v54",original),("no_level",g.clock_no_level.to_numpy()),
                    ("pos_now",stop.astype(float)),("v55",g.clock_v55.to_numpy())]:
            assert np.all(np.diff(c)>=0) and c[-1]==1 and (c[~stop]==0).all()
            duration = int(np.flatnonzero(c==1)[0])+2-k
            change = (np.abs(paths[m]-paths["v54"])>1e-7).any(axis=1)
            assert not change[~stop|(original==1)].any()
            t = g.truth.to_numpy()[:,None]
            delta = np.abs(paths[m]-t)-np.abs(paths["v54"]-t)
            rows.append(dict(zip(KEY,keys,strict=True),method=m,first_skip=k,fpt=int(g.fpt.iloc[0]),
                      positive_steps=duration,initial_clock=c[k-1],gap=g.signed_gap.iloc[k-1],
                      changed_health=int((change&health).sum()),changed_degrad=int((change&~health).sum()),
                      lower_degrad_mae=int((change&~health&(delta.mean(axis=1)<-1e-7)).sum()),
                      higher_degrad_mae=int((change&~health&(delta.mean(axis=1)>1e-7)).sum())))
    pd.DataFrame(rows).to_csv(OUT/"handoffs.csv",index=False)


if __name__=="__main__":
    raw,checks,events,curves = common.evaluate(live)
    curves["effective_v54"] = curves.effective_positive
    curves["effective_positive"] = curves.clock_v55+(1-curves.clock_v55)*curves.weight_v55
    handoffs(curves)
    old.split_risk(raw,curves,experiment=live,reference="v54")
    common.report(raw,checks,events,curves,experiment=live,arms=("no_level","pos_now"),
                  parent="v54",comparison="v54",
                  extra_fields=("health_mae","degrad_rmse","rmse","peak10","degrad_over"))
