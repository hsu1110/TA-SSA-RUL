"""Offline labels, causal features. No fitting on a held-out bearing or fold."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path("outputs/results/task_a/source_loco")
OUT = ROOT/"v6"
KEY = ["fold","bearing","seed"]
FEATURES = ["signed_gap","negative_gap","gap_below_zero","uplift","source_level","drop","mean_z","rise3","stop","run","moderate",
            "guard","evidence6"]


def features(g):
    # This block uses only present/past model readouts and frozen-encoder diagnostics.
    g = g.copy()
    g["negative_gap"] = -g.signed_gap
    g["gap_below_zero"] = (g.signed_gap<0).astype(int)
    g["stop"] = (g.clock>0).astype(int)
    g["rise3"] = g.mean_z.diff(3).fillna(0.)
    above = (g.mean_z>1)&(g.file>3)
    g["run"] = above.groupby((~above).cumsum()).cumsum()
    g["moderate"] = (g["drop"]/.02).clip(0,1)*((.12-g["drop"])/.04).clip(0,1)
    g["guard"] = ((g.source_level-.6)/.2).clip(0,1)
    g["evidence6"] = g.guard*g.moderate*((g.mean_z-1)/2).clip(0,1)
    return g


def measure(data,scope):
    y = data.harmful.astype(int)
    rows = []
    for name in FEATURES:
        x = data[name]
        good = y.nunique()==2
        rows.append(dict(scope=scope,feature=name,files=len(y),positives=int(y.sum()),prevalence=y.mean(),
                         auroc=roc_auc_score(y,x) if good else np.nan,
                         ap=average_precision_score(y,x) if good else np.nan))
    return rows


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    archive = pd.read_csv(ROOT/"v55"/"curves.csv")
    rows = []
    assert set(archive.bearing)=={f"Bearing{i}_{j}" for i in [1,2] for j in range(1,6)}
    for (_,b,seed),g in archive.groupby(KEY):
        g = g.sort_values("file")
        assert np.array_equal(g.file,np.arange(1,len(g)+1))
        with np.load(Path("data/processed/loco_v55")/f"{b}_{seed}.npz") as a:
            streams = dict(zip(a["methods"],a["pred"].astype(float).clip(0,1),strict=True))
            src,base = streams["Source-Only"],streams["v54"]
            np.testing.assert_allclose(base.mean(axis=1),g.v54,atol=1e-12,rtol=0)
        x = features(g[KEY+["file","source_level","drop","signed_gap","clock","mean_z"]])
        floor = np.minimum(base,src)
        x["uplift"] = (base-floor).mean(axis=1)
        # Labels for diagnostics are added only after features have been computed.
        truth = g.truth.to_numpy()[:,None]
        x["delta_mse"] = ((base-truth)**2-(floor-truth)**2).mean(axis=1)
        x["vs_source"] = ((base-truth)**2-(src-truth)**2).mean(axis=1)
        x["harmful"] = x.delta_mse>1e-10
        x["phase"] = np.where(g.file<=g.fpt,"health","degradation")
        x["eligible"] = (x.file>3)&(x.clock<1)&(x.uplift>1e-7)
        rows.append(x)
    data = pd.concat(rows,ignore_index=True)
    data.to_csv(OUT/"risk_features.csv",index=False)
    active = data[data.eligible]
    # General negative transfer includes negative gaps as well as positive ones.
    general = data[(data.file>3)&(data.clock<1)].copy()
    general["harmful"] = general.vs_source>1e-10
    general_metrics = measure(general,"both")
    for fold,part in general.groupby("fold"):
        general_metrics.extend(measure(part,fold))
    pd.DataFrame(general_metrics).to_csv(OUT/"negative_transfer.csv",index=False)
    metrics = measure(active,"both")
    for col in ("fold","bearing","seed","stop","phase"):
        for key,part in active.groupby(col):
            metrics.extend(measure(part,f"{col}={key}"))
    for (fold,stop),part in active.groupby(["fold","stop"]):
        metrics.extend(measure(part,f"{fold}_stop{stop}"))
    for b in active.bearing.unique():
        metrics.extend(measure(active[active.bearing!=b],"omit_"+b))
    table = pd.DataFrame(metrics)
    table.to_csv(OUT/"risk_screen.csv",index=False)
    print(table.query("scope=='both'").to_string(index=False))
    print(table.query("feature=='evidence6' and not scope.str.startswith('omit')",engine="python").to_string(index=False))


if __name__=="__main__":
    main()
