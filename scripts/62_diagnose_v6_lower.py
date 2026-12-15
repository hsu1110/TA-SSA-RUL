"""Separate the actual effect of v6 lowering from v6 raising on the same windows."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("outputs/results/task_a/source_loco")
OUT = ROOT/"v61"
KEY = ["fold","bearing","seed"]


def main():
    curves = pd.read_csv(ROOT/"v6/curves.csv")
    assert set(curves.bearing)=={f"Bearing{i}_{j}" for i in (1,2) for j in range(1,6)}
    parts = []
    for keys,g in curves.groupby(KEY):
        g = g.sort_values("file")
        with np.load(Path("data/processed/loco_v6")/f"{keys[1]}_{keys[2]}.npz") as a:
            streams = dict(zip(a["methods"],a["pred"].astype(float).clip(0,1),strict=True))
        b,x = streams["raise_only"],streams["v6"]
        np.testing.assert_allclose(x.mean(axis=1),g.v6,rtol=0,atol=1e-12)
        truth = g.truth.to_numpy()[:,None]
        feat = g[KEY+["file","source_level","drop","mean_z","positive_evidence","lower_weight",
                      "signed_gap","v6","truth","fpt","first_skip"]].copy()
        feat["fall"] = -g.source_level.diff().fillna(0.)
        feat["change3"] = g.source_level.shift(3)-g.source_level
        feat["consecutive"] = (g.positive_evidence>0).groupby((g.positive_evidence<=0).cumsum()).cumsum()
        feat["phase"] = np.where(g.file<=g.fpt,"health","degradation")
        feat["stage"] = np.where(g.file<g.first_skip,"before","handoff")
        feat["lowered"] = (b-x).max(axis=1)>1e-7
        feat["magnitude"] = (b-x).mean(axis=1)
        feat["cost"] = ((x-truth)**2-(b-truth)**2).mean(axis=1)
        feat["worse"] = feat.lowered&(feat.cost>1e-10)
        feat["better"] = feat.lowered&(feat.cost< -1e-10)
        feat["regime"] = np.select([feat.positive_evidence==0,feat.consecutive==1,
                                    feat.lower_weight>feat.positive_evidence],
                                   ["residual","first","fading"],default="ongoing")
        parts.append(feat[(g.file>3)&(g.clock<1)])
    data = pd.concat(parts,ignore_index=True)
    assert len(data)==1992
    OUT.mkdir(parents=True,exist_ok=True)
    data.to_csv(OUT/"diagnosis.csv",index=False)
    out = data[data.lowered].groupby(["fold","phase","regime"])[
        ["lowered","better","worse","magnitude","cost"]].sum()
    out.to_csv(OUT/"diagnosis_summary.csv")
    print(out.to_string())


if __name__=="__main__":
    main()
