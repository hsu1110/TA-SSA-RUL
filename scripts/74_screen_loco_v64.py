"""Inspect historical gap and residual lead using archived v6.3 decisions."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("outputs/results/task_a/source_loco")
OUT = ROOT/"v64"
KEY = ["fold","bearing","seed"]


def screen():
    curves = pd.read_csv(ROOT/"v63/curves.csv")
    assert set(curves.bearing)=={f"Bearing{c}_{j}" for c in (1,2) for j in range(1,6)}
    parts = []
    for _,g in curves.groupby(KEY):
        g = g.sort_values("file").copy()
        # At least three past small-drop samples, up to three calibration spans.
        quiet = (g.file>3)&(g.clock==0)&(g["drop"]<=.02)
        ref = g.loc[quiet,"gap63"].rolling(9,min_periods=3).median().clip(lower=0)
        g["prior_gap"] = ref.reindex(g.index).ffill().shift()
        g["excess"] = g.gap63-g.prior_gap
        g["lead"] = g.clock63-g.clock
        g["group"] = np.select(
            [g.clock>0,g.prior_gap.isna(),g.excess<=0,g.excess<=.02],
            ["residual","no_history","within","extra_0_02"],default="extra_gt_02")
        parts.append(g[KEY+["file","gap63","prior_gap","excess","lead","risk63","group"]])
    lookup = pd.concat(parts)
    old = pd.read_csv(ROOT/"v63/actions.csv")
    x = old.loc[old.changed,KEY+["file","phase","stage","better","worse","avoided_high"]]
    x = x.merge(lookup,on=KEY+["file"],validate="1:1")
    x = x[(x.stage=="before")|((x.risk63==0)&(x.lead>0))]
    OUT.mkdir(exist_ok=True)
    x.to_csv(OUT/"screen.csv",index=False)
    result = x.groupby(["stage","phase","group"]).agg(files=("file","size"),
        better=("better","sum"),worse=("worse","sum"),avoided=("avoided_high","sum"))
    result.to_csv(OUT/"screen_counts.csv")
    print(result)


if __name__=="__main__":
    screen()
