"""Offline screen of age and sustained drift on archived v6.4 decisions."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("outputs/results/task_a/source_loco")
OUT = ROOT/"v65"
KEY = ["fold","bearing","seed"]


def screen():
    curves = pd.read_csv(ROOT/"v64/curves.csv")
    assert set(curves.bearing)=={f"Bearing{c}_{j}" for c in (1,2) for j in range(1,6)}
    parts = []
    for _,g in curves.groupby(KEY):
        g = g.sort_values("file").copy()
        quiet = (g.file>3)&(g.clock==0)&(g["drop"]<=.02)
        g["age"] = g.file-g.file.where(quiet).ffill().shift()
        drift = ((g.mean_z-1)/2).clip(0,1).where((g.file>3)&(g.clock==0),0)
        g["run"] = drift.gt(0).groupby(drift.eq(0).cumsum()).cumsum()
        g["dose"] = drift.groupby(drift.eq(0).cumsum()).cumsum()
        parts.append(g[KEY+["file","age","run","dose","mean_z"]])
    old = pd.read_csv(ROOT/"v64/actions.csv")
    x = old[(old.stage=="before")&old.changed].merge(pd.concat(parts),on=KEY+["file"],validate="1:1")
    assert len(x)==328 and x.age.notna().all()
    x["stale"] = x.age>=9
    x["persistent"] = x.run>=3
    OUT.mkdir(exist_ok=True)
    x.to_csv(OUT/"screen.csv",index=False)
    result = x.groupby(["stale","persistent","phase"]).agg(files=("file","size"),
        bearings=("bearing","nunique"),worse=("worse","sum"),better=("better","sum"),
        extra=("extra_high","sum"))
    result.to_csv(OUT/"screen_counts.csv")
    print(result.to_string())


if __name__=="__main__":
    screen()
