"""Offline screen of archived v6.2 positive gaps, without evaluating a new rule."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("outputs/results/task_a/source_loco")
OUT = ROOT/"v63"
KEY = ["fold","bearing","seed"]


def screen():
    data = pd.read_csv(ROOT/"v62/curves.csv")
    assert set(data.bearing)=={f"Bearing{c}_{j}" for c in (1,2) for j in range(1,6)}
    parts = []
    for key,g in data.groupby(KEY):
        g = g.sort_values("file").copy()
        with np.load(Path("data/processed/loco_v62")/f"{key[1]}_{key[2]}.npz") as a:
            assert a["methods"][-1]=="v62" and a["methods"][0]=="Source-Only"
            src,base = a["pred"][[0,-1]].astype(float).clip(0,1)
        y = g.truth.to_numpy()[:,None]
        g["gain"] = ((base-y)**2-(np.minimum(base,src)-y)**2).mean(axis=1)
        g["help"] = g.gain>1e-10
        g["harm"] = g.gain< -1e-10
        g["gap"] = (base-src).mean(axis=1)
        g["stage"] = np.where(g.file<g.first_skip,"before","handoff")
        g["phase"] = np.where(g.file<=g.fpt,"health","degradation")
        g["band"] = np.select([g.source_level<=.6,g["drop"]<=.02],["low","weak"],default="decline")
        parts.append(g.loc[(g.file>3)&(g.clock<1)&(g.gap>0),
                           KEY+["file","stage","phase","band","gap","source_level","drop","gain","help","harm"]])
    df = pd.concat(parts,ignore_index=True)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT/"screen.csv",index=False)
    agg = df.groupby(["stage","band","phase"]).agg(files=("file","size"),help=("help","sum"),
                                                  harm=("harm","sum"),sum_gain=("gain","sum"))
    agg.to_csv(OUT/"screen_counts.csv")
    print(agg)


if __name__=="__main__":
    screen()
