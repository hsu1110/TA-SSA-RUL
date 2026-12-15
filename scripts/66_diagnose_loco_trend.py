"""Screen pre-stop weak-protection opportunities using only archived v6.1 runs."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("outputs/results/task_a/source_loco")
OUT = ROOT/"v62"
KEY = ["fold","bearing","seed"]


def screen():
    parts = []
    curves = pd.read_csv(ROOT/"v61/curves.csv")
    assert curves.bearing.str.match(r"^Bearing[12]_[1-5]$").all()
    for keys,g in curves.groupby(KEY):
        g = g.sort_values("file").copy()
        with np.load(Path("data/processed/loco_v61")/f"{keys[1]}_{keys[2]}.npz") as a:
            pred = dict(zip(a["methods"],a["pred"].astype(float).clip(0,1),strict=True))
        truth = g.truth.to_numpy()[:,None]
        base,reset = pred["v61"],pred["reset_only"]
        g["gain_mse"] = ((base-truth)**2-(reset-truth)**2).mean(axis=1)
        g["help"] = g.gain_mse>1e-10
        g["harm"] = g.gain_mse< -1e-10
        g["phase"] = np.where(g.file<=g.fpt,"health","degradation")
        g["since_fpt"] = g.file-g.fpt
        g["drift"] = g.mean_z>1
        g["trend"] = (g.file>=7)&(g.source_level.diff().lt(0).rolling(3).sum()==3)
        g["fall"] = g.source_level.shift(3)-g.source_level
        g["both"] = g.drift&g.trend
        eligible = (base-reset).max(axis=1)>1e-7
        assert (g.file[eligible]<g.first_skip[eligible]).all()
        parts.append(g.loc[eligible,KEY+["file","phase","since_fpt","mean_z","fall","drift",
                                       "trend","both","gain_mse","help","harm"]])
    df = pd.concat(parts,ignore_index=True)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT/"trend_screen.csv",index=False)
    groups = pd.concat([df.assign(rule="eligible")]+[df[df[k]].assign(rule=k)
                                                    for k in ("drift","trend","both")])
    counts = groups.groupby(["fold","rule","phase"]).agg(
        files=("file","size"),help=("help","sum"),harm=("harm","sum"))
    counts.to_csv(OUT/"trend_counts.csv")
    print(counts)
    print(df[df.both].head(12).to_string(index=False))


if __name__=="__main__":
    screen()
