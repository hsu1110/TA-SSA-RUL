"""Offline study of protracted pre-stop drift in the v5.2 source folds."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("outputs/results/task_a/source_loco")
OUT = ROOT/"v53"
KEY = ["fold","bearing","seed"]


def diagnose():
    g = pd.read_csv(ROOT/"v52"/"curves.csv").sort_values(KEY+["file"])
    assert set(g.fold)=={"c1_to_c2","c2_to_c1"} and set(g.seed)=={42,123,2026}
    assert g.groupby(KEY).ngroups==30
    rows, runs = [], []
    for key,x in g.groupby(KEY):
        ids = dict(zip(KEY,key))
        assert np.array_equal(x.file,np.arange(1,len(x)+1))
        h = int(x.fpt.iloc[0])
        cutoff = int(x.first_skip.iloc[0])
        pre = x[(x.file<cutoff)&(x.file>3)]
        health = pre[pre.file<=h]
        long = health[health.raw_count>=10]
        affected = long[long.changed_v52]
        rows.append(dict(**ids,fpt=h,stop=cutoff,health_pre=len(health),peak_run=health.raw_count.max(),
                         changed=health.changed_v52.sum(),long_files=len(long),long_changed=len(affected),
                         long_mae_contribution=(affected.v5-affected.v52).sum()/h,
                         total_mae_increase=(health.v5-health.v52).sum()/h))
        active = health[health.raw_count>0]
        for _,r in active.groupby(active.file-active.raw_count):
            if len(r)<10:
                continue
            runs.append(dict(**ids,start=int(r.file.min()),end=int(r.file.max()),length=len(r),
                             mean_z=r.z.mean(),sd_z=r.z.std(),slope10=10*np.polyfit(r.file,r.z,1)[0],
                             tail_minus_head=r.z.tail(3).mean()-r.z.head(3).mean(),
                             source_change=r.source_level.tail(3).mean()-r.source_level.head(3).mean(),
                             mean_drop=r["drop"].mean(),median_z=r.z.median()))
    streams = pd.DataFrame(rows)
    segments = pd.DataFrame(runs)
    assert streams.changed.sum()==693 and streams.long_changed.sum()==441
    by = streams.groupby(["fold","bearing"]).agg(peak_run=("peak_run","max"),
             changed=("changed","sum"),long_files=("long_files","sum"),long_changed=("long_changed","sum"),
             long_mae=("long_mae_contribution","mean"),total_mae=("total_mae_increase","mean"))
    OUT.mkdir(exist_ok=True)
    streams.to_csv(OUT/"drift_streams.csv",index=False)
    segments.to_csv(OUT/"drift_runs.csv",index=False)
    by.to_csv(OUT/"drift_bearings.csv")
    print(by.round(6).to_string())
    print(segments.groupby("fold").length.agg(["size","sum","median","max"]))
    print(segments.describe().round(3).to_string())
    print(segments.nlargest(5,"length").round(4).to_string(index=False))
    print("Late-in-run share of additional MAE",by.long_mae.sum()/by.total_mae.sum())
    sub = g[(g.file<g.first_skip)&(g.file>3)&g.changed_v52]
    for label,part in [("long health",sub[(sub.file<=sub.fpt)&(sub.raw_count>=10)]),
                       ("degradation",sub[sub.file>sub.fpt])]:
        print(label,len(part),part[["z","mean_z","drop","source_level"]].median().to_dict(),
              "drop <= .02",int((part["drop"]<=.02).sum()))


if __name__=="__main__":
    diagnose()
