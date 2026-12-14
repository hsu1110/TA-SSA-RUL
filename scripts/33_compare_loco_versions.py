"""Rescore archived Task A source-fold trajectories with one offline evaluator."""
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

check = import_module("31_recheck_v410")
extra = import_module("32_complete_loco_controls")
fit, OUT = check.fit, check.OUT
from src.utils.rul_robustness import scores

ROOT = fit.OUT
DATA = Path("data/processed")
KEY = ["fold", "bearing", "seed"]
SO = "Source-Only"
CAND = "v4_10"
MAP = {"TA-SSA v1": "v1", "TA-SSA v2": "v2", "Hard gate": "hard", "source": SO,
       "loss": "v1", "none": "no_gate", "lr": "lr_gate", "all_life_anchor": "life",
       "hard_gate": "hard", "adaptive_monitor": "monitor", "healthy_kl": "kl"}
METRICS = ["health_mae", "degrad_rmse", "rmse", "mae", "asymmetric_score", "health_score",
           "degrad_score", "degrad_over", "degrad_under", "bias", "positive_mean", "over_rate",
           "over_010", "peak10", "top_1pct_share"]
FALLBACK = {"v2": "v4_1", **{m: "back_"+m for m in ("v31_10", "delay_10", "v31_1")}}
PROBES = ["after3", "ten", "capped", "pc_restore", *list(FALLBACK.values())[1:]]


def read_stream(fold, bearing, row, h, digest, controls):
    name = f"{bearing}_{row.seed}.npz"
    pred = {}

    def verify(a):
        for k in ("checkpoint_sha256", "stats_sha256", "seed"):
            assert a[k].item() == getattr(row, k)
        assert a["bearing"].item() == bearing
        if "fold" in a:
            assert a["fold"].item() == fold

    def add(m, p):
        m = MAP.get(m, m)
        if m in pred:
            np.testing.assert_array_equal(p, pred[m])
        pred[m] = p

    with np.load(ROOT/fold/"replays"/name) as old:
        verify(old)
        assert old["trace_methods"][-1] == "TA-SSA v2" and old["columns"][4] == "steps"
        skip = old["traces"][-1, :, 4] == 0
        np.testing.assert_array_equal(skip, np.maximum.accumulate(skip))
        for m, p in zip(old["methods"], old["predictions"], strict=True):
            add(m, p)
    for family in ["v3", "v31", "v4", "v41"] + (["controls"] if controls else []):
        path = DATA/("loco_"+family)/name
        if family == "v4":
            assert fit.digest(path) == digest
        with np.load(path) as a:
            verify(a)
            methods = [f"v3_{i}" for i in a["strengths"]] if family == "v3" else a["methods"].tolist()
            if family == "controls":
                assert methods == extra.METHODS
            for m, p in zip(methods, a["pred"], strict=True):
                add(m, p)
            if family == "v31":
                add("positive_10", pred["v31_10" if a["offsets"][0] >= 0 else "delay_10"])
    for m, new in FALLBACK.items():
        add(new, np.where(skip[:, None], pred[SO], pred[m]))
    with np.load(DATA/"loco_diagnostics"/name) as a:
        assert a["checkpoint"].item() == row.checkpoint_sha256 and a["stats"].item() == row.stats_sha256
        assert a["fpt"].item() == h
        for m in ("source", "v2", "after3", "ten", "capped"):
            add(m, a[m])
        projected = (a["v2_pc"].astype(float)-a["source_pc"].astype(float)) @ a["readout"].astype(float)
        add("pc_restore", a["v2"].astype(float)-projected)
    return pred, int(np.flatnonzero(skip)[0])+1


def compare_history(frame):
    audit = []
    new = frame.set_index(KEY+["method"])
    for folder in ("", "v3", "v31", "v4", "v41", "diagnostics", "fallback"):
        path = {"diagnostics": "diagnostics/scores.csv", "fallback": "v31/fallback.csv"}.get(
            folder, Path(folder)/"per_seed.csv")
        old = pd.read_csv(ROOT/path)
        old.method = old.method.replace(MAP)
        if folder == "fallback":
            old.method = old.method.replace(FALLBACK)
        old = old.set_index(KEY+["method"])
        assert old.index.is_unique
        for k in METRICS[:3] + (["peak10"] if "peak10" in old else []):
            diff = (new.loc[old.index, k]-old[k]).abs()
            assert diff.notna().all() and diff.max() < 3e-7, (folder, k, diff.idxmax(), diff.max())
            audit.append(dict(reference=str(path).replace(chr(92), "/"), metric=k, rows=len(old),
                              max_abs_error=diff.max()))
    return pd.DataFrame(audit)


def collect(controls=True):
    rows = []
    fpt = pd.read_csv(fit.RESULTS/"source_fpt.csv").set_index("bearing")
    replay = pd.read_csv(OUT/"replay_check.csv").set_index(KEY)
    assert len(replay) == 30 and replay.index.is_unique
    for source in (1, 2):
        cfg = fit.fold(source)
        fold = cfg["name"]
        selection = pd.read_csv(ROOT/fold/"selection.csv")
        assert selection.seed.tolist() == [42, 123, 2026]
        for bearing in cfg["target_bearings"]:
            n, h = fit.SOURCE_LENGTHS[bearing], int(fpt.at[bearing, "fpt"])
            assert fpt.at[bearing, "files"] == n
            for row in selection.itertuples():
                r = replay.loc[(fold, bearing, row.seed)]
                assert r.checkpoint_sha256 == row.checkpoint_sha256 and r.stats_sha256 == row.stats_sha256
                assert n == r.files
                pred, k = read_stream(fold, bearing, row, h, r.cache_sha256, controls)
                for m, p in pred.items():
                    assert len(p) == n
                    rows.append(dict(fold=fold, bearing=bearing, seed=row.seed, method=m, files=n,
                                     fpt=h, first_skip_v2=k, diagnostic=m in PROBES, **scores(p, h, k)))
    frame = pd.DataFrame(rows)
    assert not frame.duplicated(KEY+["method"]).any() and frame.groupby("method").size().eq(30).all()
    assert np.isfinite(frame[METRICS]).all().all()
    return frame


def early():
    folders = ["tta_validation", "ta_ssa_v1_validation", "gate_ablation",
               "mechanism_ablation", "timing_v2_validation"]
    keys = ["bearing", "seed", "method"]
    df = pd.concat([pd.read_csv(fit.RESULTS/f/"per_seed.csv")[keys+METRICS[:5]] for f in folders])
    df.method = df.method.replace(MAP)
    assert set(df.bearing) == {"Bearing1_5", "Bearing2_5"} and set(df.seed) == {42, 123, 2026}
    group = df.groupby(keys)[METRICS[:5]]
    np.testing.assert_allclose(group.min(), group.max(), atol=3e-7, rtol=1e-6)
    unique = df.drop_duplicates(keys)
    assert unique.groupby("method").size().eq(6).all()
    return unique


def aggregate(df):
    per_bearing = df.groupby(["fold", "bearing", "method"])[METRICS].mean().reset_index()
    seeds = df.groupby(["fold", "seed", "method"])[METRICS].mean().reset_index()
    both = seeds.groupby(["seed", "method"])[METRICS].mean().reset_index().assign(fold="both")
    seeds = pd.concat([seeds, both], ignore_index=True)
    by = seeds.groupby(["fold", "method"])[METRICS]
    summary = by.mean().join(by.std().add_suffix("_sd")).reset_index()
    return per_bearing, seeds, summary


if __name__ == "__main__":
    full = collect()
    checks = compare_history(full)
    bearing, seeds, summary = aggregate(full)
    for name, df in dict(early_split=early(), per_seed=full, per_bearing=bearing,
                         fold_seed=seeds, summary=summary, history_check=checks).items():
        df.to_csv(OUT/f"{name}.csv", index=False)
    print(len(full), "rows verified,", len(summary)//3, "settings including diagnostics")
