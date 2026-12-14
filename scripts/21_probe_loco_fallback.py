"""Post-hoc source fallback at the first v2 skip. Reuse saved predictions only."""
from importlib import import_module

import numpy as np
import pandas as pd
import torch

report = import_module("20_report_loco_v31")
from src.utils.metrics import metrics


def fallback(adapted, source, steps):
    """A file's update decision alone selects the output. No labels or lookahead."""
    return np.where(steps[:, None] == 0, source, adapted)


def probe():
    out = report.OUT
    scores = pd.read_csv(out / "per_seed.csv")
    rows = []
    methods = ["TA-SSA v2", "v31_10", "v31_1", "delay_10"]
    for row in scores[scores.method.isin(methods)].itertuples():
        name = f"{row.bearing}_{row.seed}.npz"
        with np.load(report.base.OUT / row.fold / "replays" / name) as ref, np.load(report.run.CACHE / name) as data:
            if row.method == "TA-SSA v2":
                pred = ref["predictions"][ref["methods"].tolist().index(row.method)]
                steps = ref["traces"][-1, :, 4]
            else:
                idx = data["methods"].tolist().index(row.method)
                pred = data["pred"][idx]
                steps = data["trace"][idx, :, 4]
            source = ref["predictions"][ref["methods"].tolist().index("Source-Only")]
            np.testing.assert_array_equal(steps, ref["traces"][-1, :, 4])
        switch = fallback(pred, source, steps)
        skipped = steps == 0
        assert np.array_equal(skipped, np.maximum.accumulate(skipped))
        h, n = int(row.fpt), len(pred)
        truth = ((n - torch.arange(1, n+1)) / (n-h)).clamp_max(1).repeat_interleave(16)
        original = metrics(truth, torch.from_numpy(pred).flatten())
        mixed = metrics(truth, torch.from_numpy(switch).flatten())
        for k in report.base.FIELDS:
            np.testing.assert_allclose(original[k], getattr(row, k), rtol=0, atol=1e-7)
        error = pred[h:].clip(0, 1).astype(float) - truth.reshape(n, 16)[h:].numpy()
        src_err = source[h:].clip(0, 1).astype(float) - truth.reshape(n, 16)[h:].numpy()
        excess = error**2 - src_err**2
        post = excess[skipped[h:]].sum() / excess.size
        np.testing.assert_allclose(original["degrad_rmse"]**2 - mixed["degrad_rmse"]**2, post, atol=1e-7)
        rows.append(dict(fold=row.fold, bearing=row.bearing, seed=row.seed, method=row.method,
                         fpt=h, first_skip=row.first_skip,
                         early=row.first_skip < h, healthy_skip_fraction=skipped[:h].mean(),
                         degrad_skip_fraction=skipped[h:].mean(), mse_excess=excess.mean(), post_excess=post,
                         **{k: mixed[k] for k in report.base.FIELDS},
                         **{f"delta_{k}_vs_retained": mixed[k]-original[k] for k in report.base.FIELDS}))
    frame = pd.DataFrame(rows)
    assert len(frame) == 30*len(methods) and not frame.duplicated(report.KEY + ["method"]).any()
    frame.to_csv(out / "fallback.csv", index=False)
    print(frame.groupby(["fold", "method"]).mean(numeric_only=True).round(6).to_string())
    print(frame.groupby(["fold", "method", "early"]).delta_health_mae_vs_retained.agg(["count", "mean"]))


if __name__ == "__main__":
    probe()
