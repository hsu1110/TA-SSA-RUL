"""Exploratory three-file linear transition, evaluated on archived causal outputs."""
from importlib import import_module

import numpy as np
import pandas as pd
import torch

verify = import_module("23_score_online_fallback")
from src.utils.metrics import metrics


def transition(source, retained, skipped):
    # Weight of the source output is 1/3, 2/3 and then 1 on skipped files.
    count = np.cumsum(skipped)
    weight = np.minimum(count, 3).astype(np.float32)[:, None] / 3
    return (1-weight) * retained + weight * source


def main():
    out = verify.OUT
    rows = []
    controls = pd.read_csv(out / "online.csv")
    for row in controls.itertuples():
        name = f"{row.bearing}_{row.seed}.npz"
        with np.load(verify.report.base.OUT / row.fold / "replays" / name) as ref:
            source, retained = ref["predictions"][[0, -1]]
            skipped = ref["traces"][-1, :, 4] == 0
        assert skipped.any() and np.array_equal(skipped, np.maximum.accumulate(skipped))
        first = int(np.flatnonzero(skipped)[0])
        assert first > 0 and first+1 == row.first_skip
        ramp = transition(source, retained, skipped)
        np.testing.assert_array_equal(ramp[:first], retained[:first])
        np.testing.assert_array_equal(ramp[first+2:], source[first+2:])
        n = len(ramp)
        truth = ((n - torch.arange(1, n+1)) / (n-row.fpt)).clamp_max(1).repeat_interleave(16)
        for method, pred in [("retain", retained), ("immediate", np.where(skipped[:, None], source, retained)),
                             ("ramp3", ramp), ("source", source)]:
            result = metrics(truth, torch.from_numpy(pred).flatten())
            if method == "immediate":
                for k in verify.FIELDS:
                    np.testing.assert_allclose(result[k], getattr(row, k), atol=1e-7, rtol=0)
            means = pred[first-1:first+3].clip(0, 1).mean(axis=1)
            jumps = np.abs(np.diff(means))
            rows.append(dict(fold=row.fold, bearing=row.bearing, seed=row.seed, method=method,
                             **{k: result[k] for k in verify.FIELDS}, first_jump=jumps[0],
                             peak_jump=jumps.max(), variation=jumps.sum(), observed_steps=len(jumps)))
    frame = pd.DataFrame(rows)
    assert len(frame) == 120
    frame.to_csv(out / "transition.csv", index=False)
    for data in [frame, frame[~frame.bearing.str.endswith("_5")]]:
        print(data.groupby(["fold", "method"])[verify.FIELDS+["first_jump", "peak_jump", "variation",
                                                             "observed_steps"]].mean().round(6).to_string())
    for key in ("rmse", "peak_jump", "variation"):
        table = frame.pivot(index=verify.report.KEY, columns="method", values=key)
        print(key, (table.drop(columns="ramp3").sub(table.ramp3, axis=0) > 0).groupby(level=0).sum())


if __name__ == "__main__":
    main()
