"""One forward stream per bearing and seed. Audit only after all readouts are saved in memory."""
import argparse
import copy
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch

v4 = import_module("25_replay_loco_v4")
run, fit = v4.run, v4.fit
from src.methods.ta_ssa_v41 import V41Adapter

METHODS = ["Source-Only", "v2", "v4_1", "v4_10", "v41", "drift_only", "gap_only"]
INPUTS = ["z", "gap", "drift_factor", "gap_factor"]
CACHE = Path("data/processed/loco_v41")


def audit(pred, weights, trace, signals, old):
    assert old["methods"].tolist() == v4.METHODS and old["columns"].tolist() == run.TRACE
    assert pred.shape == (7, len(trace), 16) and weights.shape == (5, len(trace))
    assert np.isfinite(pred).all() and np.isfinite(weights).all()
    np.testing.assert_array_equal(pred[:4], old["pred"][[0, 1, 2, -1]])
    np.testing.assert_array_equal(weights[:2], old["weights"][[0, -1]])
    np.testing.assert_array_equal(trace, old["trace"])
    source, retained = pred[:2]
    # Independently reconstruct the clock from the archived monitor and predictions.
    mu = trace[2, 1]
    scale = (trace[2, 2]-mu)/4.5
    z = (trace[:, 0]-mu)/scale
    gap = (retained-source).astype(float).mean(axis=1)
    drift = np.clip((np.nan_to_num(z)-3)/6, 0, 1)
    upward = np.clip(gap/.1, 0, 1)
    np.testing.assert_allclose(signals, np.column_stack([z, gap, drift, upward]), atol=1e-10, rtol=1e-10)
    skip = trace[:, 4] == 0
    assert np.array_equal(skip, np.maximum.accumulate(skip))
    for i, factor in enumerate((drift*upward, drift, upward)):
        w = np.minimum(1., np.cumsum(skip*(.1 + (1/3-.1)*factor))).astype(np.float32)
        np.testing.assert_allclose(weights[2+i], w, rtol=0, atol=1e-7)
        np.testing.assert_allclose(pred[4+i], retained*(1-w[:, None])+source*w[:, None], atol=2e-7, rtol=1e-6)
        assert np.all(np.diff(weights[2+i]) >= 0) and (weights[2+i, ~skip] == 0).all()


def main(source):
    cfg = fit.fold(source)
    selection = pd.read_csv(fit.OUT/cfg["name"]/"selection.csv")
    assert selection.seed.tolist() == cfg["seeds"]
    models = [run.load_fold(cfg, row) for row in selection.itertuples()]
    CACHE.mkdir(parents=True, exist_ok=True)
    for bearing in cfg["target_bearings"]:
        adapters = [V41Adapter(copy.deepcopy(m), s) for m, _, _, s in models]
        outputs = [[] for _ in models]
        for path in run.source_files(fit.ROOT, bearing):
            raw = torch.from_numpy(run.fft_windows(run.read_signal(path)).astype("float32"))
            for a, (_, mean, std, _), dest in zip(adapters, models, outputs, strict=True):
                predictions, w, features = a.adapt_and_predict((raw-mean)/(std+1e-6))
                event = [a.raw_distance, a.drift, a.threshold, a.gamma, len(a.last_steps),
                         sum(s["step_l2"] for s in a.last_steps)]
                dest.append((predictions.numpy(), w.numpy(), event, features))
        for a, (model, *_), records, row in zip(adapters, models, outputs, selection.itertuples(), strict=True):
            run.validation.check_frozen(a.model, model.state_dict())
            run.validation.check_frozen(a.encoder_frozen, model.encoder.state_dict())
            pred, weights, trace, signals = map(np.stack, zip(*records))
            pred, weights = pred.swapaxes(0, 1), weights.T
            name = f"{bearing}_{row.seed}.npz"
            with np.load(v4.CACHE/name) as old:
                for key in ("checkpoint_sha256", "stats_sha256", "seed"):
                    assert old[key].item() == getattr(row, key)
                assert old["bearing"].item() == bearing and old["fold"].item() == cfg["name"]
                audit(pred, weights, trace, signals, old)
            out = CACHE / name
            temp = out.with_suffix(".partial.npz")
            np.savez_compressed(temp, pred=pred, weights=weights, trace=trace, signals=signals,
                                inputs=INPUTS, methods=METHODS, columns=run.TRACE, seed=row.seed,
                                fold=cfg["name"], bearing=bearing, checkpoint_sha256=row.checkpoint_sha256,
                                stats_sha256=row.stats_sha256)
            temp.replace(out)
        print(cfg["name"], bearing, "three seeds verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    main(args.source)
