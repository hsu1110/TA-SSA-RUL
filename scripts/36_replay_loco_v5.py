"""Replay Task A v5 on source conditions only, then independently reconstruct outputs."""
import argparse
import copy
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch

prior = import_module("28_replay_loco_v41")
run, fit = prior.run, prior.fit
from src.methods.ta_ssa_v5 import V5Adapter, METHODS, SIGNALS

CACHE = Path("data/processed/loco_v5")
OUT = fit.OUT/"v5"


def audit(old, pred, weights, trace, signals):
    assert old["methods"].tolist() == prior.METHODS and old["columns"].tolist() == run.TRACE
    assert pred.shape == (len(METHODS), len(trace), 16)
    assert np.isfinite(pred).all() and np.isfinite(signals).all()
    np.testing.assert_array_equal(pred[:5], old["pred"][:5])
    np.testing.assert_array_equal(trace, old["trace"])
    np.testing.assert_array_equal(weights, old["weights"][:3])
    # Rebuild from the earlier replay using only trailing means and elapsed stop steps.
    source, retained = old["pred"][:2].astype(float)
    level = np.clip(source, 0, 1).mean(axis=1)
    drop = np.zeros_like(level)
    drop[3:] = level[:3].mean()-np.lib.stride_tricks.sliding_window_view(level, 3)[1:].mean(axis=1)
    r = np.clip((drop-.02)/.10, 0, 1)*level
    stopped = old["trace"][:, 4] == 0
    assert stopped.any() and not stopped[:3].any() and np.array_equal(stopped, np.maximum.accumulate(stopped))
    g = (old["pred"][1]-old["pred"][0]).astype(float).mean(axis=1)
    factor = np.clip(g/.1, 0, 1)*level**2
    w = np.minimum(1., np.cumsum(stopped*(.1+(1/3-.1)*factor)))
    expected = np.column_stack([level, drop, r, factor, w, w+(1-w)*r])
    np.testing.assert_allclose(signals, expected, atol=1e-12, rtol=0)
    assert np.all(np.diff(signals[:, 4]) >= 0)
    fixed = np.minimum(1., np.cumsum(stopped)/10.)
    k = np.flatnonzero(stopped)[0]
    assert 3 <= np.flatnonzero(signals[:, 4] == 1)[0]-k+1 <= 10
    refs = []
    for clock, shrink in [(fixed, r), (w, np.zeros_like(r)), (w, r)]:
        effective = clock[:, None]+(1-clock[:, None])*shrink[:, None]*(retained > source)
        refs.append(retained+effective*(source-retained))
    np.testing.assert_allclose(pred[5:], refs, atol=3e-7, rtol=0)
    np.testing.assert_array_equal(pred[5:, :3], np.repeat(pred[1:2, :3], 3, axis=0))
    return np.abs(pred[5:]-refs).max(), np.abs(signals-expected).max()


def replay(source, adapter, cache, reference, methods, inputs, verify):
    cfg = fit.fold(source)
    selection = pd.read_csv(fit.OUT/cfg["name"]/"selection.csv")
    assert selection.seed.tolist() == [42, 123, 2026]
    models = [run.load_fold(cfg, row) for row in selection.itertuples()]
    cache.mkdir(parents=True, exist_ok=True)
    for bearing in cfg["target_bearings"]:
        adapters = [adapter(copy.deepcopy(m), s) for m, _, _, s in models]
        outputs = [[] for _ in models]
        for path in run.source_files(fit.ROOT, bearing):
            raw = torch.from_numpy(run.fft_windows(run.read_signal(path)).astype("float32"))
            for a, (_, mean, std, _), dest in zip(adapters, models, outputs, strict=True):
                pred, w, features = a.adapt_and_predict((raw-mean)/(std+1e-6))
                event = [a.raw_distance, a.drift, a.threshold, a.gamma, len(a.last_steps),
                         sum(s["step_l2"] for s in a.last_steps)]
                dest.append((pred.numpy(), w.numpy(), event, features))
        for a, (model, *_), records, row in zip(adapters, models, outputs, selection.itertuples(), strict=True):
            run.validation.check_frozen(a.model, model.state_dict())
            run.validation.check_frozen(a.encoder_frozen, model.encoder.state_dict())
            pred, weights, trace, signals = map(np.stack, zip(*records))
            pred, weights = pred.swapaxes(0, 1), weights.T
            name = f"{bearing}_{row.seed}.npz"
            with np.load(reference/name) as old:
                for key in ("checkpoint_sha256", "stats_sha256", "seed"):
                    assert old[key].item() == getattr(row, key)
                assert old["bearing"].item() == bearing and old["fold"].item() == cfg["name"]
                verify(old, pred, weights, trace, signals)
            out = cache/name
            temp = out.with_suffix(".partial.npz")
            np.savez_compressed(temp, pred=pred, weights=weights, trace=trace, signals=signals,
                                inputs=inputs, methods=methods, columns=run.TRACE, seed=row.seed,
                                fold=cfg["name"], bearing=bearing, checkpoint_sha256=row.checkpoint_sha256,
                                stats_sha256=row.stats_sha256)
            temp.replace(out)
        print(cfg["name"], bearing, "three seeds verified", flush=True)


def main(source):
    replay(source, V5Adapter, CACHE, prior.CACHE, METHODS, SIGNALS, audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=int, choices=(1, 2), required=True)
    torch.set_num_threads(4)
    main(parser.parse_args().source)
