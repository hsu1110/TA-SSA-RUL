"""Produce all v4 readouts as each raw file arrives. No scoring or FPT here."""
import argparse
import copy
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch

run = import_module("13_replay_source_loco")
fit = run.fit
from src.methods.ta_ssa_v4 import V4Adapter

LENGTHS = (1, 3, 5, 10)
METHODS = ["Source-Only", "v2"] + [f"v4_{n}" for n in LENGTHS]
CACHE = Path("data/processed/loco_v4")


def audit(pred, weights, trace, old):
    assert old["methods"].tolist() == list(run.METHODS) and old["columns"].tolist() == run.TRACE
    assert old["trace_methods"].tolist()[-1] == "TA-SSA v2"
    source, v2 = old["predictions"][[0, -1]]
    assert pred.shape == (len(METHODS), *v2.shape) and np.isfinite(pred).all()
    np.testing.assert_array_equal(pred[:2], np.stack([source, v2]))
    np.testing.assert_array_equal(trace, old["traces"][-1])
    stops = np.flatnonzero(trace[:, 4] == 0)
    start = stops[0] if len(stops) else len(v2)
    assert np.array_equal(trace[:, 4] == 0, np.arange(len(v2)) >= start)
    for i, length in enumerate(LENGTHS):
        w = np.clip((np.arange(len(v2))-start+1)/length, 0, 1).astype(np.float32)
        np.testing.assert_array_equal(weights[i], w)
        expected = v2 * (1-w[:, None]) + source * w[:, None]
        np.testing.assert_array_equal(pred[i+2], expected)


def main(source):
    cfg = fit.fold(source)
    folder = fit.OUT / cfg["name"]
    selected = pd.read_csv(folder / "selection.csv")
    assert selected.seed.tolist() == cfg["seeds"]
    models = [run.load_fold(cfg, r) for r in selected.itertuples()]
    CACHE.mkdir(parents=True, exist_ok=True)
    for bearing in cfg["target_bearings"]:
        adapters = [V4Adapter(copy.deepcopy(m), stats, LENGTHS) for m, _, _, stats in models]
        outputs = [[] for _ in models]
        for path in run.source_files(fit.ROOT, bearing):
            raw = torch.from_numpy(run.fft_windows(run.read_signal(path)).astype("float32"))
            for adapter, (_, mean, std, _), dest in zip(adapters, models, outputs, strict=True):
                ref, retained, mixed, weights = adapter.adapt_and_predict((raw-mean)/(std+1e-6))
                event = [adapter.raw_distance, adapter.drift, adapter.threshold, adapter.gamma,
                         len(adapter.last_steps), sum(s["step_l2"] for s in adapter.last_steps)]
                dest.append((torch.vstack([ref, retained, mixed]).numpy(), weights.numpy(), event))
        for a, (model, *_), records, row in zip(adapters, models, outputs, selected.itertuples(), strict=True):
            run.validation.check_frozen(a.model, model.state_dict())
            run.validation.check_frozen(a.encoder_frozen, model.encoder.state_dict())
            predictions, weights, trace = map(np.stack, zip(*records))
            predictions, weights = predictions.swapaxes(0, 1), weights.T
            name = f"{bearing}_{row.seed}.npz"
            with np.load(folder / "replays" / name) as old:
                assert old["checkpoint_sha256"].item() == row.checkpoint_sha256
                assert old["stats_sha256"].item() == row.stats_sha256
                audit(predictions, weights, trace, old)
            out = CACHE / name
            tmp = out.with_suffix(".partial.npz")
            np.savez_compressed(tmp, pred=predictions, weights=weights, trace=trace, methods=METHODS,
                                columns=run.TRACE, lengths=LENGTHS, seed=row.seed, fold=cfg["name"],
                                bearing=bearing, checkpoint_sha256=row.checkpoint_sha256,
                                stats_sha256=row.stats_sha256)
            tmp.replace(out)
        print(cfg["name"], bearing, "all seeds verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    main(args.source)
