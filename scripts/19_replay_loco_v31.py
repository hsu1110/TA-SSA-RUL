"""Replay the two source folds without FPT or labels, then audit against v2."""
import argparse
import copy
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch

v3 = import_module("17_replay_loco_v3")
run, fit = v3.run, v3.fit
from src.methods.ta_ssa_v31 import CalibratedUpwardAdapter

CACHE = Path("data/processed/loco_v31")
VARIANTS = {"v31_10": (10, True), "delay_10": (10, False), "v31_1": (1, True)}
TRACE = run.TRACE + ["upward_sum"]


def replay(stream, model, stats, strength, calibrated):
    adapter = CalibratedUpwardAdapter(copy.deepcopy(model), stats, strength, v3.MARGIN,
                                      calibrated=calibrated)
    predictions, traces = [], []
    for batch in stream:
        pred, drift, gamma = adapter.adapt_and_predict(batch)
        steps = adapter.last_steps
        predictions.append(pred)
        traces.append([adapter.raw_distance, drift, adapter.threshold, gamma, len(steps),
                       sum(s["step_l2"] for s in steps), sum(s.get("upward", 0.) for s in steps)])
    run.validation.check_frozen(adapter.model, model.state_dict())
    run.validation.check_frozen(adapter.encoder_frozen, model.encoder.state_dict())
    return torch.stack(predictions).numpy(), np.array(traces), adapter.offset, adapter.margin


def check(pred, trace, offsets, margins, ref):
    baseline, v2 = ref["predictions"][[0, -1]]
    gates = ref["traces"][-1]
    assert ref["methods"].tolist() == list(run.METHODS)
    assert ref["columns"].tolist() == run.TRACE and ref["trace_methods"].tolist()[-1] == "TA-SSA v2"
    assert pred.shape == (len(VARIANTS), *v2.shape)
    assert trace.shape == (len(VARIANTS), len(v2), len(TRACE))
    assert np.isfinite(pred).all() and np.isfinite(trace[:, :, 3:]).all()
    expected = (v2[:3].astype(float) - baseline[:3]).mean()
    np.testing.assert_allclose(offsets, expected, rtol=1e-6, atol=1e-7)
    for i, (_, calibrated) in enumerate(VARIANTS.values()):
        np.testing.assert_array_equal(pred[i, :3], v2[:3])
        np.testing.assert_array_equal(trace[i, :, :5], gates[:, :5])
        np.testing.assert_array_equal(trace[i, :3, :6], gates[:3])
        assert margins[i] == v3.MARGIN + (offsets[i] if calibrated else 0)
        assert (trace[i, :3, 6] == 0).all() and (trace[i, gates[:, 4] == 0, 5:] == 0).all()
        assert (trace[i, :, 5:] >= 0).all()


def main(source):
    cfg = fit.fold(source)
    folder = fit.OUT / cfg["name"]
    selected = pd.read_csv(folder / "selection.csv")
    assert selected.seed.tolist() == cfg["seeds"]
    CACHE.mkdir(parents=True, exist_ok=True)
    for bearing in cfg["target_bearings"]:
        files = run.source_files(fit.ROOT, bearing)
        raw = torch.from_numpy(np.stack([run.fft_windows(run.read_signal(p)).astype("float32") for p in files]))
        for record in selected.itertuples():
            model, mean, std, stats = run.load_fold(cfg, record)
            stream = (raw - mean) / (std + 1e-6)
            rows = [replay(stream, model, stats, *settings) for settings in VARIANTS.values()]
            pred, trace, offsets, margins = map(np.stack, zip(*rows))
            filename = f"{bearing}_{record.seed}.npz"
            with np.load(folder / "replays" / filename) as ref:
                assert ref["checkpoint_sha256"].item() == record.checkpoint_sha256
                assert ref["stats_sha256"].item() == record.stats_sha256
                check(pred, trace, offsets, margins, ref)
            path = CACHE / filename
            tmp = path.with_suffix(".partial.npz")
            np.savez_compressed(tmp, pred=pred, trace=trace, columns=TRACE, methods=list(VARIANTS),
                                offsets=offsets, margins=margins, settings=list(VARIANTS.values()),
                                seed=record.seed, fold=cfg["name"], bearing=bearing,
                                checkpoint_sha256=record.checkpoint_sha256, stats_sha256=record.stats_sha256)
            tmp.replace(path)
            print(cfg["name"], filename, "checked", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    main(args.source)
