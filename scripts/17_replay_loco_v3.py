"""Run v3 source-only LOCO replays without loading FPT or target RUL."""
import argparse
import copy
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch

run = import_module("13_replay_source_loco")
fit = run.fit
from src.methods.ta_ssa_v3 import UpwardAdapter

CACHE = Path("data/processed/loco_v3")
MAIN = 10
STRENGTHS = (MAIN, 1, 100)
MARGIN = .02
TRACE = run.TRACE + ["upward_sum", "alignment_sum"]


def replay(stream, model, stats, strength):
    adapter = UpwardAdapter(copy.deepcopy(model), stats, strength, MARGIN)
    predictions, trace = [], []
    for batch in stream:
        pred, drift, gamma = adapter.adapt_and_predict(batch)
        steps = adapter.last_steps
        predictions.append(pred)
        trace.append([adapter.raw_distance, drift, adapter.threshold, gamma, len(steps),
                      *(sum(step[k] for step in steps) for k in ("step_l2", "upward", "alignment"))])
    run.validation.check_frozen(adapter.model, model.state_dict())
    run.validation.check_frozen(adapter.encoder_frozen, model.encoder.state_dict())
    return torch.stack(predictions).numpy(), np.asarray(trace)


def main(source, seeds):
    cfg = fit.fold(source)
    folder = fit.OUT / cfg["name"]
    selected = pd.read_csv(folder / "selection.csv")
    assert selected.seed.tolist() == cfg["seeds"]
    CACHE.mkdir(parents=True, exist_ok=True)
    for bearing in cfg["target_bearings"]:
        files = run.source_files(fit.ROOT, bearing)
        raw = torch.from_numpy(np.stack([run.fft_windows(run.read_signal(p)).astype("float32") for p in files]))
        for record in selected.itertuples():
            if seeds and record.seed not in seeds:
                continue
            model, mean, std, stats = run.load_fold(cfg, record)
            stream = (raw - mean) / (std + 1e-6)
            filename = f"{bearing}_{record.seed}.npz"
            results = [replay(stream, model, stats, w) for w in STRENGTHS]
            pred, trace = map(np.stack, zip(*results))
            if not np.isfinite(pred).all() or not np.isfinite(trace[:, :, 3:]).all():
                raise FloatingPointError(filename)
            with np.load(folder / "replays" / filename) as ref:
                assert ref["trace_methods"].tolist()[-1] == "TA-SSA v2"
                assert ref["columns"].tolist() == run.TRACE
                assert ref["checkpoint_sha256"].item() == record.checkpoint_sha256
                assert ref["stats_sha256"].item() == record.stats_sha256
                for events in trace:
                    np.testing.assert_array_equal(events[:, :5], ref["traces"][-1, :, :5])
            path = CACHE / filename
            tmp = path.with_suffix(".partial.npz")
            np.savez_compressed(tmp, pred=pred, trace=trace, columns=TRACE, bearing=bearing,
                                seed=record.seed, fold=cfg["name"], strengths=STRENGTHS, margin=MARGIN,
                                checkpoint_sha256=record.checkpoint_sha256, stats_sha256=record.stats_sha256)
            tmp.replace(path)
            print(cfg["name"], filename, "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=int, choices=(1, 2), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", choices=(42, 123, 2026))
    args = parser.parse_args()
    torch.set_num_threads(4)
    main(args.source, args.seeds)
