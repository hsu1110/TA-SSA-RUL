"""Run one source LOCO fold with fixed adapters. Save predictions before offline scoring."""
import argparse
import copy
from functools import partial
from importlib import import_module

import numpy as np
import pandas as pd
import torch

fit = import_module("12_fit_source_loco")
validation = import_module("05_validate_ta_ssa")
from src.datasets.xjtu_sy import fft_windows, read_signal, source_files
from src.methods.ta_ssa import TASSAAdapter
from src.methods.ta_ssa_v2 import TimingAdapter
from src.models.backbone_1d import ResNet1D18

METHODS = {"Source-Only": None, "TA-SSA v1": TASSAAdapter,
           "Hard gate": partial(TASSAAdapter, gate_mode="hard"), "TA-SSA v2": TimingAdapter}
TRACE = ["raw_distance", "drift", "threshold", "gamma", "steps", "step_path"]


def load_fold(cfg, record):
    checkpoint, summary = fit.paths(cfg, record.seed)
    if fit.digest(checkpoint) != record.checkpoint_sha256 or fit.digest(summary) != record.stats_sha256:
        raise ValueError("Artifact digest mismatch")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    stats = torch.load(summary, map_location="cpu", weights_only=True)
    if (saved["config"] != cfg or stats["train_bearings"] != cfg["train_bearings"]
            or stats["checkpoint_sha256"] != record.checkpoint_sha256
            or any(x["seed"] != record.seed or x["epoch"] != record.epoch for x in (saved, stats))):
        raise ValueError("Unexpected source split or unpaired checkpoint")
    model = ResNet1D18().eval()
    model.load_state_dict(saved["model_state_dict"])
    return model, saved["norm_mean"], saved["norm_std"], stats


def replay(stream, model, stats):
    predictions, traces = [], []
    for method, factory in METHODS.items():
        if factory is None:
            with torch.no_grad():
                batches = [model(batch).flatten() for batch in stream]
        else:
            adapter = factory(copy.deepcopy(model), stats)
            batches, events = [], []
            for batch in stream:
                pred, drift, gamma = adapter.adapt_and_predict(batch)
                batches.append(pred)
                events.append([adapter.raw_distance, drift, adapter.threshold, gamma,
                               len(adapter.last_steps), sum(step["step_l2"] for step in adapter.last_steps)])
            validation.check_frozen(adapter.model, model.state_dict())
            validation.check_frozen(adapter.encoder_frozen, model.encoder.state_dict())
            traces.append(events)
        predictions.append(torch.stack(batches).numpy())
    preds = np.stack(predictions)
    if not np.isfinite(preds).all():
        raise FloatingPointError("Nonfinite replay prediction")
    return preds, np.array(traces)


def run(source, seed):
    cfg = fit.fold(source)
    out = fit.OUT / cfg["name"]
    selection = pd.read_csv(out / "selection.csv")
    record = next(row for row in selection.itertuples() if row.seed == seed)
    model, mean, std, stats = load_fold(cfg, record)
    folder = out / "replays"
    folder.mkdir(parents=True, exist_ok=True)
    for bearing in cfg["target_bearings"]:
        files = source_files(fit.ROOT, bearing)
        raw = np.stack([fft_windows(read_signal(p)).astype("float32") for p in files])
        stream = (torch.from_numpy(raw) - mean) / (std + 1e-6)
        predictions, traces = replay(stream, model, stats)
        path = folder / f"{bearing}_{seed}.npz"
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp, predictions=predictions, methods=list(METHODS), traces=traces,
                            trace_methods=list(METHODS)[1:], columns=TRACE, seed=seed, bearing=bearing,
                            checkpoint_sha256=record.checkpoint_sha256, stats_sha256=record.stats_sha256)
        tmp.replace(path)
        print(cfg["name"], seed, bearing, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=int, choices=(1, 2), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 123, 2026), required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.source, args.seed)
