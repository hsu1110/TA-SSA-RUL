"""Replay the two source validation streams. Score only after the predictions are complete."""

import copy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.xjtu_sy import VALIDATION, fft_windows, read_signal, source_files
from src.methods.online_rul import METHODS, OnlineRUL
from src.methods.source_stats import (
    RESULTS, VALIDATION_RESULTS, selected_checkpoint, selections, stats_path,
)
from src.utils.metrics import metrics


def replay(seed_info, bearing, stream):
    model, mean, std = selected_checkpoint(seed_info)
    stats = torch.load(stats_path(seed_info.seed), map_location="cpu", weights_only=True)
    if stats["checkpoint_sha256"] != seed_info.sha256 or stats["seed"] != seed_info.seed:
        raise ValueError("Source summary and checkpoint mismatch")
    predictions = []
    for method in METHODS:
        adapter = OnlineRUL(method, copy.deepcopy(model), stats)
        counters = [int(layer.num_batches_tracked) for layer in adapter.bn]
        batches = [adapter.adapt_and_predict((x - mean) / (std + 1e-6)) for x in stream]
        pred = torch.stack(batches)
        updates = 0 if method == "Source-Only" else len(stream)
        if any(int(layer.num_batches_tracked) - n != updates for layer, n in zip(adapter.bn, counters)):
            raise AssertionError("BN running-statistic updates do not match the stream")
        if adapter.steps != (len(stream) if method in ("SSA", "FR") else 0):
            raise AssertionError("Incorrect optimizer update count")
        if not pred.isfinite().all():
            raise FloatingPointError(f"Nonfinite predictions for {bearing} / {seed_info.seed} / {method}")
        predictions.append((seed_info.seed, bearing, method, pred))
    return predictions


def validate():
    runs = []
    for name in VALIDATION:
        files = source_files(Path("data/raw/XJTU-SY"), name)
        stream = [torch.from_numpy(fft_windows(read_signal(p)).astype("float32")) for p in files]
        for row in selections():
            runs.extend(replay(row, name, stream))
            print(f"Completed {name}, seed {row.seed}", flush=True)

    # FPT and end-of-life index belong only to the offline evaluator.
    audit = pd.read_csv(RESULTS / "source_fpt.csv").set_index("bearing")
    scores, traces = [], []
    for seed, name, method, pred in runs:
        fpt = int(audit.at[name, "fpt"])
        idx = torch.arange(1, len(pred) + 1)
        truth = ((len(pred) - idx) / (len(pred) - fpt)).clamp_max(1)
        score = metrics(truth.repeat_interleave(pred.shape[1]), pred.flatten())
        if method == "Source-Only":
            old = pd.read_csv(RESULTS / f"metrics_seed{seed}.csv").set_index("bearing")
            np.testing.assert_allclose(list(score.values()), old.loc[name, list(score)].to_numpy(float),
                                       rtol=2e-5, atol=2e-6)
        scores.append(dict(seed=seed, bearing=name, method=method, healthy_files=fpt,
                           degradation_files=len(pred)-fpt, **score))
        traces.append(pd.DataFrame(dict(seed=seed, bearing=name, method=method, file_idx=idx,
                                        reference_rul=truth, prediction=pred.clamp(0, 1).mean(1))))
    scores = pd.DataFrame(scores)
    cols = ["health_mae", "degrad_rmse", "rmse"]
    anchors = scores[scores.method == "Source-Only"].set_index(["seed", "bearing"])[cols].add_prefix("base_")
    scores = scores.join(anchors, on=["seed", "bearing"])
    for col in cols:
        scores[f"delta_{col}"] = scores[col] - scores.pop(f"base_{col}")
    scores.to_csv(VALIDATION_RESULTS / "per_seed.csv", index=False)
    summary = scores.groupby(["bearing", "method"], sort=False)[cols + [f"delta_{c}" for c in cols]].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary.to_csv(VALIDATION_RESULTS / "per_bearing.csv")
    pd.concat(traces).to_csv(VALIDATION_RESULTS / "predictions.csv", index=False)
    print(summary.to_string())


if __name__ == "__main__":
    torch.set_num_threads(4)
    validate()
