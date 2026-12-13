"""Paired Task A source validation with fixed source BN statistics."""

import argparse
import hashlib
import json
import copy
from functools import partial
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.nn.utils import parameters_to_vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.xjtu_sy import VALIDATION, fft_windows, read_signal, source_files
from src.methods.source_stats import RESULTS, selected_checkpoint, selections, stats_path
from src.methods.ta_ssa import FrozenBNSSA, TASSAAdapter
from src.methods.ta_ssa_v2 import TimingAdapter
from src.utils.metrics import metrics


def check_frozen(model, source):
    fixed = {n for n, p in model.named_parameters() if not p.requires_grad}
    fixed.update(n for n, _ in model.named_buffers())
    current = model.state_dict()
    for n in fixed:
        if not torch.equal(current[n], source[n]):
            raise AssertionError(f"Frozen state changed: {n}")


def validate(gate_ablation=False, mechanism_ablation=False, timing_v2=False):
    if timing_v2:
        lock = json.loads(Path("configs/task_a_v1_lock.json").read_text(encoding="utf-8"))
        for path, digest in lock["source_files_sha256_lf"].items():
            if hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
                raise ValueError(f"Locked source changed: {path}")
        rows = list(selections())
        if [r.seed for r in rows] != [c["seed"] for c in lock["checkpoints"]]:
            raise ValueError("Unexpected seed selection")
        for r, c in zip(rows, lock["checkpoints"]):
            if r.sha256 != c["sha256"] or hashlib.sha256(stats_path(r.seed).read_bytes()).hexdigest() != c["stats_sha256"]:
                raise ValueError(f"Unexpected source artifacts for seed {r.seed}")
        methods = [("Source-Only", None), ("TA-SSA v1", partial(TASSAAdapter, **lock["v1"])),
                   ("Hard gate", partial(TASSAAdapter, gate_mode="hard")), ("TA-SSA v2", TimingAdapter)]
        output = RESULTS / "timing_v2_validation"
    elif mechanism_ablation:
        methods = [("loss", TASSAAdapter), ("none", partial(TASSAAdapter, gate_mode="none")),
                   ("all_life_anchor", partial(TASSAAdapter, healthy_anchor=False)),
                   ("hard_gate", partial(TASSAAdapter, gate_mode="hard")),
                   ("adaptive_monitor", partial(TASSAAdapter, frozen_monitor=False)),
                   ("healthy_kl", partial(TASSAAdapter, loss_type="kl"))]
        output = RESULTS / "mechanism_ablation"
    elif gate_ablation:
        methods = [(mode, partial(TASSAAdapter, gate_mode=mode)) for mode in ("none", "loss", "lr")]
        output = RESULTS / "gate_ablation"
    else:
        methods = [("Source-Only", None), ("SSA (fixed BN)", FrozenBNSSA), ("TA-SSA v1", TASSAAdapter)]
        output = RESULTS / "ta_ssa_v1_validation"
    traces, steps, predictions = [], [], {}
    for name in VALIDATION:
        stream = [torch.from_numpy(fft_windows(read_signal(p)).astype("float32"))
                  for p in source_files(Path("data/raw/XJTU-SY"), name)]
        for row in selections():
            model, mean, std = selected_checkpoint(row)
            stats = torch.load(stats_path(row.seed), map_location="cpu", weights_only=True)
            if stats["checkpoint_sha256"] != row.sha256 or stats["seed"] != row.seed:
                raise ValueError("Unmatched checkpoint and source statistics")
            source = model.state_dict()
            for method, factory in methods:
                adapter = factory(copy.deepcopy(model), stats) if factory else None
                batches = []
                for idx, x in enumerate(stream, 1):
                    x = (x - mean) / (std + 1e-6)
                    drift = gamma = raw = threshold = np.nan
                    batch_steps = []
                    net = 0.
                    if adapter is None:
                        with torch.no_grad():
                            pred = model(x).flatten()
                    else:
                        with torch.no_grad():
                            before = parameters_to_vector(adapter.affine)
                        if isinstance(adapter, TASSAAdapter):
                            pred, drift, gamma = adapter.adapt_and_predict(x)
                            raw, threshold = adapter.raw_distance, adapter.threshold
                        else:
                            pred = adapter.adapt_and_predict(x)
                        with torch.no_grad():
                            net = (parameters_to_vector(adapter.affine) - before).double().norm().item()
                        batch_steps = adapter.last_steps
                    key = dict(bearing=name, seed=row.seed, method=method, file_idx=idx)
                    steps.extend(dict(**key, step=j, gamma=gamma, **s) for j, s in enumerate(batch_steps, 1))
                    traces.append(dict(**key, gamma=gamma, raw_distance=raw, drift=drift, threshold=threshold,
                                       steps=len(batch_steps), update_l2=net,
                                       step_path=sum(s["step_l2"] for s in batch_steps),
                                       prediction=pred.clamp(0, 1).mean().item()))
                    batches.append(pred)
                if adapter:
                    check_frozen(adapter.model, source)
                if isinstance(adapter, TASSAAdapter) and adapter.encoder_frozen is not None:
                    check_frozen(adapter.encoder_frozen, model.encoder.state_dict())
                pred = torch.stack(batches)
                if not pred.isfinite().all():
                    raise FloatingPointError(f"{method}, {name}, seed {row.seed}")
                predictions[name, row.seed, method] = pred
            print(f"Completed {name}, seed {row.seed}", flush=True)

    audit = pd.read_csv(RESULTS / "source_fpt.csv").set_index("bearing")
    scored = []
    for (name, seed, method), pred in predictions.items():
        fpt = int(audit.at[name, "fpt"])
        truth = ((len(pred) - torch.arange(1, len(pred) + 1)) / (len(pred) - fpt)).clamp_max(1)
        score = metrics(truth.repeat_interleave(pred.shape[1]), pred.flatten())
        if method == "Source-Only":
            old = pd.read_csv(RESULTS / f"metrics_seed{seed}.csv").set_index("bearing")
            np.testing.assert_allclose(list(score.values()), old.loc[name, list(score)].to_numpy(float),
                                       rtol=2e-5, atol=2e-6)
        scored.append(dict(bearing=name, seed=seed, method=method, fpt=fpt, **score))
    output.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(scored)
    fields = ["health_mae", "degrad_rmse", "rmse"]
    reference = scores
    if gate_ablation or mechanism_ablation:
        original = pd.read_csv(RESULTS / "ta_ssa_v1_validation" / "per_seed.csv")
        reference = pd.concat([scores, original[original.method == "Source-Only"]])
    comparisons = [("Source-Only", "source"), ("loss", "v1") if gate_ablation or mechanism_ablation else ("SSA (fixed BN)", "ssa")]
    if timing_v2:
        comparisons = [("Source-Only", "source"), ("TA-SSA v1", "v1"), ("Hard gate", "hard")]
    for method, suffix in comparisons:
        base = reference[reference.method == method].set_index(["bearing", "seed"])[fields]
        for field in fields:
            scores[f"delta_{field}_vs_{suffix}"] = scores[field] - scores.join(base[field].rename("ref"),
                                                                              on=["bearing", "seed"]).ref
    scores.to_csv(output / "per_seed.csv", index=False)
    summary = scores.groupby(["bearing", "method"], sort=False)[fields].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(output / "per_bearing.csv")
    pd.DataFrame(traces).to_csv(output / "stream.csv", index=False)
    pd.DataFrame(steps).to_csv(output / "optimizer_steps.csv", index=False)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--gate-ablation", action="store_true", help="Compare none, loss and LR gates only")
    group.add_argument("--mechanism-ablation", action="store_true", help="Run v1 and its five planned ablations")
    group.add_argument("--timing-v2", action="store_true", help="Compare timing v2 and three source controls")
    torch.set_num_threads(4)
    validate(**vars(parser.parse_args()))
