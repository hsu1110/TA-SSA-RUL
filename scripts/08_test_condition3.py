"""Replay locked Task A methods on condition 3. Score only after every replay finishes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.xjtu_sy import channel_rms, fft_windows, read_signal
from src.methods.online_rul import METHODS, OnlineRUL
from src.methods.source_stats import RESULTS, selected_checkpoint, stats_path
from src.methods.ta_ssa import FrozenBNSSA, TASSAAdapter

LOCK = Path("configs/task_a_v1_lock.json")
OUT = RESULTS / "condition3_v1"
CACHE = Path("data/processed/task_a_condition3")
RAW = Path("data/raw/XJTU-SY/40Hz10kN")
# Complete trajectory lengths in the original six-volume archive.
LENGTHS = dict(Bearing3_1=2538, Bearing3_2=2496, Bearing3_3=371, Bearing3_4=1515, Bearing3_5=114)
TRACE = ("gamma", "drift", "raw_distance", "threshold", "steps", "update_l2", "step_path")
ABLATION_OUT = RESULTS / "condition3_ablation"
ABLATIONS = {
    "none": {"gate_mode": "none"},
    "all_life_anchor": {"healthy_anchor": False},
    "hard_gate": {"gate_mode": "hard"},
    "adaptive_monitor": {"frozen_monitor": False},
    "healthy_kl": {"loss_type": "kl"},
}


def protocol():
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    for path, digest in lock["source_files_sha256_lf"].items():
        content = Path(path).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Locked source changed: {path}")
    return lock


def prepare(bearing):
    protocol()
    files = sorted((RAW / bearing).glob("*.csv"), key=lambda p: int(p.stem))
    if [p.stem for p in files] != [str(i) for i in range(1, LENGTHS[bearing] + 1)]:
        raise ValueError(f"Incomplete trajectory: {bearing}, {len(files)} files")
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{bearing}.partial.npy"
    features = np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=(len(files), 16, 2, 1024))
    rms = []
    for idx, p in enumerate(files):
        signal = read_signal(p)
        features[idx] = fft_windows(signal)
        rms.append(channel_rms(signal))
    features.flush()
    del features
    np.save(CACHE / f"{bearing}_rms.npy", rms)
    path.replace(CACHE / f"{bearing}.npy")


def replay(bearing, seed, ablations=False):
    lock = protocol()
    row = SimpleNamespace(**next(r for r in lock["checkpoints"] if r["seed"] == seed))
    if hashlib.sha256(stats_path(seed).read_bytes()).hexdigest() != row.stats_sha256:
        raise ValueError(f"Source statistics changed: {seed}")
    stats = torch.load(stats_path(seed), map_location="cpu", weights_only=True)
    if stats["checkpoint_sha256"] != row.sha256 or stats["seed"] != seed:
        raise ValueError(f"Checkpoint and source statistics mismatch: {seed}")
    batches = np.load(CACHE / f"{bearing}.npy", mmap_mode="c")
    if batches.shape != (LENGTHS[bearing], 16, 2, 1024):
        raise ValueError(bearing)
    methods = list(ABLATIONS) if ablations else lock["methods"]
    predictions, traces = [], []
    for method in methods:
        trace = []
        model, mean, std = selected_checkpoint(row)
        if method in METHODS:
            adapter = OnlineRUL(method, model, stats)
        elif method == "SSA (fixed BN)":
            adapter = FrozenBNSSA(model, stats)
        elif method == "TA-SSA v1" or method in ABLATIONS:
            options = lock["v1"] | ABLATIONS.get(method, {})
            adapter = TASSAAdapter(model, stats, **options)
        else:
            raise ValueError(method)
        fixed = {name for name, p in model.named_parameters() if not p.requires_grad}
        if method not in METHODS or method == "Source-Only":
            fixed.update(name for name, _ in model.named_buffers())
        original = {name: t.clone() for name, t in model.state_dict().items() if name in fixed}
        result = []
        for file_idx, batch in enumerate(batches, 1):
            x = (torch.from_numpy(batch) - mean) / (std + 1e-6)
            if isinstance(adapter, TASSAAdapter):
                before = parameters_to_vector(adapter.affine).detach()
                pred, drift, gamma = adapter.adapt_and_predict(x)
                after = parameters_to_vector(adapter.affine).detach()
                net = (after - before).double().norm().item()
                steps = adapter.last_steps
                expected = 0 if gamma < .001 else (3 if file_idx <= 3 else 1)
                if len(steps) != expected or (not steps and net != 0):
                    raise AssertionError("Gate and measured update disagree")
                trace.append([gamma, drift, adapter.raw_distance, adapter.threshold,
                              len(steps), net, sum(s["step_l2"] for s in steps)])
            else:
                pred = adapter.adapt_and_predict(x)
            result.append(pred)
        state = model.state_dict()
        if any(not torch.equal(state[name], t) for name, t in original.items()):
            raise AssertionError(f"Changed frozen state: {method}")
        if method in METHODS:
            expected = len(batches) if method in ("SSA", "FR") else 0
            if adapter.steps != expected:
                raise AssertionError(f"Optimizer count: {method}")
        pred = torch.stack(result)
        if not pred.isfinite().all():
            raise FloatingPointError(f"{bearing} {seed} {method}")
        predictions.append(pred.numpy())
        if trace:
            traces.append(trace)
        print(f"{bearing}, seed {seed}: {method}", flush=True)
    folder = (ABLATION_OUT if ablations else OUT) / "replays"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{bearing}_{seed}.partial.npz"
    np.savez_compressed(path, predictions=predictions, methods=methods, trace=traces if ablations else traces[0],
                        columns=TRACE, overrides=json.dumps(ABLATIONS if ablations else {}, sort_keys=True),
                        lock_sha256=hashlib.sha256(LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest())
    path.replace(folder / f"{bearing}_{seed}.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "replay", "ablate"])
    parser.add_argument("bearing", choices=LENGTHS)
    parser.add_argument("--seed", type=int, choices=[42, 123, 2026])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.bearing)
    else:
        if args.seed is None:
            parser.error("replay and ablate require --seed")
        torch.set_num_threads(4)
        replay(args.bearing, args.seed, ablations=args.action == "ablate")
