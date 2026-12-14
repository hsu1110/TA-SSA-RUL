"""Fill missing early baseline and single-mechanism cells on the v4 LOCO split."""
import argparse
import copy
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch

run = import_module("13_replay_source_loco")
from src.methods.ta_ssa import FrozenBNSSA, TASSAAdapter
from src.methods.online_rul import OnlineRUL

CACHE = Path("data/processed/loco_controls")
ABLATIONS = {"no_gate": dict(gate_mode="none"), "lr_gate": dict(gate_mode="lr"),
             "life": dict(healthy_anchor=False), "monitor": dict(frozen_monitor=False),
             "kl": dict(loss_type="kl")}
BASELINES = ["BN-adapt", "FR", "SSA", "SSA (fixed BN)"]
METHODS = list(ABLATIONS) + BASELINES


def replay(method, stream, model, stats):
    net = copy.deepcopy(model)
    if method in ABLATIONS:
        adapter = TASSAAdapter(net, stats, **ABLATIONS[method])
    elif method == "SSA (fixed BN)":
        adapter = FrozenBNSSA(net, stats)
    else:
        adapter = OnlineRUL(method, net, stats)
    pred = []
    for batch in stream:
        result = adapter.adapt_and_predict(batch)
        pred.append(result[0] if method in ABLATIONS else result)
    if isinstance(adapter, FrozenBNSSA):
        run.validation.check_frozen(net, model.state_dict())
        if getattr(adapter, "encoder_frozen", None) is not None:
            run.validation.check_frozen(adapter.encoder_frozen, model.encoder.state_dict())
    else:
        assert all(int(b.num_batches_tracked) - int(model.state_dict()[name+".num_batches_tracked"]) == len(stream)
                   for name, b in net.named_modules() if isinstance(b, torch.nn.BatchNorm1d))
        for name, parameter in net.named_parameters():
            if not parameter.requires_grad:
                assert torch.equal(parameter, model.state_dict()[name])
    return torch.stack(pred).numpy()


def main(seed):
    CACHE.mkdir(exist_ok=True, parents=True)
    for source in (2, 1):
        cfg = run.fit.fold(source)
        selection = pd.read_csv(run.fit.OUT / cfg["name"] / "selection.csv")
        row = next(r for r in selection.itertuples() if r.seed == seed)
        model, mean, std, stats = run.load_fold(cfg, row)
        for name in cfg["target_bearings"]:
            files = run.source_files(run.fit.ROOT, name)
            raw = np.stack([run.fft_windows(run.read_signal(p)).astype("float32") for p in files])
            stream = (torch.from_numpy(raw)-mean)/(std+1e-6)
            scores = []
            for method in METHODS:
                pred = replay(method, stream, model, stats)
                assert pred.shape == (len(files), 16) and np.isfinite(pred).all()
                scores.append(pred)
            path = CACHE / f"{name}_{seed}.npz"
            tmp = path.with_suffix(".partial.npz")
            np.savez_compressed(tmp, pred=np.stack(scores), methods=METHODS, seed=seed, bearing=name,
                                fold=cfg["name"], checkpoint_sha256=row.checkpoint_sha256,
                                stats_sha256=row.stats_sha256)
            tmp.replace(path)
            print(cfg["name"], name, seed, "9 controls complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 123, 2026), required=True)
    torch.set_num_threads(4)
    main(parser.parse_args().seed)
