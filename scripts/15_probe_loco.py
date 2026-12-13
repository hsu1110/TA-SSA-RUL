"""Reproduce LOCO v2 features and isolate calibration length and update timing."""
import argparse
import copy
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

run = import_module("13_replay_source_loco")
fit = run.fit
from src.methods.ta_ssa_v2 import TimingAdapter

OUT = fit.OUT / "diagnostics"
CACHE = Path("data/processed/loco_diagnostics")


class CalibrationProbe(TimingAdapter):
    """Change only the number of files used to calibrate the frozen monitor."""

    def __init__(self, model, stats, files):
        super().__init__(model, stats)
        self.files = files

    @torch.no_grad()
    def update_gate(self, x):
        # The adapter's real t still determines the original 3/1 Adam schedule.
        if self.t < self.files - 3:
            self.initial.append(self.project(self.encoder_frozen(x)))
            self.t += 1
            return
        self.t -= self.files - 3
        super().update_gate(x)
        self.t += self.files - 3


@torch.no_grad()
def calibration(adapter, projections):
    initial = projections.flatten(0, 1)
    radii = adapter.radii(initial)
    rng = torch.Generator().manual_seed(0)
    idx = torch.randint(len(initial), (200, 16), generator=rng)
    bootstrap = radii[idx].mean(1)
    center = bootstrap.mean().item()
    std = bootstrap.std(correction=0).item()
    np.testing.assert_allclose([center, max(std, .1*center)+1e-6], [adapter.drift, adapter.scale], rtol=1e-6)
    return [center, std, adapter.scale, adapter.threshold, radii.reshape(-1,16).mean(1).std(correction=0).item()]


def adapt(stream, model, stats, source_pc, files):
    adapter = CalibrationProbe(copy.deepcopy(model), stats, files)
    traces, scores, snapshots, features = [], [], [], []
    for i, batch in enumerate(stream, 1):
        pred, drift, gamma = adapter.adapt_and_predict(batch)
        if i == files:
            calib = calibration(adapter, source_pc[:i])
        scores.append(pred)
        traces.append([adapter.raw_distance, drift, gamma, len(adapter.last_steps)])
        if files == 3:
            with torch.no_grad():
                snapshots.append(parameters_to_vector(adapter.affine))
                features.append(adapter.project(adapter.model.extract_features(batch)))
    run.validation.check_frozen(adapter.model, model.state_dict())
    result = dict(pred=torch.stack(scores), calib=np.array(calib), trace=np.array(traces))
    if files == 3:
        result.update(pc=torch.stack(features), snapshots=snapshots)
    return result


@torch.no_grad()
def freeze_after(model, stream, snapshots, original, cutoff):
    # Offline counterfactual: replay later inputs with the saved state after cutoff.
    net = copy.deepcopy(model)
    affine = [p for m in net.encoder.modules() if isinstance(m, torch.nn.BatchNorm1d) for p in m.parameters()]
    vector_to_parameters(snapshots[cutoff-1], affine)
    tail = torch.cat([net(batch).flatten() for batch in stream[cutoff:].flatten(0,1).split(64)])
    return torch.cat([original[:cutoff], tail.reshape(-1,16)])


def probe(cfg, record, bearing, raw):
    model, mean, std, stats = run.load_fold(cfg, record)
    stream = (raw-mean)/(std+1e-6)
    with torch.no_grad():
        z = torch.stack([model.extract_features(x) for x in stream])
        source_pc = torch.stack([(x-stats["mu_S"]) @ stats["V_s"] for x in z])
        source_pred = torch.stack([model.predict_from_features(x).flatten() for x in z])
        readout = (model.head.weight @ stats["V_s"]).flatten()
    base = adapt(stream, model, stats, source_pc, 3)
    long = adapt(stream, model, stats, source_pc, 10)
    filename = f"{bearing}_{record.seed}.npz"
    with np.load(fit.OUT / cfg["name"] / "replays" / filename) as ref:
        assert ref["checkpoint_sha256"].item() == record.checkpoint_sha256
        assert ref["stats_sha256"].item() == record.stats_sha256
        assert ref["methods"].tolist() == list(run.METHODS)
        np.testing.assert_array_equal(source_pred.numpy(), ref["predictions"][0])
        np.testing.assert_array_equal(base["pred"].numpy(), ref["predictions"][3])
        np.testing.assert_array_equal(base["trace"], ref["traces"][2][:,[0,1,3,4]])
    torch.testing.assert_close(base["pred"][:3], long["pred"][:3], atol=0, rtol=0)
    fpt = int(pd.read_csv(fit.RESULTS / "source_fpt.csv").set_index("bearing").at[bearing, "fpt"])
    after3 = freeze_after(model, stream, base["snapshots"], base["pred"], 3)
    capped = freeze_after(model, stream, base["snapshots"], base["pred"], fpt)
    if base["trace"][fpt:,3].sum() == 0:
        torch.testing.assert_close(capped, base["pred"], atol=2e-6, rtol=1e-5)
        capped = base["pred"]
    result = dict(source=source_pred, v2=base["pred"], ten=long["pred"], after3=after3, capped=capped,
                  source_pc=source_pc, v2_pc=base["pc"], readout=readout, anchor=stats["mu_H"],
                  weights=stats["alpha"]/stats["alpha"].sum(), within=stats["std_H_within"],
                  calib3=base["calib"], calib10=long["calib"], trace3=base["trace"], trace10=long["trace"],
                  fpt=fpt, checkpoint=record.checkpoint_sha256, stats=record.stats_sha256)
    path = CACHE / filename
    temp = path.with_suffix(".partial.npz")
    np.savez_compressed(temp, **result)
    temp.replace(path)
    print(cfg["name"], bearing, record.seed, "verified", flush=True)


def main(source, resume):
    cfg = fit.fold(source)
    CACHE.mkdir(parents=True, exist_ok=True)
    selection = pd.read_csv(fit.OUT / cfg["name"] / "selection.csv")
    assert selection.seed.tolist() == cfg["seeds"]
    for bearing in cfg["target_bearings"]:
        files = run.source_files(fit.ROOT, bearing)
        raw = torch.from_numpy(np.stack([run.fft_windows(run.read_signal(p)).astype("float32") for p in files]))
        for record in selection.itertuples():
            if resume and (CACHE / f"{bearing}_{record.seed}.npz").exists():
                continue
            probe(cfg, record, bearing, raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=int, choices=(1,2), required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    main(args.source, args.resume)
