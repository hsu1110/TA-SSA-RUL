"""Check the source fallback on chronological raw signals, without reading labels."""
import argparse
import copy
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch

run = import_module("13_replay_source_loco")
from src.methods.ta_ssa_fallback import SourceFallback


def main(source):
    cfg = run.fit.fold(source)
    folder = run.fit.OUT / cfg["name"]
    selected = pd.read_csv(folder / "selection.csv")
    assert selected.seed.tolist() == cfg["seeds"]
    models = [run.load_fold(cfg, r) for r in selected.itertuples()]
    out = Path("data/processed/loco_fallback")
    out.mkdir(parents=True, exist_ok=True)
    for bearing in cfg["target_bearings"]:
        adapters = [SourceFallback(copy.deepcopy(m), stats) for m, _, _, stats in models]
        preds, flags = [], []
        for path in run.source_files(run.fit.ROOT, bearing):
            raw = torch.from_numpy(run.fft_windows(run.read_signal(path)).astype("float32"))
            preds.append([a.adapt_and_predict((raw-mean)/(std+1e-6))[0].numpy()
                          for a, (_, mean, std, _) in zip(adapters, models, strict=True)])
            flags.append([a.switched for a in adapters])
        for i, record in enumerate(selected.itertuples()):
            model = models[i][0]
            run.validation.check_frozen(adapters[i].model, model.state_dict())
            run.validation.check_frozen(adapters[i].encoder_frozen, model.encoder.state_dict())
            name = f"{bearing}_{record.seed}.npz"
            pred, mask = np.array(preds)[:, i], np.array(flags)[:, i]
            with np.load(folder / "replays" / name) as old:
                assert old["checkpoint_sha256"].item() == record.checkpoint_sha256
                assert old["stats_sha256"].item() == record.stats_sha256
                assert old["methods"].tolist() == list(run.METHODS)
                np.testing.assert_array_equal(mask, old["traces"][-1, :, 4] == 0)
                baseline, v2 = old["predictions"][[0, -1]]
                np.testing.assert_array_equal(pred, np.where(mask[:, None], baseline, v2))
            np.savez_compressed(out / name, pred=pred, switched=mask, seed=record.seed, bearing=bearing)
        print(cfg["name"], bearing, "online outputs verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    main(args.source)
