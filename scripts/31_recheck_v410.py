"""Fresh TA-SSA v4-10 single-readout replay for the two source folds, without FPT."""
import copy
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch

v4 = import_module("25_replay_loco_v4")
fit, run = v4.fit, v4.run
OUT = fit.OUT / "robustness"


def verify():
    rows = []
    for source in (1, 2):
        cfg = fit.fold(source)
        selection = pd.read_csv(fit.OUT/cfg["name"]/"selection.csv")
        assert selection.seed.tolist() == [42, 123, 2026]
        models = [run.load_fold(cfg, row) for row in selection.itertuples()]
        for bearing in cfg["target_bearings"]:
            adapters = [v4.V4Adapter(copy.deepcopy(net), stats, (10,)) for net, _, _, stats in models]
            results = [[] for _ in models]
            for path in run.source_files(fit.ROOT, bearing):
                raw = torch.from_numpy(run.fft_windows(run.read_signal(path)).astype("float32"))
                for (net, mean, std, _), a, dest in zip(models, adapters, results, strict=True):
                    src, kept, mixed, w = a.adapt_and_predict((raw-mean)/(std+1e-6))
                    trace = (a.raw_distance, a.drift, a.threshold, a.gamma, len(a.last_steps),
                             sum(s["step_l2"] for s in a.last_steps))
                    dest.append((torch.stack([src, kept, mixed[0]]).numpy(), w.item(), trace))
            for (net, *_), a, records, row in zip(models, adapters, results, selection.itertuples(), strict=True):
                run.validation.check_frozen(a.model, net.state_dict())
                run.validation.check_frozen(a.encoder_frozen, net.encoder.state_dict())
                pred, w, trace = map(np.stack, zip(*records))
                with np.load(v4.CACHE/f"{bearing}_{row.seed}.npz") as old:
                    for k in ("checkpoint_sha256", "stats_sha256", "seed"):
                        assert old[k].item() == getattr(row, k)
                    assert old["fold"].item() == cfg["name"] and old["bearing"].item() == bearing
                    assert old["methods"].tolist() == v4.METHODS
                    ref = old["pred"][[0,1,-1]]
                    np.testing.assert_array_equal(pred.swapaxes(0,1), ref)
                    np.testing.assert_array_equal(trace, old["trace"])
                    np.testing.assert_array_equal(w, old["weights"][-1])
                rows.append(dict(fold=cfg["name"], bearing=bearing, seed=row.seed, files=len(w),
                                 checkpoint_sha256=row.checkpoint_sha256, stats_sha256=row.stats_sha256,
                                 windows=len(w)*16, max_abs_error=np.abs(pred[:,2]-ref[-1]).max(),
                                 weights_exact=True, trajectory_exact=True,
                                 cache_sha256=fit.digest(v4.CACHE/f"{bearing}_{row.seed}.npz")))
            print(cfg["name"], bearing, "3 seeds matched", flush=True)
    assert len(rows) == 30
    OUT.mkdir(exist_ok=True)
    tmp = OUT/"replay_check.partial.csv"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(OUT/"replay_check.csv")


if __name__ == "__main__":
    torch.set_num_threads(4)
    verify()
