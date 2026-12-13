"""Fit Task A leave-one-condition-out models and source summaries for conditions 1 and 2."""
import argparse
import hashlib
from importlib import import_module
from pathlib import Path
import sys

import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.xjtu_sy import SOURCE_LENGTHS, TRAIN, VALIDATION
from src.methods.source_stats import CHECKPOINTS, RESULTS, source_statistics
from src.models.backbone_1d import ResNet1D18
from src.utils.device import get_device

training = import_module("02_train_source")
ROOT = Path("data/raw/XJTU-SY")
OUT = RESULTS / "source_loco"
WEIGHTS = CHECKPOINTS / "source_loco"


def fold(source):
    if source not in (1, 2):
        raise ValueError("Only Task A source conditions 1 and 2 are eligible")
    cfg = yaml.safe_load(Path("configs/xjtu_speed_extrap.yaml").read_text(encoding="utf-8"))
    prefix = f"Bearing{source}_"
    cfg.update(name=f"c{source}_to_c{3-source}",
               train_bearings=[b for b in TRAIN if b.startswith(prefix)],
               val_bearings=[b for b in VALIDATION if b.startswith(prefix)],
               target_bearings=[b for b in SOURCE_LENGTHS if b.startswith(f"Bearing{3-source}_")])
    if tuple(map(len, (cfg["train_bearings"], cfg["val_bearings"], cfg["target_bearings"]))) != (4, 1, 5):
        raise ValueError("Unexpected source split")
    return cfg


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paths(cfg, seed):
    model = WEIGHTS / f"{cfg['name']}_seed{seed}_source.pt"
    return model, model.with_stem(model.stem + "_stats")


@torch.inference_mode()
def summarize(cfg, seed, data, out):
    ckpt, stats_path = paths(cfg, seed)
    saved = torch.load(ckpt, map_location="cpu", weights_only=True)
    history = pd.read_csv(out / f"history_seed{seed}.csv")
    best = history.loc[history.val_macro_rmse.idxmin()]
    if (len(history) != cfg["epochs"] or saved["epoch"] != best.epoch or
            saved["seed"] != seed or saved["config"] != cfg):
        raise ValueError("Checkpoint does not match source-only selection")
    x, y, slices, _, mean, std = data
    torch.testing.assert_close(mean, saved["norm_mean"])
    torch.testing.assert_close(std, saved["norm_std"])
    model = ResNet1D18().eval()
    model.load_state_dict(saved["model_state_dict"])
    features, counts = [], []
    for bearing in cfg["train_bearings"]:
        sl = slices[bearing]
        features.append(torch.cat([model.extract_features(batch) for batch in x[sl].split(64)]))
        counts.append(int((y[sl] == 1).sum()))
    stats = source_statistics(features, counts, model.head)
    # The shared v1 routine labels its result with the original eight-bearing split.
    stats.update(train_bearings=cfg["train_bearings"], seed=seed, epoch=saved["epoch"], checkpoint_sha256=digest(ckpt))
    tmp = stats_path.with_suffix(".tmp")
    torch.save(stats, tmp)
    tmp.replace(stats_path)
    return dict(fold=cfg["name"], seed=seed, epoch=saved["epoch"], validation=cfg["val_bearings"][0],
                val_rmse=best.val_macro_rmse, training=",".join(cfg["train_bearings"]),
                windows=sum(stats["windows"]), healthy_windows=sum(counts), k=stats["K"],
                explained=stats["explained_var_ratio"], checkpoint_sha256=digest(ckpt), stats_sha256=digest(stats_path))


def fit(source, resume):
    cfg = fold(source)
    out = OUT / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    data = training.load_source(ROOT, RESULTS / "source_fpt.csv", cfg["train_bearings"], cfg["val_bearings"])
    selected = []
    for seed in cfg["seeds"]:
        done = out / f"metrics_seed{seed}.csv"
        if not resume or not done.exists():
            done.unlink(missing_ok=True)
            training.train(cfg, data, seed, out, WEIGHTS, get_device())
        selected.append(summarize(cfg, seed, data, out))
        training.write_rows(out / "selection.csv", selected)
        print(cfg["name"], seed, "selected", selected[-1]["epoch"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=int, choices=(1, 2), required=True)
    parser.add_argument("--resume", action="store_true", help="Reuse completed source runs after interruption")
    args = parser.parse_args()
    torch.set_num_threads(4)
    fit(args.source, args.resume)
