"""Train Task A source-only models and select each checkpoint on source validation Macro-RMSE."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.xjtu_sy import TRAIN, VALIDATION, fft_windows, read_signal, source_files
from src.models.backbone_1d import ResNet1D18
from src.utils.device import get_device, seed_everything


def load_source(root, fpt_path):
    with fpt_path.open(encoding="utf-8") as handle:
        audit = {row["bearing"]: row for row in csv.DictReader(handle)}
    signals, labels, slices, strata = [], [], {}, []
    offset = 0
    for name in TRAIN + VALIDATION:
        row = audit[name]
        if not row["fpt"]:
            raise ValueError(f"Missing source FPT: {name}")
        fpt = int(row["fpt"])
        files = source_files(root, name)
        if not 1 <= fpt < len(files) or int(row["files"]) != len(files):
            raise ValueError(f"Invalid FPT or trajectory length for {name}")
        x = np.concatenate([fft_windows(read_signal(p)).astype(np.float32) for p in files])
        idx = np.arange(1, len(files) + 1)
        rul = np.minimum(1, (len(files) - idx) / (len(files) - fpt))
        y = torch.from_numpy(np.repeat(rul, 16).astype(np.float32))
        if not np.isfinite(x).all():
            raise ValueError(f"Invalid spectrum in {name}")
        signals.append(torch.from_numpy(x))
        labels.append(y)
        slices[name] = slice(offset, offset + len(y))
        if name in TRAIN:
            strata.extend([np.arange(offset, offset + 16 * fpt),
                           np.arange(offset + 16 * fpt, offset + len(y))])
        offset += len(y)
    variance, mean = torch.var_mean(torch.cat(signals[:len(TRAIN)]), dim=(0, 2), correction=0)
    mean, std = mean[:, None], variance.sqrt()[:, None]
    x = torch.cat(signals).sub_(mean).div_(std + 1e-6)
    return x, torch.cat(labels), slices, strata, mean, std


@torch.inference_mode()
def predict(model, x, device, batch_size):
    model.eval()
    return torch.cat([model(batch.to(device)).flatten().cpu() for batch in x.split(batch_size)])


def metrics(truth, prediction):
    error = prediction.clamp(0, 1) - truth
    healthy = truth == 1
    return dict(
        rmse=error.square().mean().sqrt().item(), mae=error.abs().mean().item(),
        health_mae=error[healthy].abs().mean().item(),
        degrad_rmse=error[~healthy].square().mean().sqrt().item(),
        asymmetric_score=torch.where(error > 0, (error / .10).expm1(), (-error / .13).expm1()).mean().item(),
    )


def write_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def train(cfg, data, seed, output, checkpoints, device):
    x, y, slices, strata, mean, std = data
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    model = ResNet1D18().to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=cfg["epochs"])
    ckpt = checkpoints / f"{cfg['name']}_seed{seed}_source.pt"
    best = float("inf")
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        n = cfg["samples_per_bearing_per_epoch"] // 2
        indices = np.concatenate([rng.choice(pool, n, replace=len(pool) < n) for pool in strata])
        rng.shuffle(indices)
        loss_total = torch.zeros((), device=device)
        for batch in torch.from_numpy(indices).split(cfg["batch_size"]):
            optim.zero_grad(set_to_none=True)
            prediction = model(x[batch].to(device)).flatten()
            loss = torch.nn.functional.mse_loss(prediction, y[batch].to(device))
            loss.backward()
            optim.step()
            loss_total += loss.detach() * len(batch)
        val = {}
        for name in VALIDATION:
            sl = slices[name]
            prediction = predict(model, x[sl], device, cfg["batch_size"])
            val[name] = metrics(y[sl], prediction)["rmse"]
        score = float(np.mean(list(val.values())))
        if not np.isfinite(score) or not torch.isfinite(loss_total):
            raise FloatingPointError(f"Nonfinite loss/validation score for seed {seed}, epoch {epoch}")
        history.append(dict(epoch=epoch, train_mse=loss_total.item()/len(indices),
                            lr=optim.param_groups[0]["lr"], val_macro_rmse=score, **val))
        if score < best:
            best = score
            temporary = ckpt.with_suffix(".tmp")
            torch.save(dict(model_state_dict=model.state_dict(), norm_mean=mean, norm_std=std,
                            seed=seed, epoch=epoch, val_macro_rmse=score, config=cfg), temporary)
            temporary.replace(ckpt)
        write_rows(output / f"history_seed{seed}.csv", history)
        schedule.step()
        if epoch == 1 or epoch % 10 == 0:
            print(f"seed {seed}, epoch {epoch}, val {score:.5f}, best {best:.5f}", flush=True)
    saved = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    rows = []
    for name, sl in slices.items():
        pred = predict(model, x[sl], device, cfg["batch_size"])
        rows.append(dict(seed=seed, epoch=saved["epoch"], bearing=name,
                         split="train" if name in TRAIN else "validation", **metrics(y[sl], pred)))
    replay = np.mean([r["rmse"] for r in rows if r["split"] == "validation"])
    if not np.isclose(replay, best, rtol=1e-6, atol=1e-7):
        raise RuntimeError("Reloaded checkpoint did not reproduce selected validation score")
    write_rows(output / f"metrics_seed{seed}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/XJTU-SY"))
    parser.add_argument("--output", type=Path, default=Path("outputs/results/task_a"))
    parser.add_argument("--checkpoints", type=Path, default=Path("outputs/checkpoints"))
    parser.add_argument("--config", type=Path, default=Path("configs/xjtu_speed_extrap.yaml"))
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if tuple(cfg["train_bearings"]) != TRAIN or tuple(cfg["val_bearings"]) != VALIDATION:
        raise ValueError("Config does not match the audited Task A source split")
    torch.set_num_threads(min(6, torch.get_num_threads()))
    device = get_device()
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    data = load_source(args.root, args.output / "source_fpt.csv")
    for seed in args.seeds or cfg["seeds"]:
        train(cfg, data, seed, args.output, args.checkpoints, device)
