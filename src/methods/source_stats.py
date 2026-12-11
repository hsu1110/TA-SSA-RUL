"""Source-only summaries shared by the chronological RUL adapters."""

import hashlib
from pathlib import Path

import pandas as pd
import torch

from src.datasets.xjtu_sy import TRAIN
from src.models.backbone_1d import ResNet1D18


CHECKPOINTS = Path("outputs/checkpoints")
RESULTS = Path("outputs/results/task_a")
VALIDATION_RESULTS = RESULTS / "tta_validation"


def selected_checkpoint(row):
    path = CHECKPOINTS / f"xjtu_speed_extrap_seed{row.seed}_source.pt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != row.sha256:
        raise ValueError(f"Checkpoint hash mismatch for {path}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["seed"] != row.seed or saved["epoch"] != row.epoch or tuple(saved["config"]["train_bearings"]) != TRAIN:
        raise ValueError(f"Unexpected seed, epoch or split in {path}")
    model = ResNet1D18().eval()
    model.load_state_dict(saved["model_state_dict"])
    return model, saved["norm_mean"], saved["norm_std"]


def selections():
    return pd.read_csv(RESULTS / "checkpoint_selection.csv").itertuples(index=False)


def stats_path(seed):
    return CHECKPOINTS / f"xjtu_speed_extrap_seed{seed}_source_stats.pt"


def soft_histogram(values, low, high, cuts, temperature):
    normalized = (values - low) / (high - low).clamp_min(1e-6)
    bias = -torch.cat((cuts.new_zeros(1), cuts.cumsum(0)))
    slopes = torch.arange(1, len(bias) + 1, dtype=values.dtype, device=values.device)
    logits = normalized.unsqueeze(-1) * slopes + bias
    return (logits / temperature).softmax(dim=-1).mean(dim=0)


def source_statistics(features, healthy_counts, head, k=32):
    # Each trajectory carries the same mass regardless of its number of windows.
    z = [values.double().cpu() for values in features]
    mu = torch.stack([x.mean(0) for x in z]).mean(0)
    centered = [x - mu for x in z]
    cov = torch.stack([(x.T @ x) / len(x) for x in centered]).mean(0)
    eig, basis = torch.linalg.eigh(cov)
    basis = basis[:, -k:].flip((1,))
    var = eig[-k:].flip((0,)).clamp_min(1e-8)
    projected = [x @ basis for x in centered]
    healthy = [x[:n] for x, n in zip(projected, healthy_counts, strict=True)]
    mu_h = torch.stack([x.mean(0) for x in healthy]).mean(0)
    var_h = torch.stack([((x - mu_h)**2).mean(0) for x in healthy]).mean(0)
    within = torch.stack([(x.var(0, unbiased=False) + 1e-6).sqrt() for x in healthy]).mean(0)
    # Independently check the equal-bearing projected moments and PCA normalization.
    torch.testing.assert_close(basis.T @ basis, torch.eye(k, dtype=torch.float64))
    torch.testing.assert_close(torch.stack([x.mean(0) for x in projected]).mean(0), torch.zeros_like(var))
    torch.testing.assert_close(torch.stack([x.square().mean(0) for x in projected]).mean(0), var,
                               rtol=1e-6, atol=1e-8)
    weight = head.weight.detach().double()
    values = [torch.cat([x, x @ weight.T + head.bias.detach().double()], dim=1) for x in z]
    low = torch.stack([x.amin(0) for x in values]).amin(0)
    high = torch.stack([x.amax(0) for x in values]).amax(0)
    cuts = torch.linspace(0, 1, 7, dtype=torch.float64)
    temperature = .01
    probabilities = []
    for x in values:
        counts = sum(len(chunk) * soft_histogram(chunk, low, high, cuts, temperature) for chunk in x.split(512))
        probabilities.append(counts / len(x))
    hist = torch.stack(probabilities).mean(0)
    torch.testing.assert_close(hist.sum(1), torch.ones_like(low))
    tensors = dict(mu_S=mu, V_s=basis, alpha=1 + (weight @ basis).flatten().abs(), var_all=var,
                   mu_H=mu_h, var_H=var_h, std_H=(var_h + 1e-6).sqrt(), std_H_within=within,
                   fr_min=low, fr_max=high, fr_cuts=cuts, fr_prob=hist)
    if not all(t.isfinite().all() for t in tensors.values()):
        raise ValueError("Nonfinite source summary")
    return dict(**{key: t.float() for key, t in tensors.items()}, K=k, fr_temperature=temperature,
                explained_var_ratio=(eig[-k:].sum() / eig.sum()).item(), train_bearings=list(TRAIN),
                windows=[len(x) for x in z], healthy_windows=healthy_counts)
