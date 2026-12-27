"""Dual-scale overlapping window pipeline for XJTU-SY source LOCO (Conditions 1 & 2 only)."""

import csv
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from src.datasets.xjtu_sy import SOURCE_LENGTHS, TRAIN, VALIDATION, read_signal, source_files

DEFAULT_CACHE = Path("data/processed/dual_scale/xjtu_welch_w2048_s1024.pt")


def welch_log_spectrum(
    signal: np.ndarray,
    window_size: int = 2048,
    stride: int = 1024,
) -> np.ndarray:
    """Compute Hann-windowed overlapping log1p(|rfft|) Welch average spectrum.

    Parameters
    ----------
    signal : np.ndarray
        Raw dual-channel vibration signal of shape (32768, 2).
    window_size : int
        Sub-window length in samples (default 2048).
    stride : int
        Sub-window hop size in samples (default 1024 -> 50% overlap, 31 windows).

    Returns
    -------
    np.ndarray
        Float32 array of shape (2, window_size // 2), DC bin removed.
    """
    if signal.ndim != 2 or signal.shape[1] != 2:
        raise ValueError(f"Expected signal shape (T, 2), got {signal.shape}")
    if len(signal) < window_size or stride <= 0:
        raise ValueError(f"Invalid window_size={window_size}, stride={stride} for length {len(signal)}")
    starts = range(0, len(signal) - window_size + 1, stride)
    hann = np.hanning(window_size).astype(np.float64)[:, None]
    # Collect (n_windows, 2, window_size)
    segments = np.stack([signal[s:s + window_size] * hann for s in starts], axis=0).transpose(0, 2, 1)
    mag = np.abs(np.fft.rfft(segments, axis=-1))[..., 1:]
    spec = np.log1p(mag).mean(axis=0).astype(np.float32)
    if not np.isfinite(spec).all():
        raise ValueError("Nonfinite Welch log spectrum")
    return spec


def _assert_no_cond3(bearings: Sequence[str]) -> None:
    for b in bearings:
        if b.startswith("Bearing3_"):
            raise ValueError(f"Condition 3 bearing {b} is strictly prohibited in source LOCO pipeline")


def load_or_cache_welch(
    root: Path,
    bearings: Sequence[str],
    cache_path: Path = DEFAULT_CACHE,
    window_size: int = 2048,
    stride: int = 1024,
) -> dict[str, torch.Tensor]:
    """Load or build unnormalized per-bearing Welch log-spectrum tensors.

    Only raw unnormalized tensors `{bearing: FloatTensor(N_files, 2, 1024)}` are cached.
    """
    _assert_no_cond3(bearings)
    cached: dict[str, torch.Tensor] = {}
    if cache_path.exists():
        loaded = torch.load(cache_path, map_location="cpu", weights_only=True)
        if isinstance(loaded, dict):
            # Guard against accidental normalization stats inside cache
            for key, val in loaded.items():
                if not key.startswith("Bearing"):
                    raise ValueError(f"Unexpected non-bearing key in Welch cache: {key}")
                cached[key] = val
    updated = False
    for name in bearings:
        if name in cached:
            expected_len = SOURCE_LENGTHS[name]
            expected_shape = (expected_len, 2, window_size // 2)
            if tuple(cached[name].shape) != expected_shape:
                raise ValueError(f"Cache shape mismatch for {name}: {cached[name].shape} vs {expected_shape}")
            continue
        files = source_files(root, name)
        arr = np.stack([welch_log_spectrum(read_signal(p), window_size, stride) for p in files], axis=0)
        tensor = torch.from_numpy(arr)
        if not tensor.isfinite().all():
            raise ValueError(f"Nonfinite cached spectrum for {name}")
        cached[name] = tensor
        updated = True
    if updated:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        torch.save(cached, tmp)
        tmp.replace(cache_path)
    return {name: cached[name] for name in bearings}


def build_causal_sequences(snapshots: torch.Tensor, seq_len: int = 16) -> torch.Tensor:
    """Build strictly causal overlapping sequences with left-padding of the first snapshot.

    Parameters
    ----------
    snapshots : torch.Tensor
        Tensor of shape (N, C, F).
    seq_len : int
        Number of consecutive snapshots in each causal window.

    Returns
    -------
    torch.Tensor
        Tensor of shape (N, seq_len, C, F). Index t contains
        [max(0, t-seq_len+1), ..., t] with leading copies of index 0 when t < seq_len - 1.
    """
    if snapshots.ndim != 3:
        raise ValueError(f"Expected (N, C, F), got {tuple(snapshots.shape)}")
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if seq_len == 1:
        return snapshots.unsqueeze(1)
    pad = snapshots[0:1].expand(seq_len - 1, -1, -1)
    padded = torch.cat([pad, snapshots], dim=0)
    # unfold(0, seq_len, 1) -> (N, C, F, seq_len)
    return padded.unfold(0, seq_len, 1).permute(0, 3, 1, 2).contiguous()


def build_causal_embedding_sequences(embeddings: torch.Tensor, seq_len: int = 16) -> torch.Tensor:
    """Build causal sliding windows over snapshot embeddings (N, D) -> (N, seq_len, D)."""
    if embeddings.ndim != 2:
        raise ValueError(f"Expected (N, D), got {tuple(embeddings.shape)}")
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if seq_len == 1:
        return embeddings.unsqueeze(1)
    pad = embeddings[0:1].expand(seq_len - 1, -1)
    padded = torch.cat([pad, embeddings], dim=0)
    # unfold(0, seq_len, 1) -> (N, D, seq_len) -> (N, seq_len, D)
    return padded.unfold(0, seq_len, 1).permute(0, 2, 1).contiguous()


def piecewise_linear_rul(n_files: int, fpt: int) -> torch.Tensor:
    """1-indexed piecewise linear RUL: t <= fpt -> 1.0, t > fpt -> (N - t) / (N - fpt)."""
    if not (1 <= fpt < n_files):
        raise ValueError(f"Invalid fpt={fpt} for n_files={n_files}")
    idx = np.arange(1, n_files + 1, dtype=np.float64)
    rul = np.minimum(1.0, (n_files - idx) / (n_files - fpt))
    return torch.from_numpy(rul.astype(np.float32))


def locosplit_bearings(source_cond: int) -> tuple[list[str], list[str], list[str]]:
    if source_cond not in (1, 2):
        raise ValueError(f"source_cond must be 1 or 2, got {source_cond}")
    src_prefix = f"Bearing{source_cond}_"
    tgt_prefix = f"Bearing{3 - source_cond}_"
    train = [b for b in TRAIN if b.startswith(src_prefix)]
    val = [b for b in VALIDATION if b.startswith(src_prefix)]
    target = [b for b in SOURCE_LENGTHS if b.startswith(tgt_prefix)]
    if (len(train), len(val), len(target)) != (4, 1, 5):
        raise ValueError(f"Unexpected LOCO split sizes: {len(train)}, {len(val)}, {len(target)}")
    return train, val, target


def load_loco_fold(
    root: Path,
    fpt_csv: Path,
    source_cond: int,
    cache_path: Path = DEFAULT_CACHE,
    window_size: int = 2048,
    stride: int = 1024,
) -> dict:
    """Load one normalized Source LOCO fold (snapshots + labels + FPTs).

    Normalization statistics (norm_mean, norm_std) are computed strictly on the 4 training bearings.
    """
    train_b, val_b, target_b = locosplit_bearings(source_cond)
    all_b = train_b + val_b + target_b
    raw_map = load_or_cache_welch(root, all_b, cache_path=cache_path, window_size=window_size, stride=stride)

    with fpt_csv.open(encoding="utf-8") as handle:
        audit = {row["bearing"]: row for row in csv.DictReader(handle)}

    fpts: dict[str, int] = {}
    labels: dict[str, torch.Tensor] = {}
    for name in all_b:
        row = audit[name]
        if not row["fpt"]:
            raise ValueError(f"Missing FPT for {name}")
        fpt = int(row["fpt"])
        n_files = raw_map[name].shape[0]
        if int(row["files"]) != n_files:
            raise ValueError(f"File count mismatch for {name}: {row['files']} vs {n_files}")
        fpts[name] = fpt
        labels[name] = piecewise_linear_rul(n_files, fpt)

    train_cat = torch.cat([raw_map[b] for b in train_b], dim=0)
    var, mean = torch.var_mean(train_cat, dim=(0, 2), correction=0)
    norm_mean = mean[:, None].contiguous()
    norm_std = var.sqrt()[:, None].contiguous()

    snapshots = {name: (raw_map[name] - norm_mean) / (norm_std + 1e-6) for name in all_b}
    return dict(
        name=f"c{source_cond}_to_c{3 - source_cond}",
        source_cond=source_cond,
        train_bearings=train_b,
        val_bearings=val_b,
        target_bearings=target_b,
        snapshots=snapshots,
        labels=labels,
        fpts=fpts,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )
