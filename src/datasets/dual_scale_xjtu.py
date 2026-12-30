"""Dual-scale overlapping window pipeline for XJTU-SY source LOCO (Conditions 1 & 2 only)."""

import csv
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from src.datasets.xjtu_sy import SOURCE_LENGTHS, TRAIN, VALIDATION, read_signal, source_files

DEFAULT_CACHE = Path("data/processed/dual_scale/xjtu_welch_w2048_s1024.pt")
DEFAULT_SUBWIN_CACHE = Path("data/processed/dual_scale/xjtu_welch_subwin_w2048_s1024_fp16.pt")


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


def welch_subwindows(
    signal: np.ndarray,
    window_size: int = 2048,
    stride: int = 1024,
) -> np.ndarray:
    """Compute per-sub-window Hann-windowed log1p(|rfft|) spectra in float16.

    Returns
    -------
    np.ndarray
        Float16 array of shape (n_windows, 2, window_size // 2), DC bin removed.
        Averaging over axis=0 in float32 matches welch_log_spectrum up to fp16 rounding.
    """
    if signal.ndim != 2 or signal.shape[1] != 2:
        raise ValueError(f"Expected signal shape (T, 2), got {signal.shape}")
    if len(signal) < window_size or stride <= 0:
        raise ValueError(f"Invalid window_size={window_size}, stride={stride} for length {len(signal)}")
    starts = range(0, len(signal) - window_size + 1, stride)
    hann = np.hanning(window_size).astype(np.float64)[:, None]
    segments = np.stack([signal[s:s + window_size] * hann for s in starts], axis=0).transpose(0, 2, 1)
    mag = np.abs(np.fft.rfft(segments, axis=-1))[..., 1:]
    subw = np.log1p(mag).astype(np.float16)
    if not np.isfinite(subw).all():
        raise ValueError("Nonfinite Welch sub-window spectrum")
    return subw


def load_or_cache_subwindows(
    root: Path,
    bearings: Sequence[str],
    cache_path: Path = DEFAULT_SUBWIN_CACHE,
    window_size: int = 2048,
    stride: int = 1024,
) -> dict[str, torch.Tensor]:
    """Load or build unnormalized float16 per-sub-window Welch cache.

    Only raw unnormalized `{bearing: HalfTensor(N_files, n_windows, 2, 1024)}` is stored.
    Condition 3 and normalization statistics are strictly prohibited.
    """
    _assert_no_cond3(bearings)
    cached: dict[str, torch.Tensor] = {}
    if cache_path.exists():
        loaded = torch.load(cache_path, map_location="cpu", weights_only=True)
        if isinstance(loaded, dict):
            for key, val in loaded.items():
                if not key.startswith("Bearing"):
                    raise ValueError(f"Unexpected non-bearing key in sub-window cache: {key}")
                cached[key] = val
    n_win_expected = (32768 - window_size) // stride + 1
    updated = False
    for name in bearings:
        if name in cached:
            expected_len = SOURCE_LENGTHS[name]
            expected_shape = (expected_len, n_win_expected, 2, window_size // 2)
            if tuple(cached[name].shape) != expected_shape or cached[name].dtype != torch.float16:
                raise ValueError(
                    f"Sub-window cache mismatch for {name}: {cached[name].shape}/{cached[name].dtype} "
                    f"vs {expected_shape}/torch.float16"
                )
            continue
        files = source_files(root, name)
        arr = np.stack([welch_subwindows(read_signal(p), window_size, stride) for p in files], axis=0)
        tensor = torch.from_numpy(arr)
        if not tensor.isfinite().all():
            raise ValueError(f"Nonfinite cached sub-window spectrum for {name}")
        cached[name] = tensor
        updated = True
    if updated:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        torch.save(cached, tmp)
        tmp.replace(cache_path)
    return {name: cached[name] for name in bearings}


def causal_init_baseline(full_raw: torch.Tensor, m0: int = 10) -> torch.Tensor:
    """Strictly causal running baseline over the first min(t, m0) snapshots.

    Parameters
    ----------
    full_raw : torch.Tensor
        Unnormalized full-31 Welch spectra of shape (N, 2, F).
    m0 : int
        Fixed initial baseline window length (default 10; never a fraction of total lifetime).

    Returns
    -------
    torch.Tensor
        Float32 tensor of shape (N, 2, F), where index i equals mean(full_raw[:min(i+1, m0)]).
    """
    if full_raw.ndim != 3:
        raise ValueError(f"Expected (N, C, F), got {tuple(full_raw.shape)}")
    if m0 < 1:
        raise ValueError(f"m0 must be >= 1, got {m0}")
    n = full_raw.shape[0]
    k_init = min(n, m0)
    raw_f = full_raw.float()
    cumsum = raw_f[:k_init].cumsum(dim=0)
    counts = torch.arange(1, k_init + 1, dtype=raw_f.dtype, device=raw_f.device)[:, None, None]
    head_base = cumsum / counts
    if n <= m0:
        return head_base
    tail_base = head_base[-1:].expand(n - k_init, -1, -1)
    return torch.cat([head_base, tail_base], dim=0).contiguous()


def compute_causal_features(
    raw_snap: torch.Tensor,
    norm_mean: torch.Tensor,
    norm_std: torch.Tensor,
    baseline: torch.Tensor | None = None,
    m0: int = 10,
    use_relative_delta: bool = True,
) -> torch.Tensor:
    """Compute normalized 2-channel or strictly causal 4-channel (S_t, ΔS_t) features.

    Both channels divide by source-training `norm_std + 1e-6` to avoid early-life division by zero
    while preserving cross-condition energy increments relative to each bearing's own first m0 files.
    """
    if raw_snap.ndim != 3:
        raise ValueError(f"Expected raw_snap (N, 2, F), got {tuple(raw_snap.shape)}")
    denom = norm_std + 1e-6
    s_norm = (raw_snap.float() - norm_mean) / denom
    if not use_relative_delta:
        return s_norm
    base = causal_init_baseline(raw_snap, m0=m0) if baseline is None else baseline.float()
    delta_norm = (raw_snap.float() - base) / denom
    return torch.cat([s_norm, delta_norm], dim=1)


class CausalSnapshotPreprocessor:
    """Stateful online causal preprocessor matching compute_causal_features step-for-step."""

    def __init__(
        self,
        norm_mean: torch.Tensor,
        norm_std: torch.Tensor,
        m0: int = 10,
        use_relative_delta: bool = True,
    ):
        if m0 < 1:
            raise ValueError(f"m0 must be >= 1, got {m0}")
        self.norm_mean = norm_mean.detach().float()
        self.norm_std = norm_std.detach().float()
        self.denom = self.norm_std + 1e-6
        self.m0 = int(m0)
        self.use_relative_delta = bool(use_relative_delta)
        self.reset()

    def reset(self) -> None:
        self.count = 0
        self._init_sum: torch.Tensor | None = None
        self._locked_base: torch.Tensor | None = None

    def process(self, raw_snap: torch.Tensor) -> torch.Tensor:
        """Transform one unnormalized snapshot (2, F) into (2, F) or (4, F) causally."""
        if raw_snap.ndim != 2:
            raise ValueError(f"Expected single raw snapshot (2, F), got {tuple(raw_snap.shape)}")
        x = raw_snap.detach().float()
        s_norm = (x - self.norm_mean) / self.denom
        if not self.use_relative_delta:
            self.count += 1
            return s_norm
        if self.count < self.m0:
            self._init_sum = x.clone() if self._init_sum is None else (self._init_sum + x)
            self.count += 1
            base = self._init_sum / float(self.count)
            if self.count == self.m0:
                self._locked_base = base.clone()
        else:
            self.count += 1
            assert self._locked_base is not None
            base = self._locked_base
        delta_norm = (x - base) / self.denom
        return torch.cat([s_norm, delta_norm], dim=0)


def load_loco_fold_v21(
    root: Path,
    fpt_csv: Path,
    source_cond: int,
    cache_path: Path = DEFAULT_CACHE,
    subwin_cache_path: Path = DEFAULT_SUBWIN_CACHE,
    window_size: int = 2048,
    stride: int = 1024,
    init_baseline_files: int = 10,
    input_mode: str = "delta4",
) -> dict:
    """Load one v2.1 Source LOCO fold with optional causal relative delta4 features and fp16 sub-windows."""
    if input_mode not in ("welch2", "delta4"):
        raise ValueError(f"input_mode must be 'welch2' or 'delta4', got '{input_mode}'")
    use_delta = input_mode == "delta4"
    train_b, val_b, target_b = locosplit_bearings(source_cond)
    all_b = train_b + val_b + target_b

    raw_map = load_or_cache_welch(root, all_b, cache_path=cache_path, window_size=window_size, stride=stride)
    subwin_all = load_or_cache_subwindows(
        root, all_b, cache_path=subwin_cache_path, window_size=window_size, stride=stride
    )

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

    # Strictly compute source-training global normalization stats
    train_cat = torch.cat([raw_map[b] for b in train_b], dim=0)
    var, mean = torch.var_mean(train_cat, dim=(0, 2), correction=0)
    norm_mean = mean[:, None].contiguous()
    norm_std = var.sqrt()[:, None].contiguous()

    baselines = {name: causal_init_baseline(raw_map[name], m0=init_baseline_files) for name in all_b}
    snapshots = {
        name: compute_causal_features(
            raw_map[name],
            norm_mean=norm_mean,
            norm_std=norm_std,
            baseline=baselines[name],
            m0=init_baseline_files,
            use_relative_delta=use_delta,
        )
        for name in all_b
    }
    return dict(
        name=f"c{source_cond}_to_c{3 - source_cond}",
        source_cond=source_cond,
        input_mode=input_mode,
        in_channels=4 if use_delta else 2,
        init_baseline_files=int(init_baseline_files),
        train_bearings=train_b,
        val_bearings=val_b,
        target_bearings=target_b,
        raw_snapshots=raw_map,
        subwindows={b: subwin_all[b] for b in train_b},
        baselines=baselines,
        snapshots=snapshots,
        labels=labels,
        fpts=fpts,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )


def sample_stochastic_batch(
    chosen: Sequence[tuple[str, int]],
    subwindows: dict[str, torch.Tensor],
    baselines: dict[str, torch.Tensor],
    labels: dict[str, torch.Tensor],
    norm_mean: torch.Tensor,
    norm_std: torch.Tensor,
    seq_len: int = 16,
    is_temporal: bool = True,
    input_mode: str = "delta4",
    stochastic_k: int = 12,
    spec_aug_prob: float = 0.5,
    spec_aug_min_width: int = 4,
    spec_aug_max_width: int = 24,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lazily sample a stochastic Welch training batch with optional narrowband SpecAugment.

    Zero pre-expansion over sequences: only the snapshots referenced by `chosen` are drawn.
    NO global amplitude scaling is ever applied.
    """
    if rng is None:
        rng = np.random.default_rng()
    use_delta = input_mode == "delta4"
    denom = norm_std + 1e-6

    # Deduplicate (bearing, time_idx) across the batch to minimize fp16 gathers
    needed_keys: dict[tuple[str, int], int] = {}
    seq_indices: list[list[int]] = []
    for bname, target_idx in chosen:
        if is_temporal:
            idxs = [max(0, target_idx - seq_len + 1 + j) for j in range(seq_len)]
        else:
            idxs = [target_idx]
        seq_indices.append(idxs)
        for ti in idxs:
            key = (bname, ti)
            if key not in needed_keys:
                needed_keys[key] = len(needed_keys)

    # Group by bearing for compact gather
    by_bearing: dict[str, list[tuple[int, int]]] = {}
    for (bname, ti), slot in needed_keys.items():
        by_bearing.setdefault(bname, []).append((ti, slot))

    sample_b = next(iter(subwindows.values()))
    n_win = sample_b.shape[1]
    n_freq = sample_b.shape[3]
    k = min(int(stochastic_k), n_win)
    out_ch = 4 if use_delta else 2

    feat_pool = torch.empty((len(needed_keys), out_ch, n_freq), dtype=torch.float32)
    for bname, pairs in by_bearing.items():
        subw_b = subwindows[bname]  # (N, n_win, 2, F) float16
        base_b = baselines[bname]   # (N, 2, F) float32
        t_arr = np.array([p[0] for p in pairs], dtype=np.int64)
        s_arr = [p[1] for p in pairs]
        m = len(pairs)
        if k >= n_win:
            s_avg = subw_b[t_arr].float().mean(dim=1)
        else:
            # Fast batch random subset without replacement
            win_idx = np.argpartition(rng.random((m, n_win)), k, axis=1)[:, :k]
            win_t = torch.from_numpy(win_idx)
            t_t = torch.from_numpy(t_arr)[:, None]
            s_avg = subw_b[t_t, win_t].float().mean(dim=1)
        s_norm = (s_avg - norm_mean) / denom
        if use_delta:
            d_norm = (s_avg - base_b[t_arr]) / denom
            feats_b = torch.cat([s_norm, d_norm], dim=1)
        else:
            feats_b = s_norm
        feat_pool[s_arr] = feats_b

    # Assemble batch tensor
    bsz = len(chosen)
    if is_temporal:
        bx = torch.empty((bsz, seq_len, out_ch, n_freq), dtype=torch.float32)
        for bi, ((bname, _), idxs) in enumerate(zip(chosen, seq_indices)):
            slots = [needed_keys[(bname, ti)] for ti in idxs]
            bx[bi] = feat_pool[slots]
    else:
        slots = [needed_keys[(bname, target_idx)] for bname, target_idx in chosen]
        bx = feat_pool[slots].clone()

    # Narrowband SpecAugment (zero-fill = normalized mean), identical band across channels
    if spec_aug_prob > 0.0 and spec_aug_max_width >= spec_aug_min_width:
        for bi in range(bsz):
            if rng.random() < spec_aug_prob:
                width = int(rng.integers(spec_aug_min_width, spec_aug_max_width + 1))
                start = int(rng.integers(0, max(1, n_freq - width + 1)))
                bx[bi, ..., start:start + width] = 0.0

    by = torch.stack([labels[bname][target_idx] for bname, target_idx in chosen], dim=0)
    return bx, by
