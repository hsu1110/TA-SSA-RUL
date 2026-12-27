"""Clean dual-scale TTA baselines and TA-SSA (v1 / v2 / 3-stage orthogonal alignment).

Strict invariants:
  - adapt_and_predict(x_snap) accepts ONLY the current normalized snapshot (2, 1024).
  - Zero target labels, zero FPT, zero future snapshots, zero stale detached queues.
  - Per-bearing independent state (caller resets model & adapter per bearing).
  - Update-then-Predict: every step returns prediction computed after update (or skip).
  - For TA-SSA methods: all norm layers remain in eval() (running stats frozen);
    only affine weight/bias of model.tta_norm_modules() are trainable (shrinkage excluded).
"""

from __future__ import annotations

import copy
import math
from collections import deque

import torch
from torch import nn
from torch.nn.utils import parameters_to_vector

from src.datasets.dual_scale_xjtu import build_causal_embedding_sequences, build_causal_sequences
from src.methods.online_rul import ssa_loss
from src.methods.source_stats import soft_histogram

BASELINE_METHODS = ("Source-Only", "BN-adapt", "FR", "SSA", "SSA (fixed BN)")
TASSA_MODES = ("v1", "v2", "three_stage", "none", "hard")


class CausalStreamBuffer:
    """Strictly causal rolling snapshot buffer producing live mini-batches."""

    def __init__(self, seq_len: int = 16, adapt_batch_size: int = 8, is_temporal: bool = True):
        if seq_len < 1 or adapt_batch_size < 1:
            raise ValueError("seq_len and adapt_batch_size must be >= 1")
        self.seq_len = seq_len
        self.adapt_batch_size = adapt_batch_size
        self.is_temporal = is_temporal
        max_len = (seq_len + adapt_batch_size - 1) if is_temporal else adapt_batch_size
        self._buf: deque[torch.Tensor] = deque(maxlen=max_len)
        self._first: torch.Tensor | None = None
        self.count = 0

    def push(self, x_snap: torch.Tensor) -> None:
        if x_snap.ndim != 2:
            raise ValueError(f"Expected single snapshot shape (C, F), got {tuple(x_snap.shape)}")
        snap = x_snap.detach()
        if self._first is None:
            self._first = snap
        self._buf.append(snap)
        self.count += 1

    def live_batch_size(self) -> int:
        return min(self.count, self.adapt_batch_size)

    def unique_snapshots_for_live(self) -> torch.Tensor:
        """Return unique snapshots covering the live causal batch (padded on left if needed)."""
        if self._first is None:
            raise RuntimeError("Buffer is empty")
        m = self.live_batch_size()
        buf_list = list(self._buf)
        if not self.is_temporal:
            return torch.stack(buf_list[-m:], dim=0)
        # Need seq_len + m - 1 snapshots ending at the latest snapshot
        needed = self.seq_len + m - 1
        if len(buf_list) < needed:
            pad = [self._first] * (needed - len(buf_list))
            buf_list = pad + buf_list
        else:
            buf_list = buf_list[-needed:]
        return torch.stack(buf_list, dim=0)

    def current_input(self) -> torch.Tensor:
        """Return input tensor strictly for the current time step t (batch size 1)."""
        if self._first is None:
            raise RuntimeError("Buffer is empty")
        if not self.is_temporal:
            return self._buf[-1].unsqueeze(0)
        buf_list = list(self._buf)
        if len(buf_list) < self.seq_len:
            pad = [self._first] * (self.seq_len - len(buf_list))
            buf_list = pad + buf_list
        else:
            buf_list = buf_list[-self.seq_len:]
        return torch.stack(buf_list, dim=0).unsqueeze(0)


def _extract_live_features(model, buf: CausalStreamBuffer) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute features for the live causal batch and return (live_feats (m, D), current_feat (1, D)).

    For temporal dual-scale models, runs snapshot_encoder only once per unique buffered
    snapshot, keeping gradients live across all m sequences.
    """
    m = buf.live_batch_size()
    snaps = buf.unique_snapshots_for_live()
    if model.is_temporal:
        z_snaps = model.encoder.snapshot_encoder.forward_snapshots(snaps)
        # snaps has length seq_len + m - 1; build the m trailing causal windows
        seq_len = buf.seq_len
        z_seqs = torch.stack([z_snaps[i:i + seq_len] for i in range(m)], dim=0)
        feats = model.extract_from_snapshot_embeddings(z_seqs)
    else:
        feats = model.extract_features(snaps)
    return feats, feats[-1:]


class DualScaleOnlineBaseline:
    """Clean online baselines supporting both single-snapshot and dual-scale backbones."""

    def __init__(
        self,
        method: str,
        model: nn.Module,
        stats: dict,
        seq_len: int = 16,
        adapt_batch_size: int = 8,
    ):
        if method not in BASELINE_METHODS:
            raise ValueError(f"Unknown method: {method}")
        self.method = method
        self.model = model.requires_grad_(False)
        self.stats = stats
        self.buf = CausalStreamBuffer(seq_len=seq_len, adapt_batch_size=adapt_batch_size, is_temporal=model.is_temporal)
        self.norm_modules = model.tta_norm_modules()
        self.bn_layers = [m for m in model.encoder.modules() if isinstance(m, nn.BatchNorm1d)]
        self.steps = 0
        self.last_steps: list[dict] = []
        self.opt: torch.optim.Optimizer | None = None

        use_train_bn = method in ("BN-adapt", "FR", "SSA")
        self.model.train(use_train_bn)
        if method in ("SSA", "SSA (fixed BN)"):
            for m in self.norm_modules:
                m.requires_grad_(True)
            params = [p for p in model.parameters() if p.requires_grad]
            self.opt = torch.optim.Adam(params, lr=0.002)
        elif method == "FR":
            self.model.encoder.requires_grad_(True)
            self.opt = torch.optim.Adam(self.model.encoder.parameters(), lr=0.0001)

    def _alignment_loss(self, z: torch.Tensor) -> torch.Tensor:
        s = self.stats
        if self.method == "FR":
            values = torch.cat((z, self.model.predict_from_features(z)), dim=1)
            q = soft_histogram(values, s["fr_min"], s["fr_max"], s["fr_cuts"], s["fr_temperature"])
            p = (s["fr_prob"] + 1e-8) / (1.0 + 1e-8 * q.shape[1])
            q = (q + 1e-8) / (1.0 + 1e-8 * q.shape[1])
            return 0.5 * ((p - q) * (p.log() - q.log())).sum()
        return ssa_loss(z, s)

    def adapt_and_predict(self, x_snap: torch.Tensor) -> torch.Tensor:
        self.buf.push(x_snap)
        self.last_steps = []
        m = self.buf.live_batch_size()
        if self.method == "Source-Only" or m < 2:
            was_training = self.model.training
            self.model.eval()
            with torch.no_grad():
                pred = self.model(self.buf.current_input()).flatten()
            self.model.train(was_training)
            return pred

        if self.opt is None:
            # BN-adapt: update running stats once per step via live batch
            with torch.no_grad():
                _extract_live_features(self.model, self.buf)
            self.steps += 1
        else:
            self.opt.zero_grad(set_to_none=True)
            feats, _ = _extract_live_features(self.model, self.buf)
            loss = self._alignment_loss(feats)
            if not loss.isfinite():
                raise FloatingPointError(f"Nonfinite {self.method} loss")
            loss.backward()
            params = [p for p in self.model.parameters() if p.requires_grad]
            grad = nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            with torch.no_grad():
                before = parameters_to_vector(params)
                self.opt.step()
                disp = (parameters_to_vector(params) - before).double().norm().item()
            self.steps += 1
            self.last_steps.append(dict(loss=loss.item(), grad_norm=grad.item(), step_l2=disp))

        # Update-then-Predict: predict strictly on current step using updated params
        if self.method == "SSA (fixed BN)":
            with torch.no_grad():
                _, cur = _extract_live_features(self.model, self.buf)
                return self.model.predict_from_features(cur).flatten()

        # For train-BN baselines (BN-adapt, FR, SSA), evaluate using live batch statistics
        # without writing running stats a second time.
        for layer in self.bn_layers:
            layer.track_running_stats = False
        try:
            with torch.no_grad():
                _, cur = _extract_live_features(self.model, self.buf)
                return self.model.predict_from_features(cur).flatten()
        finally:
            for layer in self.bn_layers:
                layer.track_running_stats = True


def _decompose_subspace_shift(
    d_mu: torch.Tensor,
    u_hat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose PCA-subspace mean shift into parallel (along w) and orthogonal (nuisance) components."""
    d_mu_par = (d_mu @ u_hat) * u_hat
    d_mu_perp = d_mu - d_mu_par
    return d_mu_par, d_mu_perp


class DualScaleTASSA:
    """Clean TA-SSA adapter supporting v1, v2, none, hard, and 3-stage orthogonal alignment."""

    def __init__(
        self,
        model: nn.Module,
        stats: dict,
        mode: str = "v1",
        seq_len: int = 16,
        adapt_batch_size: int = 8,
        init_files: int = 10,
        steps_initial: int = 3,
        steps_later: int = 1,
        lr: float = 0.002,
        grad_clip: float = 1.0,
        bootstrap_samples: int = 200,
        bootstrap_seed: int = 0,
        sigma_floor_ratio: float = 0.10,
        ema_beta: float = 0.7,
        threshold_c: float = 4.5,
        warning_c: float = 3.0,
        sigmoid_k: float = 2.0,
        skip_threshold: float = 1e-3,
        stage1_c: float = 3.0,
        stage2_c: float = 5.5,
    ):
        if mode not in TASSA_MODES:
            raise ValueError(f"Unknown mode '{mode}'. Available: {TASSA_MODES}")
        self.mode = mode
        self.model = model.eval().requires_grad_(False)
        self.stats = stats
        self.norm_modules = model.tta_norm_modules()
        for module in self.norm_modules:
            if getattr(module, "weight", None) is not None:
                module.weight.requires_grad_(True)
            if getattr(module, "bias", None) is not None:
                module.bias.requires_grad_(True)
        self.affine = [p for p in model.parameters() if p.requires_grad]
        if not self.affine:
            raise ValueError("No trainable affine parameters found in tta_norm_modules()")
        self.optimizer = torch.optim.Adam(self.affine, lr=lr)
        self.encoder_frozen = copy.deepcopy(model.encoder).eval().requires_grad_(False)
        self.buf = CausalStreamBuffer(seq_len=seq_len, adapt_batch_size=adapt_batch_size, is_temporal=model.is_temporal)

        self.init_files = init_files
        self.steps_initial = steps_initial
        self.steps_later = steps_later
        self.grad_clip = grad_clip
        self.bootstrap_samples = bootstrap_samples
        self.bootstrap_seed = bootstrap_seed
        self.sigma_floor_ratio = sigma_floor_ratio
        self.ema_beta = ema_beta
        self.threshold_c = threshold_c
        self.warning_c = warning_c
        self.sigmoid_k = sigmoid_k
        self.skip_threshold = skip_threshold
        self.stage1_c = stage1_c
        self.stage2_c = stage2_c

        self.mu_S = stats["mu_S"]
        self.V_s = stats["V_s"]
        self.alpha = stats["alpha"]
        self.mu_H = stats["mu_H"]
        self.std_H_within = stats["std_H_within"]
        self.monitor_weights = self.alpha / self.alpha.sum()

        # Unit degradation direction in the K-dim PCA subspace for 3-stage orthogonal alignment
        w_sub = self.V_s.T @ model.get_regression_weight().detach()
        self.u_hat = w_sub / (w_sub.norm() + 1e-12)

        self.initial: list[torch.Tensor] = []
        self.t = 0
        self.gamma = 1.0
        self.gamma_par = 1.0
        self.gamma_perp = 1.0
        self.warning_run = 0
        self.center: torch.Tensor | None = None
        self.drift = math.nan
        self.raw_distance = math.nan
        self.scale = math.nan
        self.threshold = math.nan
        self.warning_threshold = math.nan
        self.delta1 = math.nan
        self.delta2 = math.nan
        self.last_steps: list[dict] = []

    def project(self, features: torch.Tensor) -> torch.Tensor:
        return (features - self.mu_S) @ self.V_s

    def _radius(self, projection: torch.Tensor) -> torch.Tensor:
        return (((projection - self.center).square() * self.monitor_weights).sum(-1) + 1e-8).sqrt()

    @torch.no_grad()
    def _update_gate(self, current_input: torch.Tensor) -> None:
        mon = self.project(self.encoder_frozen(current_input))  # (1, K)
        self.t += 1
        if self.t <= self.init_files:
            self.initial.append(mon)
            if self.t == self.init_files:
                init_mat = torch.cat(self.initial, dim=0)  # (init_files, K)
                self.center = init_mat.mean(dim=0)
                radii = self._radius(init_mat)  # (init_files,)
                rng = torch.Generator(device=init_mat.device).manual_seed(self.bootstrap_seed)
                idx = torch.randint(len(init_mat), (self.bootstrap_samples, 1), generator=rng, device=init_mat.device)
                boot = radii[idx].squeeze(1)
                self.drift = boot.mean().item()
                self.scale = max(boot.std(correction=0).item(), self.sigma_floor_ratio * self.drift) + 1e-6
                self.threshold = self.drift + self.threshold_c * self.scale
                self.warning_threshold = self.drift + self.warning_c * self.scale
                self.delta1 = self.drift + self.stage1_c * self.scale
                self.delta2 = self.drift + self.stage2_c * self.scale
                self.initial.clear()
            return

        self.raw_distance = self._radius(mon).mean().item()
        self.drift = self.ema_beta * self.drift + (1.0 - self.ema_beta) * self.raw_distance

        if self.mode == "none":
            self.gamma = self.gamma_par = self.gamma_perp = 1.0
            return
        if self.mode == "hard":
            self.gamma = min(self.gamma, float(self.drift < self.threshold))
            self.gamma_par = self.gamma_perp = self.gamma
            return

        logit = -self.sigmoid_k * (self.drift - self.threshold) / self.scale
        raw_gamma = torch.sigmoid(torch.tensor(logit, dtype=torch.float64)).item()
        self.gamma = min(self.gamma, raw_gamma)

        if self.mode == "v2":
            self.warning_run = self.warning_run + 1 if self.raw_distance >= self.warning_threshold else 0
            if self.raw_distance >= self.threshold or self.warning_run >= 3:
                self.gamma = 0.0
            self.gamma_par = self.gamma_perp = self.gamma
        elif self.mode == "three_stage":
            logit1 = -self.sigmoid_k * (self.drift - self.delta1) / self.scale
            logit2 = -self.sigmoid_k * (self.drift - self.delta2) / self.scale
            g_par = torch.sigmoid(torch.tensor(logit1, dtype=torch.float64)).item()
            g_perp = torch.sigmoid(torch.tensor(logit2, dtype=torch.float64)).item()
            self.gamma_perp = min(self.gamma_perp, g_perp)
            self.gamma_par = min(self.gamma_par, g_par, self.gamma_perp)
            self.gamma = self.gamma_perp
        else:
            self.gamma_par = self.gamma_perp = self.gamma

    def _compute_loss(self, mean: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
        d_mu = mean - self.mu_H
        d_std = (var + 1e-6).sqrt() - self.std_H_within
        if self.mode == "three_stage":
            d_mu_par, d_mu_perp = _decompose_subspace_shift(d_mu, self.u_hat)
            loss_par = (self.alpha * d_mu_par.square()).sum()
            loss_perp = (self.alpha * (d_mu_perp.square() + d_std.square())).sum()
            return self.gamma_par * loss_par + self.gamma_perp * loss_perp
        cost = d_mu.square() + d_std.square()
        weight = 1.0 if self.mode == "none" else self.gamma
        return weight * (self.alpha * cost).sum()

    def _step(self, loss: torch.Tensor) -> None:
        if not loss.isfinite():
            raise FloatingPointError("Nonfinite dual-scale TA-SSA loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(self.affine, self.grad_clip, error_if_nonfinite=True)
        with torch.no_grad():
            before = parameters_to_vector(self.affine)
            self.optimizer.step()
            disp = (parameters_to_vector(self.affine) - before).double().norm().item()
        self.last_steps.append(
            dict(
                loss=loss.item(),
                grad_norm=grad.item(),
                lr=self.optimizer.param_groups[0]["lr"],
                step_l2=disp,
            )
        )

    def adapt_and_predict(self, x_snap: torch.Tensor) -> tuple[torch.Tensor, float, float]:
        self.buf.push(x_snap)
        self._update_gate(self.buf.current_input())
        self.last_steps = []
        active_gamma = 1.0 if self.mode == "none" else (self.gamma_perp if self.mode == "three_stage" else self.gamma)
        enabled = active_gamma >= self.skip_threshold
        m = self.buf.live_batch_size()
        if enabled and m >= 2:
            n_steps = self.steps_initial if self.t <= self.init_files else self.steps_later
            for _ in range(n_steps):
                feats, _ = _extract_live_features(self.model, self.buf)
                proj = self.project(feats)
                var, mean = torch.var_mean(proj, dim=0, correction=0)
                loss = self._compute_loss(mean, var)
                self._step(loss)

        # Update-then-Predict
        with torch.no_grad():
            pred = self.model(self.buf.current_input()).flatten()
        return pred, self.drift, active_gamma
