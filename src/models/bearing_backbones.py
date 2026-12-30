"""Bearing-specialized and dual-scale causal RUL backbones (B0-B3).

All models expose a unified interface compatible with PCA significant-subspace
extraction and online TA-SSA adaptation:
  - is_temporal: bool
  - feat_dim: int (256)
  - encoder: nn.Module
  - head: nn.Linear(256, 1)  (pure linear head, no sigmoid/ReLU)
  - extract_features(x) -> (B, 256)
  - predict_from_features(z) -> (B, 1)
  - forward(x) -> (B, 1)
  - get_regression_weight() -> (256,)
  - tta_norm_modules() -> list[nn.Module]  (excludes shrinkage BN/LN and head)
  - encode_trajectory(snapshots, seq_len=16) -> (N, 256)
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from src.datasets.dual_scale_xjtu import build_causal_embedding_sequences
from src.models.backbone_1d import ResNet1D18


class _BaseRULBackbone(nn.Module):
    is_temporal: bool = False
    feat_dim: int = 256

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def predict_from_features(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(z)

    def get_regression_weight(self) -> torch.Tensor:
        return self.head.weight.flatten()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.predict_from_features(self.extract_features(x))

    def tta_norm_modules(self) -> list[nn.Module]:
        raise NotImplementedError

    def encode_trajectory(self, snapshots: torch.Tensor, seq_len: int = 16) -> torch.Tensor:
        return self.extract_features(snapshots)


class BasicBlock1D(nn.Module):
    """Standard 1D residual block matching locked ResNet1D18 topology."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.path = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
            nn.Conv1d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(out_ch),
        )
        if stride == 1 and in_ch == out_ch:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.path(x) + self.shortcut(x))


class ResNet1D18Wrapper(_BaseRULBackbone):
    """B0: Single-snapshot ResNet1D18 baseline (wraps locked class when in_channels == 2)."""

    is_temporal = False
    feat_dim = 256

    def __init__(self, in_channels: int = 2):
        super().__init__()
        if in_channels == 2:
            base = ResNet1D18()
            self.encoder = base.encoder
            self.head = base.head
        else:
            layers: list[nn.Module] = [
                nn.Conv1d(in_channels, 32, kernel_size=7, stride=2, padding=3, bias=False),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
            ]
            prev = 32
            for stage, out_ch in enumerate((32, 64, 128, 256)):
                layers.append(BasicBlock1D(prev, out_ch, stride=1 if stage == 0 else 2))
                layers.append(BasicBlock1D(out_ch, out_ch, stride=1))
                prev = out_ch
            self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(1))
            self.head = nn.Linear(256, 1)

    def tta_norm_modules(self) -> list[nn.Module]:
        return [m for m in self.encoder.modules() if isinstance(m, nn.BatchNorm1d)]


class SoftThresholdBlock1D(nn.Module):
    """DRSN-CW residual block with channel-wise soft thresholding (Zhao et al., IEEE TII 2020)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv_path = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(out_ch),
        )
        # Named `shrinkage` so tta_norm_modules() explicitly freezes its internal norm layer.
        self.shrinkage = nn.Sequential(
            nn.Linear(out_ch, out_ch),
            nn.LayerNorm(out_ch),
            nn.ReLU(inplace=True),
            nn.Linear(out_ch, out_ch),
            nn.Sigmoid(),
        )
        if stride == 1 and in_ch == out_ch:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv_path(x)
        abs_out = out.abs()
        abs_mean = abs_out.mean(dim=-1)
        alpha = self.shrinkage(abs_mean)
        tau = (alpha * abs_mean).unsqueeze(-1)
        shrunk = torch.sign(out) * F.relu(abs_out - tau)
        return F.relu(shrunk + self.shortcut(x))


def _collect_main_path_norms(root_module: nn.Module, include_layernorm: bool = False) -> list[nn.Module]:
    """Collect BatchNorm1d (and optionally LayerNorm) while excluding any `shrinkage` submodule."""
    selected: list[nn.Module] = []
    target_types = (nn.BatchNorm1d, nn.LayerNorm) if include_layernorm else (nn.BatchNorm1d,)
    for name, module in root_module.named_modules():
        if "shrinkage" in name.split("."):
            continue
        if isinstance(module, target_types):
            selected.append(module)
    return selected


class DRSN1D(_BaseRULBackbone):
    """B1: Single-snapshot Deep Residual Shrinkage Network (feat_dim=256)."""

    is_temporal = False
    feat_dim = 256

    def __init__(self, in_channels: int = 2, feat_dim: int = 256):
        super().__init__()
        self.feat_dim = feat_dim
        layers: list[nn.Module] = [
            nn.Conv1d(in_channels, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        ]
        prev = 32
        for stage, ch in enumerate((32, 64, 128, feat_dim)):
            layers.append(SoftThresholdBlock1D(prev, ch, stride=1 if stage == 0 else 2))
            layers.append(SoftThresholdBlock1D(ch, ch, stride=1))
            prev = ch
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(1))
        self.head = nn.Linear(feat_dim, 1)

    def tta_norm_modules(self) -> list[nn.Module]:
        return _collect_main_path_norms(self.encoder, include_layernorm=False)


class DRSNSnapshotEncoder(nn.Module):
    """Compact within-snapshot DRSN encoder mapping (B, 2, 1024) -> (B, out_dim)."""

    def __init__(self, in_channels: int = 2, out_dim: int = 128):
        super().__init__()
        self.out_dim = out_dim
        layers: list[nn.Module] = [
            nn.Conv1d(in_channels, 16, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        ]
        prev = 16
        for stage, ch in enumerate((16, 32, 64, out_dim)):
            layers.append(SoftThresholdBlock1D(prev, ch, stride=1 if stage == 0 else 2))
            prev = ch
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(1))

    def forward_snapshots(self, x_snap: torch.Tensor) -> torch.Tensor:
        return self.net(x_snap)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        if x_seq.ndim == 3:
            return self.net(x_seq)
        b, seq_len, c, f = x_seq.shape
        z = self.net(x_seq.reshape(b * seq_len, c, f))
        return z.reshape(b, seq_len, self.out_dim)


class ResNetSnapshotEncoder(nn.Module):
    """Compact within-snapshot standard ResNet encoder matching DRSNSnapshotEncoder topology."""

    def __init__(self, in_channels: int = 2, out_dim: int = 128):
        super().__init__()
        self.out_dim = out_dim
        layers: list[nn.Module] = [
            nn.Conv1d(in_channels, 16, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        ]
        prev = 16
        for stage, ch in enumerate((16, 32, 64, out_dim)):
            layers.append(BasicBlock1D(prev, ch, stride=1 if stage == 0 else 2))
            prev = ch
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(1))

    def forward_snapshots(self, x_snap: torch.Tensor) -> torch.Tensor:
        return self.net(x_snap)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        if x_seq.ndim == 3:
            return self.net(x_seq)
        b, seq_len, c, f = x_seq.shape
        z = self.net(x_seq.reshape(b * seq_len, c, f))
        return z.reshape(b, seq_len, self.out_dim)


class _DRSNGRUEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        snap_dim: int = 128,
        feat_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.snapshot_encoder = DRSNSnapshotEncoder(in_channels=in_channels, out_dim=snap_dim)
        self.temporal = nn.GRU(
            input_size=snap_dim,
            hidden_size=feat_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_norm = nn.LayerNorm(feat_dim)

    def forward_from_embeddings(self, z_seq: torch.Tensor) -> torch.Tensor:
        out, _ = self.temporal(z_seq)
        return self.out_norm(out[:, -1, :])

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        z_seq = self.snapshot_encoder(x_seq)
        return self.forward_from_embeddings(z_seq)


class DRSNGRU(_BaseRULBackbone):
    """B2: Dual-scale DRSN + Causal GRU (Professor Image 2)."""

    is_temporal = True
    feat_dim = 256

    def __init__(self, in_channels: int = 2, snap_dim: int = 128, feat_dim: int = 256):
        super().__init__()
        self.feat_dim = feat_dim
        self.encoder = _DRSNGRUEncoder(in_channels=in_channels, snap_dim=snap_dim, feat_dim=feat_dim)
        self.head = nn.Linear(feat_dim, 1)

    def tta_norm_modules(self) -> list[nn.Module]:
        norms = _collect_main_path_norms(self.encoder.snapshot_encoder, include_layernorm=False)
        norms.append(self.encoder.out_norm)
        return norms

    def extract_from_snapshot_embeddings(self, z_seq: torch.Tensor) -> torch.Tensor:
        return self.encoder.forward_from_embeddings(z_seq)

    def encode_trajectory(self, snapshots: torch.Tensor, seq_len: int = 16) -> torch.Tensor:
        z_all = self.encoder.snapshot_encoder.forward_snapshots(snapshots)
        z_seq = build_causal_embedding_sequences(z_all, seq_len=seq_len)
        return self.extract_from_snapshot_embeddings(z_seq)


class CausalConv1d(nn.Module):
    """Strictly causal 1D convolution with left-only zero padding."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=1,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class CausalMTCNBlock(nn.Module):
    """Multi-scale grouped causal TCN block with residual connection."""

    def __init__(self, channels: int = 128, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        half = channels // 2
        self.branch_k3 = CausalConv1d(channels, half, kernel_size=3, dilation=dilation, groups=4, bias=False)
        self.branch_k5 = CausalConv1d(channels, channels - half, kernel_size=5, dilation=dilation, groups=4, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)
        self.pw = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.branch_k3(x), self.branch_k5(x)], dim=1)
        h = F.relu(self.bn1(h))
        h = self.drop(h)
        h = self.bn2(self.pw(h))
        return F.relu(h + x)


class CausalGatedAttentionUnit(nn.Module):
    """Causal self-attention unit with learned sigmoid feature gate."""

    def __init__(self, in_ch: int = 128, attn_ch: int = 64):
        super().__init__()
        self.attn_ch = attn_ch
        self.in_conv = nn.Sequential(
            nn.Conv1d(in_ch, attn_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(attn_ch),
            nn.ReLU(inplace=True),
        )
        self.q_proj = nn.Conv1d(attn_ch, attn_ch, kernel_size=1, bias=False)
        self.k_proj = nn.Conv1d(attn_ch, attn_ch, kernel_size=1, bias=False)
        self.v_proj = nn.Conv1d(attn_ch, attn_ch, kernel_size=1, bias=False)
        self.gate_proj = nn.Conv1d(attn_ch, attn_ch, kernel_size=1, bias=True)
        self.out_conv = nn.Sequential(
            nn.Conv1d(attn_ch, in_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(in_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        h = self.in_conv(x)
        seq_len = h.shape[-1]
        q = self.q_proj(h).transpose(1, 2)  # (B, L, A)
        k = self.k_proj(h)                  # (B, A, L)
        v = self.v_proj(h).transpose(1, 2)  # (B, L, A)
        scores = torch.matmul(q, k) / math.sqrt(self.attn_ch)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn, v).transpose(1, 2)  # (B, A, L)
        gate = torch.sigmoid(self.gate_proj(h))
        return self.out_conv(gate * (h + attn_out))


class _DRSNMTCNEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        snap_dim: int = 128,
        channels: int = 128,
        feat_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.snapshot_encoder = DRSNSnapshotEncoder(in_channels=in_channels, out_dim=snap_dim)
        self.in_proj = nn.Sequential(
            nn.Conv1d(snap_dim, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )
        self.block1 = CausalMTCNBlock(channels=channels, dilation=1, dropout=dropout)
        self.block2 = CausalMTCNBlock(channels=channels, dilation=2, dropout=dropout)
        self.gau = CausalGatedAttentionUnit(in_ch=channels, attn_ch=channels // 2)
        self.skip_drop = nn.Dropout(dropout)
        self.post_bn = nn.BatchNorm1d(channels)
        self.final_conv = nn.Sequential(
            CausalConv1d(channels, feat_dim, kernel_size=3, dilation=4, bias=False),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
        )

    def forward_from_embeddings(self, z_seq: torch.Tensor) -> torch.Tensor:
        # z_seq: (B, L, snap_dim)
        h0 = self.in_proj(z_seq.transpose(1, 2))
        h = self.block2(self.block1(h0))
        h = F.relu(self.post_bn(self.gau(h) + self.skip_drop(h0)))
        out = self.final_conv(h)
        return out[:, :, -1]

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        z_seq = self.snapshot_encoder(x_seq)
        return self.forward_from_embeddings(z_seq)


class DRSNMTCN(_BaseRULBackbone):
    """B3: Dual-scale DRSN + Causal MTCN + Gated Attention Unit (Professor Images 1 & 2)."""

    is_temporal = True
    feat_dim = 256

    def __init__(self, in_channels: int = 2, snap_dim: int = 128, channels: int = 128, feat_dim: int = 256):
        super().__init__()
        self.feat_dim = feat_dim
        self.encoder = _DRSNMTCNEncoder(
            in_channels=in_channels,
            snap_dim=snap_dim,
            channels=channels,
            feat_dim=feat_dim,
        )
        self.head = nn.Linear(feat_dim, 1)

    def tta_norm_modules(self) -> list[nn.Module]:
        return _collect_main_path_norms(self.encoder, include_layernorm=False)

    def extract_from_snapshot_embeddings(self, z_seq: torch.Tensor) -> torch.Tensor:
        return self.encoder.forward_from_embeddings(z_seq)

    def encode_trajectory(self, snapshots: torch.Tensor, seq_len: int = 16) -> torch.Tensor:
        z_all = self.encoder.snapshot_encoder.forward_snapshots(snapshots)
        z_seq = build_causal_embedding_sequences(z_all, seq_len=seq_len)
        return self.extract_from_snapshot_embeddings(z_seq)


class CausalTCNResBlock(nn.Module):
    """Standard streamlined causal dilated TCN residual block (all BatchNorm1d)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.conv1 = CausalConv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.conv2 = CausalConv1d(out_ch, out_ch, kernel_size=kernel_size, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        if in_ch == out_ch:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        return F.relu(h + self.shortcut(x))


class _SnapshotTCNEncoder(nn.Module):
    """Streamlined dual-scale encoder: snapshot encoder + 3 causal dilated TCN residual blocks.

    Receptive field with kernel_size=3, dilations=(1, 2, 4): 1 + 2*(3-1)*(1+2+4) = 29 >= 16.
    """

    def __init__(
        self,
        snapshot_encoder: nn.Module,
        snap_dim: int = 128,
        feat_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.snapshot_encoder = snapshot_encoder
        self.tcn = nn.Sequential(
            CausalTCNResBlock(snap_dim, snap_dim, kernel_size=3, dilation=1, dropout=dropout),
            CausalTCNResBlock(snap_dim, snap_dim, kernel_size=3, dilation=2, dropout=dropout),
            CausalTCNResBlock(snap_dim, feat_dim, kernel_size=3, dilation=4, dropout=dropout),
        )

    def forward_from_embeddings(self, z_seq: torch.Tensor) -> torch.Tensor:
        h = self.tcn(z_seq.transpose(1, 2))
        return h[:, :, -1]

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.forward_from_embeddings(self.snapshot_encoder(x_seq))


class DRSNTCN(_BaseRULBackbone):
    """B3-lite: DRSN snapshot encoder + streamlined all-BN causal dilated TCN."""

    is_temporal = True
    feat_dim = 256

    def __init__(self, in_channels: int = 2, snap_dim: int = 128, feat_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.feat_dim = feat_dim
        snap_enc = DRSNSnapshotEncoder(in_channels=in_channels, out_dim=snap_dim)
        self.encoder = _SnapshotTCNEncoder(snap_enc, snap_dim=snap_dim, feat_dim=feat_dim, dropout=dropout)
        self.head = nn.Linear(feat_dim, 1)

    def tta_norm_modules(self) -> list[nn.Module]:
        return _collect_main_path_norms(self.encoder, include_layernorm=False)

    def extract_from_snapshot_embeddings(self, z_seq: torch.Tensor) -> torch.Tensor:
        return self.encoder.forward_from_embeddings(z_seq)

    def encode_trajectory(self, snapshots: torch.Tensor, seq_len: int = 16) -> torch.Tensor:
        z_all = self.encoder.snapshot_encoder.forward_snapshots(snapshots)
        z_seq = build_causal_embedding_sequences(z_all, seq_len=seq_len)
        return self.extract_from_snapshot_embeddings(z_seq)


class ResNetTCN(_BaseRULBackbone):
    """B3-lite-plain: Standard ResNet snapshot encoder + streamlined all-BN causal dilated TCN."""

    is_temporal = True
    feat_dim = 256

    def __init__(self, in_channels: int = 2, snap_dim: int = 128, feat_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.feat_dim = feat_dim
        snap_enc = ResNetSnapshotEncoder(in_channels=in_channels, out_dim=snap_dim)
        self.encoder = _SnapshotTCNEncoder(snap_enc, snap_dim=snap_dim, feat_dim=feat_dim, dropout=dropout)
        self.head = nn.Linear(feat_dim, 1)

    def tta_norm_modules(self) -> list[nn.Module]:
        return _collect_main_path_norms(self.encoder, include_layernorm=False)

    def extract_from_snapshot_embeddings(self, z_seq: torch.Tensor) -> torch.Tensor:
        return self.encoder.forward_from_embeddings(z_seq)

    def encode_trajectory(self, snapshots: torch.Tensor, seq_len: int = 16) -> torch.Tensor:
        z_all = self.encoder.snapshot_encoder.forward_snapshots(snapshots)
        z_seq = build_causal_embedding_sequences(z_all, seq_len=seq_len)
        return self.extract_from_snapshot_embeddings(z_seq)


class _DRSNGRULiteEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        snap_dim: int = 128,
        hidden_dim: int = 128,
        feat_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.snapshot_encoder = DRSNSnapshotEncoder(in_channels=in_channels, out_dim=snap_dim)
        self.temporal = nn.GRU(
            input_size=snap_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_dim, feat_dim, bias=False)
        self.out_bn = nn.BatchNorm1d(feat_dim)

    def forward_from_embeddings(self, z_seq: torch.Tensor) -> torch.Tensor:
        out, _ = self.temporal(z_seq)
        h = self.proj(self.drop(out[:, -1, :]))
        return self.out_bn(h)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.forward_from_embeddings(self.snapshot_encoder(x_seq))


class DRSNGRULite(_BaseRULBackbone):
    """B2-lite: DRSN snapshot encoder + 1-layer GRU(128, 128) + BN(256) anchor."""

    is_temporal = True
    feat_dim = 256

    def __init__(
        self,
        in_channels: int = 2,
        snap_dim: int = 128,
        hidden_dim: int = 128,
        feat_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.encoder = _DRSNGRULiteEncoder(
            in_channels=in_channels,
            snap_dim=snap_dim,
            hidden_dim=hidden_dim,
            feat_dim=feat_dim,
            dropout=dropout,
        )
        self.head = nn.Linear(feat_dim, 1)

    def tta_norm_modules(self) -> list[nn.Module]:
        norms = _collect_main_path_norms(self.encoder.snapshot_encoder, include_layernorm=False)
        norms.append(self.encoder.out_bn)
        return norms

    def extract_from_snapshot_embeddings(self, z_seq: torch.Tensor) -> torch.Tensor:
        return self.encoder.forward_from_embeddings(z_seq)

    def encode_trajectory(self, snapshots: torch.Tensor, seq_len: int = 16) -> torch.Tensor:
        z_all = self.encoder.snapshot_encoder.forward_snapshots(snapshots)
        z_seq = build_causal_embedding_sequences(z_all, seq_len=seq_len)
        return self.extract_from_snapshot_embeddings(z_seq)


BACKBONES = {
    "resnet1d18": ResNet1D18Wrapper,
    "drsn1d": DRSN1D,
    "drsn_gru": DRSNGRU,
    "drsn_mtcn": DRSNMTCN,
    "drsn_tcn": DRSNTCN,
    "resnet_tcn": ResNetTCN,
    "drsn_gru_lite": DRSNGRULite,
}


def build_backbone(name: str, in_channels: int = 2) -> _BaseRULBackbone:
    if name not in BACKBONES:
        raise ValueError(f"Unknown backbone '{name}'. Available: {list(BACKBONES)}")
    return BACKBONES[name](in_channels=in_channels)
