"""Unit tests for Architecture 2.0: dual-scale overlapping pipeline, B0-B3 backbones, and clean TA-SSA."""

import copy
import hashlib
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn.utils import parameters_to_vector

from src.datasets.dual_scale_xjtu import (
    build_causal_embedding_sequences,
    build_causal_sequences,
    piecewise_linear_rul,
    welch_log_spectrum,
)
from src.methods.ta_ssa_dual import (
    BASELINE_METHODS,
    DualScaleOnlineBaseline,
    DualScaleTASSA,
    _decompose_subspace_shift,
)
from src.models.bearing_backbones import BACKBONES, build_backbone


def _dummy_stats(k: int = 8) -> dict:
    return dict(
        K=k,
        mu_S=torch.zeros(256),
        V_s=torch.eye(256)[:, :k],
        alpha=torch.ones(k),
        mu_H=torch.ones(k) * 0.5,
        var_H=torch.ones(k) * 0.25,
        std_H=torch.ones(k) * 0.5,
        std_H_within=torch.ones(k) * 0.5,
        var_all=torch.ones(k),
        fr_min=torch.zeros(257),
        fr_max=torch.ones(257),
        fr_cuts=torch.linspace(0, 1, 7),
        fr_temperature=0.01,
        fr_prob=torch.full((257, 8), 1.0 / 8.0),
    )


def test_welch_and_causal_sequences():
    rng = np.random.default_rng(7)
    sig = rng.standard_normal((32768, 2)).astype(np.float32)
    spec = welch_log_spectrum(sig, window_size=2048, stride=1024)
    assert spec.shape == (2, 1024)
    assert spec.dtype == np.float32
    assert np.isfinite(spec).all()

    snaps = torch.arange(20, dtype=torch.float32)[:, None, None].expand(20, 2, 4).clone()
    seqs = build_causal_sequences(snaps, seq_len=6)
    assert seqs.shape == (20, 6, 2, 4)
    # t=0: all padded with 0
    assert torch.all(seqs[0] == 0)
    # t=2: [0, 0, 0, 0, 1, 2]
    assert seqs[2, :, 0, 0].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 2.0]
    # t=10: [5, 6, 7, 8, 9, 10]
    assert seqs[10, :, 0, 0].tolist() == [5.0, 6.0, 7.0, 8.0, 9.0, 10.0]

    embs = torch.arange(10, dtype=torch.float32)[:, None].expand(10, 3).clone()
    emb_seqs = build_causal_embedding_sequences(embs, seq_len=4)
    assert emb_seqs.shape == (10, 4, 3)
    assert emb_seqs[1, :, 0].tolist() == [0.0, 0.0, 0.0, 1.0]

    rul = piecewise_linear_rul(10, 4)
    assert rul.shape == (10,)
    assert torch.all(rul[:4] == 1.0)
    assert math.isclose(rul[-1].item(), 0.0, abs_tol=1e-7)


@pytest.mark.parametrize("name", list(BACKBONES))
def test_backbone_interface_fast_path_and_norm_exclusion(name: str):
    torch.manual_seed(11)
    model = build_backbone(name).eval()
    assert model.feat_dim == 256
    assert isinstance(model.head, torch.nn.Linear)
    assert model.head.in_features == 256 and model.head.out_features == 1
    assert model.get_regression_weight().shape == (256,)

    snaps = torch.randn(10, 2, 1024)
    seq_len = 5
    fast_feats = model.encode_trajectory(snaps, seq_len=seq_len)
    assert fast_feats.shape == (10, 256)
    if model.is_temporal:
        seqs = build_causal_sequences(snaps, seq_len=seq_len)
        slow_feats = model.extract_features(seqs)
    else:
        slow_feats = model.extract_features(snaps)
    torch.testing.assert_close(fast_feats, slow_feats, rtol=1e-4, atol=1e-5)

    # Check tta_norm_modules excludes shrinkage, Conv1d, and head
    norms = model.tta_norm_modules()
    assert len(norms) > 0
    id_to_name = {id(m): n for n, m in model.named_modules()}
    for m in norms:
        mname = id_to_name[id(m)]
        assert "shrinkage" not in mname, f"shrinkage module leaked into TTA norms: {mname}"
        assert not mname.startswith("head"), f"head leaked into TTA norms: {mname}"
        assert isinstance(m, (torch.nn.BatchNorm1d, torch.nn.LayerNorm))


@pytest.mark.parametrize("name", ["drsn_gru", "drsn_mtcn"])
def test_temporal_backbones_strictly_causal(name: str):
    torch.manual_seed(23)
    model = build_backbone(name).eval()
    snaps_a = torch.randn(12, 2, 1024)
    snaps_b = snaps_a.clone()
    snaps_b[7:] += 50.0  # Perturb strictly future snapshots
    with torch.no_grad():
        fa = model.encode_trajectory(snaps_a, seq_len=6)
        fb = model.encode_trajectory(snaps_b, seq_len=6)
    assert torch.equal(fa[:7], fb[:7]), f"Future leakage detected in {name}"
    assert not torch.allclose(fa[7:], fb[7:])


def test_three_stage_orthogonality():
    torch.manual_seed(3)
    d_mu = torch.randn(32)
    w = torch.randn(32)
    u_hat = w / w.norm()
    d_par, d_perp = _decompose_subspace_shift(d_mu, u_hat)
    torch.testing.assert_close(d_par + d_perp, d_mu, atol=1e-6, rtol=1e-6)
    assert abs((d_par * d_perp).sum().item()) < 1e-5


@pytest.mark.parametrize("backbone_name", ["resnet1d18", "drsn_mtcn"])
@pytest.mark.parametrize("mode", ["v1", "v2", "three_stage"])
def test_dual_scale_ta_ssa_invariants(backbone_name: str, mode: str):
    torch.manual_seed(41)
    source = build_backbone(backbone_name).eval()
    stats = _dummy_stats(k=8)
    adapter = DualScaleTASSA(
        copy.deepcopy(source),
        stats,
        mode=mode,
        seq_len=4,
        adapt_batch_size=4,
        init_files=4,
        steps_initial=2,
        steps_later=1,
    )
    assert list(inspect.signature(adapter.adapt_and_predict).parameters) == ["x_snap"]

    snaps = [torch.randn(2, 1024) for _ in range(5)] + [torch.randn(2, 1024) * 10000.0 for _ in range(3)]
    prev_gamma = 1.0
    locked_affine = None
    for idx, x in enumerate(snaps, 1):
        pred, drift, gamma = adapter.adapt_and_predict(x)
        assert pred.shape == (1,) and torch.isfinite(pred).all()
        assert math.isnan(drift) == (idx < 4)
        assert gamma <= prev_gamma + 1e-12
        prev_gamma = gamma
        if mode == "three_stage":
            assert adapter.gamma_par <= adapter.gamma_perp + 1e-12
        if idx == 1:
            # m < 2 skips update
            assert not adapter.last_steps
        if gamma < 1e-3:
            assert not adapter.last_steps
            cur_affine = parameters_to_vector(adapter.affine).detach()
            if locked_affine is None:
                locked_affine = cur_affine
            else:
                assert torch.equal(locked_affine, cur_affine)

    # Non-trainable parameters and ALL buffers (running stats) must be unchanged
    for n, p in adapter.model.named_parameters():
        if not p.requires_grad:
            assert torch.equal(p, source.state_dict()[n]), f"Frozen param changed: {n}"
    for n, b in adapter.model.named_buffers():
        assert torch.equal(b, source.state_dict()[n]), f"Buffer changed: {n}"
    # Frozen monitor must be bit-identical to source encoder
    for n, t in adapter.encoder_frozen.state_dict().items():
        assert torch.equal(t, source.encoder.state_dict()[n]), f"Frozen monitor changed: {n}"


@pytest.mark.parametrize("method", BASELINE_METHODS)
def test_dual_scale_baselines_smoke(method: str):
    torch.manual_seed(53)
    source = build_backbone("drsn_gru").eval()
    stats = _dummy_stats(k=32)
    adapter = DualScaleOnlineBaseline(method, copy.deepcopy(source), stats, seq_len=4, adapt_batch_size=4)
    assert list(inspect.signature(adapter.adapt_and_predict).parameters) == ["x_snap"]
    for _ in range(4):
        pred = adapter.adapt_and_predict(torch.randn(2, 1024))
        assert pred.shape == (1,) and torch.isfinite(pred).all()
    if method == "SSA (fixed BN)":
        for n, b in adapter.model.named_buffers():
            assert torch.equal(b, source.state_dict()[n]), f"Buffer changed in fixed BN SSA: {n}"


def test_v1_lock_hashes_untouched():
    lock = json.loads(Path("configs/task_a_v1_lock.json").read_text(encoding="utf-8"))
    for rel_path, expected in lock["source_files_sha256_lf"].items():
        actual = hashlib.sha256(Path(rel_path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        assert actual == expected, f"Locked v1 file modified: {rel_path}"
