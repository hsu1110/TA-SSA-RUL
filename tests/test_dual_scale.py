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


def test_welch_subwindows_and_stochastic_batch():
    from src.datasets.dual_scale_xjtu import (
        CausalSnapshotPreprocessor,
        causal_init_baseline,
        compute_causal_features,
        sample_stochastic_batch,
        welch_subwindows,
    )

    rng = np.random.default_rng(19)
    sig = rng.standard_normal((32768, 2)).astype(np.float32)
    full = welch_log_spectrum(sig, window_size=2048, stride=1024)
    subw = welch_subwindows(sig, window_size=2048, stride=1024)
    assert subw.shape == (31, 2, 1024)
    assert subw.dtype == np.float16
    assert np.isfinite(subw).all()
    np.testing.assert_allclose(subw.astype(np.float32).mean(axis=0), full, rtol=1e-2, atol=2e-3)

    # Test strict causality and online==offline equivalence for t=1..10 and t>10
    raw_a = torch.randn(18, 2, 16)
    raw_b = raw_a.clone()
    raw_b[12:] += 99.0
    norm_mean = torch.zeros(2, 1)
    norm_std = torch.ones(2, 1)

    off_a = compute_causal_features(raw_a, norm_mean, norm_std, m0=10, use_relative_delta=True)
    off_b = compute_causal_features(raw_b, norm_mean, norm_std, m0=10, use_relative_delta=True)
    assert off_a.shape == (18, 4, 16)
    assert torch.equal(off_a[:12], off_b[:12]), "Future leakage in causal delta4 features"

    prep = CausalSnapshotPreprocessor(norm_mean, norm_std, m0=10, use_relative_delta=True)
    online = torch.stack([prep.process(raw_a[t]) for t in range(18)], dim=0)
    torch.testing.assert_close(online, off_a, rtol=1e-6, atol=1e-6)

    # Check stochastic batch lazy sampling + narrowband masking (no global amplitude scaling)
    subw_t = torch.from_numpy(np.stack([subw] * 6, axis=0))
    raw_6 = torch.from_numpy(np.stack([full] * 6, axis=0))
    base_6 = causal_init_baseline(raw_6, m0=4)
    lbl_6 = torch.linspace(1.0, 0.0, 6)
    bx, by = sample_stochastic_batch(
        [("Bearing1_1", 2), ("Bearing1_1", 5)],
        {"Bearing1_1": subw_t},
        {"Bearing1_1": base_6},
        {"Bearing1_1": lbl_6},
        torch.zeros(2, 1),
        torch.ones(2, 1),
        seq_len=4,
        is_temporal=True,
        input_mode="delta4",
        stochastic_k=12,
        spec_aug_prob=1.0,
        spec_aug_min_width=8,
        spec_aug_max_width=8,
        rng=np.random.default_rng(0),
    )
    assert bx.shape == (2, 4, 4, 1024)
    assert by.shape == (2,)
    assert torch.isfinite(bx).all()
    # Exactly a band of width 8 should be masked to 0 across all channels
    for bi in range(2):
        zero_bins = (bx[bi].abs().sum(dim=(0, 1)) == 0.0).sum().item()
        assert zero_bins >= 8


@pytest.mark.parametrize("name", ["resnet1d18", "drsn_gru_lite", "drsn_tcn", "resnet_tcn"])
@pytest.mark.parametrize("in_ch", [2, 4])
def test_v21_backbones_channels_causality_and_norms(name: str, in_ch: int):
    torch.manual_seed(71)
    model = build_backbone(name, in_channels=in_ch).eval()
    assert model.feat_dim == 256
    assert isinstance(model.head, torch.nn.Linear)

    snaps_a = torch.randn(14, in_ch, 1024)
    fast = model.encode_trajectory(snaps_a, seq_len=6)
    assert fast.shape == (14, 256)
    if model.is_temporal:
        slow = model.extract_features(build_causal_sequences(snaps_a, seq_len=6))
        torch.testing.assert_close(fast, slow, rtol=1e-4, atol=1e-5)
        snaps_b = snaps_a.clone()
        snaps_b[8:] += 50.0
        with torch.no_grad():
            fb = model.encode_trajectory(snaps_b, seq_len=6)
        assert torch.equal(fast[:8], fb[:8]), f"Future leakage in {name} (in_ch={in_ch})"
        assert not torch.allclose(fast[8:], fb[8:])

    norms = model.tta_norm_modules()
    assert len(norms) > 0
    id_to_name = {id(m): n for n, m in model.named_modules()}
    for m in norms:
        mname = id_to_name[id(m)]
        assert "shrinkage" not in mname
        assert not mname.startswith("head")
        assert isinstance(m, torch.nn.BatchNorm1d)


def test_v21_lr_gate_snapshot_monitor_reset_and_preserve():
    from src.methods.ta_ssa_dual import append_snapshot_stats

    # 1. Verify lr_gate scales step_l2 with gamma
    disps = {}
    for g_val in (1.0, 0.1):
        torch.manual_seed(99)
        m = build_backbone("drsn_tcn", in_channels=4).eval()
        st = _dummy_stats(k=8)
        ad = DualScaleTASSA(
            copy.deepcopy(m),
            st,
            mode="v1",
            seq_len=4,
            adapt_batch_size=4,
            init_files=10,
            steps_initial=1,
            steps_later=1,
            lr=0.002,
            lr_gate=True,
            adam_betas=(0.5, 0.99),
        )
        ad.gamma = g_val
        ad.buf.push(torch.randn(4, 1024))
        ad.buf.push(torch.randn(4, 1024))
        ad.t = 2
        feats = ad.model.encode_trajectory(ad.buf.unique_snapshots_for_live(), seq_len=4)[-2:]
        proj = ad.project(feats)
        var, mean = torch.var_mean(proj, dim=0, correction=0)
        loss, la, lp, lanc = ad._compute_loss(feats, mean, var)
        ad._step(loss, (la, lp, lanc))
        disps[g_val] = ad.last_steps[0]["step_l2"]
    assert disps[0.1] < 0.25 * disps[1.0], f"lr_gate failed: step_l2(0.1)={disps[0.1]} vs (1.0)={disps[1.0]}"

    # 2. Verify snapshot monitor (128-dim equal-bearing unweighted PCA) removes left-padding exit cliff
    torch.manual_seed(101)
    model = build_backbone("drsn_tcn", in_channels=4).eval()
    snap_feats = [model.encoder.snapshot_encoder.forward_snapshots(torch.randn(12, 4, 1024) * 0.1) for _ in range(4)]
    stats = append_snapshot_stats(_dummy_stats(k=8), snap_feats, [6, 6, 6, 6], snap_k=16)
    assert stats["snap_K"] == 16
    assert stats["snap_mu_S"].shape == (128,)
    assert stats["snap_V_s"].shape == (128, 16)

    adapter = DualScaleTASSA(
        copy.deepcopy(model),
        stats,
        mode="three_stage",
        seq_len=16,
        adapt_batch_size=4,
        init_files=10,
        steps_initial=1,
        steps_later=1,
        lr=0.002,
        lr_gate=True,
        stage2_lr_scale=0.3,
        anchor_reg=0.01,
        preserve_weight=1.0,
        adam_betas=(0.5, 0.99),
        v2_stop_in_three_stage=True,
        monitor_source="auto",
    )
    assert adapter.monitor_source == "snapshot"
    torch.testing.assert_close(adapter.monitor_weights, torch.full((16,), 1.0 / 16.0))

    # Run identical-scale snapshots through calibration (10) & 2 post-init steps (no premature Stage 2)
    base_snap = torch.randn(4, 1024) * 0.1
    for _ in range(12):
        adapter.adapt_and_predict(base_snap + torch.randn(4, 1024) * 0.01)
    assert not adapter._stage2_reset_done
    # Moderate shift to drop gamma_par < 0.5 while keeping gamma_perp active
    adapter.gamma_par = 0.2
    adapter.gamma_perp = 0.9
    adapter._maybe_enter_stage2()
    assert adapter._stage2_reset_done
    assert adapter._stage2_ref_encoder is not None
    assert len(adapter.optimizer.state) == 0

    # Verify Stage 2 step logs all 3 loss terms and reduced lr, and preserve_loss activates when shifted
    pred, _, _ = adapter.adapt_and_predict(base_snap + torch.randn(4, 1024) * 0.01)
    assert torch.isfinite(pred).all()
    assert adapter.last_steps
    step_info = adapter.last_steps[0]
    assert "loss_align" in step_info and "loss_preserve" in step_info and "loss_anchor" in step_info
    assert step_info["loss_anchor"] >= 0.0
    assert step_info["lr"] < adapter.base_lr
    # Run one more step so affine parameters have moved relative to _stage2_ref_encoder
    pred2, _, _ = adapter.adapt_and_predict(base_snap + torch.randn(4, 1024) * 0.01)
    assert torch.isfinite(pred2).all()
    assert adapter.last_steps[0]["loss_preserve"] > 0.0
    assert adapter.last_steps[0]["loss_anchor"] > 0.0
