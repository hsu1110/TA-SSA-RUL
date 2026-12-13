import copy
import inspect
import math

import torch
from torch.nn.utils import parameters_to_vector

from src.methods.ta_ssa import FrozenBNSSA, TASSAAdapter
from src.methods.ta_ssa_v2 import TimingAdapter
from src.models.backbone_1d import ResNet1D18


def test_frozen_bn_v1_trajectory():
    torch.manual_seed(19)
    source = ResNet1D18().eval()
    stats = dict(K=8, mu_S=torch.zeros(256), V_s=torch.eye(256)[:, :8], alpha=torch.ones(8),
                 mu_H=torch.ones(8), std_H_within=torch.ones(8), var_all=torch.ones(8))
    model = copy.deepcopy(source)
    ta = TASSAAdapter(model, stats)
    baseline = FrozenBNSSA(copy.deepcopy(source), stats)
    assert list(inspect.signature(ta.adapt_and_predict).parameters) == ["batch_x"]
    assert list(inspect.signature(baseline.adapt_and_predict).parameters) == ["batch_x"]
    x = torch.randn(16, 2, 1024)
    previous = 1.
    for idx, batch in enumerate([x, x, x, x, x * 10000, x[:1]], 1):
        before = parameters_to_vector(ta.affine).detach()
        queue_before = ta.queue.clone()
        pred, drift, gamma = ta.adapt_and_predict(batch)
        with torch.no_grad():
            torch.testing.assert_close(pred, model(batch).flatten())
        assert torch.isfinite(pred).all() and math.isnan(drift) == (idx < 3)
        assert gamma <= previous and len(ta.queue) <= 64 and not ta.queue.requires_grad
        previous = gamma
        if idx <= 3:
            assert gamma == 1 and len(ta.last_steps) == 3
        elif idx == 4:
            assert gamma > .99 and len(ta.last_steps) == 1
            actual = (parameters_to_vector(ta.affine) - before).double().norm().item()
            assert ta.last_steps[0]["step_l2"] == actual
        else:
            assert gamma < 1e-3 and not ta.last_steps
            assert torch.equal(before, parameters_to_vector(ta.affine))
            assert torch.equal(queue_before, ta.queue)
    assert torch.isfinite(baseline.adapt_and_predict(x)).all()
    assert torch.isfinite(baseline.adapt_and_predict(x[:1])).all() and not baseline.last_steps
    for adapter in (ta, baseline):
        for name, p in adapter.model.named_parameters():
            if not p.requires_grad:
                assert torch.equal(p, source.state_dict()[name])
        for name, buf in adapter.model.named_buffers():
            assert torch.equal(buf, source.state_dict()[name])
    for name, tensor in ta.encoder_frozen.state_dict().items():
        assert torch.equal(tensor, source.encoder.state_dict()[name])


def test_gate_ablation_lr_scales_base_rate_and_only_gated_modes_stop():
    torch.manual_seed(29)
    source = ResNet1D18().eval()
    stats = dict(K=8, mu_S=torch.zeros(256), V_s=torch.eye(256)[:, :8], alpha=torch.ones(8),
                 mu_H=torch.ones(8), std_H_within=torch.ones(8))
    x = torch.randn(16, 2, 1024)
    records = {}
    for mode in ("none", "loss", "lr"):
        adapter = TASSAAdapter(copy.deepcopy(source), stats, gate_mode=mode)
        # Isolate the optimizer intervention at the same initial state and gate.
        adapter.t = 4
        adapter.update_gate = lambda batch: None
        adapter.gamma = .25
        adapter.adapt_and_predict(x)
        records[mode] = adapter.last_steps[0]
        adapter.adapt_and_predict(x)
        assert adapter.last_steps[0]["lr"] == (.0005 if mode == "lr" else .002)
        adapter.gamma = .0005
        _, _, weight = adapter.adapt_and_predict(x)
        assert len(adapter.last_steps) == int(mode == "none")
        assert weight == (1. if mode == "none" else .0005)
    assert records["lr"]["loss"] == records["none"]["loss"]
    assert records["loss"]["loss"] == .25 * records["none"]["loss"]
    assert math.isclose(records["lr"]["step_l2"], .25 * records["none"]["step_l2"], rel_tol=1e-4)


def test_single_factor_alignment_targets_and_monitor():
    model = ResNet1D18().eval()
    stats = dict(K=2, mu_S=torch.zeros(256), V_s=torch.eye(256)[:, :2], alpha=torch.ones(2),
                 mu_H=torch.tensor([1., -1.]), std_H_within=torch.tensor([2., 3.]), var_all=torch.tensor([9., 16.]))
    full = TASSAAdapter(copy.deepcopy(model), stats, healthy_anchor=False)
    torch.testing.assert_close(full.ref_mean, torch.zeros(2))
    torch.testing.assert_close(full.ref_std.square(), stats["var_all"] + 1e-6)
    kl = TASSAAdapter(copy.deepcopy(model), stats, loss_type="kl")
    mean, var = torch.tensor([3., -3.]), torch.tensor([2., 1.])
    q = torch.distributions.Normal(mean, (var + 1e-6).sqrt())
    p = torch.distributions.Normal(stats["mu_H"], stats["std_H_within"])
    torch.testing.assert_close(kl.alignment_cost(mean, var), torch.distributions.kl_divergence(q, p)
                               + torch.distributions.kl_divergence(p, q))
    moving = TASSAAdapter(copy.deepcopy(model), stats, frozen_monitor=False)
    assert moving.encoder_frozen is None
    x = torch.randn(16, 2, 1024)
    moving.adapt_and_predict(x)
    expected = moving.project(moving.model.encoder(x)).detach()
    moving.update_gate(x)
    torch.testing.assert_close(moving.initial[1], expected)


def test_timing_gate_counts_consecutive_warnings_and_stops_before_update():
    torch.manual_seed(39)
    stats = dict(K=2, mu_S=torch.zeros(256), V_s=torch.eye(256)[:, :2], alpha=torch.ones(2),
                 mu_H=torch.zeros(2), std_H_within=torch.ones(2))
    x = torch.randn(16, 2, 1024)
    for sequence in ([3., 3., 0., 3., 3., 3.], [4.5]):
        adapter = TimingAdapter(ResNet1D18().eval(), stats)
        for _ in range(3):
            adapter.adapt_and_predict(x)
        initial = adapter.drift
        for i, z in enumerate(sequence):
            distance = initial + z * adapter.scale
            adapter.radii = lambda values: torch.full((len(values),), distance, dtype=torch.float64)
            before = parameters_to_vector(adapter.affine).detach()
            queue = adapter.queue.clone()
            adapter.adapt_and_predict(x)
            if i < len(sequence) - 1:
                assert len(adapter.last_steps) == 1
        assert adapter.gamma == 0 and not adapter.last_steps
        adapter.radii = lambda values: torch.zeros(len(values))
        adapter.adapt_and_predict(x)
        assert adapter.gamma == 0 and not adapter.last_steps
        assert torch.equal(before, parameters_to_vector(adapter.affine))
        assert torch.equal(queue, adapter.queue)
