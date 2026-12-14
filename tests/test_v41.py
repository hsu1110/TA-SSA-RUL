import copy

import pytest
import torch

from src.methods.ta_ssa_v4 import V4Adapter
from src.methods.ta_ssa_v41 import AdaptiveSwitch, V41Adapter, evidence
from src.models.backbone_1d import ResNet1D18


def test_signed_gap_and_drift_clipping():
    assert evidence(3., -.3) == (0., 0.)
    assert evidence(6., .05) == (.5, .5)
    assert evidence(30., .7) == (1., 1.)
    with pytest.raises(ValueError):
        evidence(float("nan"), 0.)


@pytest.mark.parametrize("factor, length", [(0., 10), (1., 3), (.5, 5)])
def test_variable_speed_limits(factor, length):
    clock = AdaptiveSwitch()
    assert clock.advance(False, 1.) == 0.
    weights = [clock.advance(t == 0, factor) for t in range(12)]
    assert weights.index(1.) == length-1
    assert weights == sorted(weights) and weights[-1] == 1.


def test_live_readouts_share_unmodified_v4_state():
    torch.manual_seed(71)
    net = ResNet1D18().eval()
    stats = dict(K=8, mu_S=torch.zeros(256), V_s=torch.eye(256)[:, :8], alpha=torch.ones(8),
                 mu_H=torch.ones(8), std_H_within=torch.ones(8))
    v4 = V4Adapter(copy.deepcopy(net), stats, (1, 10))
    candidate = V41Adapter(copy.deepcopy(net), stats)
    x = torch.randn(16, 2, 1024)
    expected = 0.
    for i, batch in enumerate([x]*4 + [x*10000] + [x]*10):
        src, kept, fixed, reference = v4.adapt_and_predict(batch)
        pred, w, (_, gap, d, g) = candidate.adapt_and_predict(batch)
        assert torch.equal(pred[:4], torch.vstack((src, kept, fixed)))
        assert torch.equal(w[:2], reference) and torch.equal(v4.queue, candidate.queue)
        assert v4.last_steps == candidate.last_steps
        assert gap == (kept-src).double().mean().item()
        if i < 4:
            assert w.eq(0).all()
        else:
            expected = min(1., expected + .1 + (1/3-.1)*d*g)
            assert not candidate.last_steps
            assert w[2].item() == pytest.approx(expected)
            torch.testing.assert_close(pred[4], (1-w[2])*kept + w[2]*src)
    assert w.eq(1).all()
