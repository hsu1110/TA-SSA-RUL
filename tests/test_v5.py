import copy

import pytest
import torch

from src.methods.ta_ssa_v5 import V5Readout, V5Adapter
from src.methods.ta_ssa_v41 import V41Adapter
from src.models.backbone_1d import ResNet1D18


def test_limit_is_one_sided_and_uses_only_trailing_source_level():
    readout = V5Readout()
    src = torch.full((16,), .9)
    for _ in range(3):
        outputs, signals = readout.advance(src, src+.1, 0., False)
        assert signals[2] == signals[4] == 0
        assert torch.equal(outputs[2], src+.1)
    source = torch.full((16,), .6)
    kept = source + torch.tensor([-.2, .2]*8)
    outputs, (_, drop, r, _, clock, effective) = readout.advance(source, kept, 0., False)
    assert drop == pytest.approx(.1)
    assert r == pytest.approx(.48)
    assert clock == 0 and effective == r
    assert torch.equal(outputs[2][::2], kept[::2])
    torch.testing.assert_close(outputs[2][1::2], kept[1::2]-.2*r)
    assert torch.equal(outputs[2], outputs[0]) and torch.equal(outputs[1], kept)


@pytest.mark.parametrize("level,gap,duration", [(1.,.2,3),(.5,.2,7),(.1,.2,10),(.9,-.1,10)])
def test_handoff_signed_speed_and_completion(level, gap, duration):
    readout = V5Readout()
    source = torch.full((16,), level)
    weights = []
    for t in range(16):
        pred, signals = readout.advance(source, source+gap, min(1., max(t-2, 0)/10), t >= 3)
        weights.append(signals[4])
        if weights[-1] == 1:
            assert torch.equal(pred[2], source)
    assert weights == sorted(weights)
    assert weights.index(1.)-3+1 == duration


def test_v5_outputs_have_no_feedback_to_updates():
    torch.manual_seed(89)
    net = ResNet1D18().eval()
    stats = dict(K=8, mu_S=torch.zeros(256), V_s=torch.eye(256)[:, :8], alpha=torch.ones(8),
                 mu_H=torch.ones(8), std_H_within=torch.ones(8))
    old = V41Adapter(copy.deepcopy(net), stats)
    new = V5Adapter(copy.deepcopy(net), stats)
    x = torch.randn(16, 2, 1024)
    for batch in [x]*4+[x*100]+[x]*10:
        ref, weights, _ = old.adapt_and_predict(batch)
        pred, actual, _ = new.adapt_and_predict(batch)
        assert torch.equal(pred[:5], ref[:5]) and torch.equal(weights[:3], actual)
        assert torch.equal(new.queue, old.queue) and new.last_steps == old.last_steps
