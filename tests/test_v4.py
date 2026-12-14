import copy

import pytest
import torch
from torch.nn.utils import parameters_to_vector

from src.methods.ta_ssa_v2 import TimingAdapter
from src.methods.ta_ssa_v4 import LinearSwitch, V4Adapter
from src.models.backbone_1d import ResNet1D18


@pytest.mark.parametrize("length", [1, 3, 5, 10])
def test_switch_clock(length):
    switch = LinearSwitch(length)
    assert [switch.advance(False) for _ in range(20)] == [0.] * 20
    assert [switch.advance(i == 1) for i in range(1, 13)] == [min(i/length, 1.) for i in range(1, 13)]


def test_v4_mixes_unclipped_readouts_without_changing_v2():
    torch.manual_seed(71)
    model = ResNet1D18().eval()
    stats = dict(K=8, mu_S=torch.zeros(256), V_s=torch.eye(256)[:, :8], alpha=torch.ones(8),
                 mu_H=torch.ones(8), std_H_within=torch.ones(8))
    v2 = TimingAdapter(copy.deepcopy(model), stats)
    v4 = V4Adapter(copy.deepcopy(model), stats)
    x = torch.randn(16, 2, 1024)
    for i, batch in enumerate([x]*4 + [x*10000] + [x]*10):
        before = parameters_to_vector(v4.affine).detach()
        source, retained, mixed, weights = v4.adapt_and_predict(batch)
        control, _, _ = v2.adapt_and_predict(batch)
        assert torch.equal(source, model(batch).flatten()) and torch.equal(retained, control)
        assert v2.last_steps == v4.last_steps and torch.equal(v2.queue, v4.queue)
        if i < 4:
            assert weights.eq(0).all() and mixed.eq(retained).all()
        else:
            assert not v4.last_steps and torch.equal(before, parameters_to_vector(v4.affine))
            for j, n in enumerate([1, 3, 5, 10]):
                w = min((i-3)/n, 1.)
                assert weights[j].item() == pytest.approx(w)
                torch.testing.assert_close(mixed[j], (1-w)*control+w*source)
