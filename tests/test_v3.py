import copy

import torch
from torch.nn.utils import parameters_to_vector

from src.methods.ta_ssa_v2 import TimingAdapter
from src.methods.ta_ssa_v3 import UpwardAdapter, upward_cost
from src.models.backbone_1d import ResNet1D18


def test_asymmetric_penalty_has_no_reference_gradient():
    source = torch.tensor([.5, .5, 1.], requires_grad=True)
    pred = torch.tensor([.1, .51, 1.32], requires_grad=True)
    penalty = upward_cost(pred, source, .02)
    torch.testing.assert_close(penalty, torch.tensor(.03))
    penalty.backward()
    torch.testing.assert_close(pred.grad, torch.tensor([0., 0., .2]))
    assert source.grad is None


def test_zero_strength_reproduces_v2_and_v3_respects_stop():
    torch.manual_seed(71)
    model = ResNet1D18().eval()
    stats = dict(K=8, mu_S=torch.zeros(256), V_s=torch.eye(256)[:, :8], alpha=torch.ones(8),
                 mu_H=torch.ones(8), std_H_within=torch.ones(8))
    base = TimingAdapter(copy.deepcopy(model), stats)
    zero = UpwardAdapter(copy.deepcopy(model), stats, strength=0)
    v3 = UpwardAdapter(copy.deepcopy(model), stats)
    x = torch.randn(16, 2, 1024)
    for i, batch in enumerate([x, x, x, x, x * 10000, x]):
        old = parameters_to_vector(v3.affine).detach()
        queue = v3.queue.clone()
        pred, _, gamma = base.adapt_and_predict(batch)
        other, _, g0 = zero.adapt_and_predict(batch)
        actual, _, g3 = v3.adapt_and_predict(batch)
        assert torch.equal(pred, other) and torch.equal(base.queue, zero.queue)
        assert gamma == g0 == g3
        assert len(v3.last_steps) == len(base.last_steps)
        with torch.no_grad():
            assert torch.equal(actual, v3.model(batch).flatten())
        if i >= 4:
            assert not v3.last_steps and torch.equal(queue, v3.queue)
            assert torch.equal(old, parameters_to_vector(v3.affine))
    for name, tensor in v3.encoder_frozen.state_dict().items():
        assert torch.equal(tensor, model.encoder.state_dict()[name])
