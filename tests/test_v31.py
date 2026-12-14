import copy

import pytest
import torch
from torch.nn.utils import parameters_to_vector

from src.methods.ta_ssa_v2 import TimingAdapter
from src.methods.ta_ssa_v31 import CalibratedUpwardAdapter
from src.methods.ta_ssa_fallback import SourceFallback
from src.models.backbone_1d import ResNet1D18


@pytest.mark.parametrize("calibrated", [True, False])
def test_calibration_uses_only_first_three_post_update_batches(calibrated):
    torch.manual_seed(71)
    model = ResNet1D18().eval()
    stats = dict(K=8, mu_S=torch.zeros(256), V_s=torch.eye(256)[:, :8], alpha=torch.ones(8),
                 mu_H=torch.ones(8), std_H_within=torch.ones(8))
    v2 = TimingAdapter(copy.deepcopy(model), stats)
    candidate = CalibratedUpwardAdapter(copy.deepcopy(model), stats, calibrated=calibrated)
    x = torch.randn(16, 2, 1024)
    gaps = []
    for i in range(3):
        assert candidate.offset is None
        batch = x * (1 + i * .001)
        expected, _, _ = v2.adapt_and_predict(batch)
        observed, _, _ = candidate.adapt_and_predict(batch)
        assert torch.equal(expected, observed) and torch.equal(v2.queue, candidate.queue)
        assert candidate.last_steps == v2.last_steps
        gaps.append(expected - model(batch).flatten().detach())
    offset = torch.cat(gaps).mean().item()
    assert offset == candidate.offset and not candidate.initial_shifts
    threshold = .02 + offset if calibrated else .02
    assert threshold == candidate.margin
    candidate.adapt_and_predict(x)
    assert len(candidate.last_steps) == 1 and "upward" in candidate.last_steps[0]
    frozen = parameters_to_vector(candidate.affine).detach()
    for future in [x * 10000, x]:
        candidate.adapt_and_predict(future)
        assert not candidate.last_steps and torch.equal(frozen, parameters_to_vector(candidate.affine))
        assert candidate.offset == offset and candidate.margin == threshold


def test_source_fallback_switches_on_trigger_and_stays_switched():
    torch.manual_seed(71)
    model = ResNet1D18().eval()
    stats = dict(K=8, mu_S=torch.zeros(256), V_s=torch.eye(256)[:, :8], alpha=torch.ones(8),
                 mu_H=torch.ones(8), std_H_within=torch.ones(8))
    candidate = SourceFallback(copy.deepcopy(model), stats)
    x = torch.randn(16, 2, 1024)
    for _ in range(4):
        y, _, _ = candidate.adapt_and_predict(x)
        assert not candidate.switched and torch.equal(y, candidate.model(x).flatten())
    params = parameters_to_vector(candidate.affine).detach()
    for batch in [x * 10000, x]:
        y, _, _ = candidate.adapt_and_predict(batch)
        assert candidate.switched and not candidate.last_steps
        assert torch.equal(params, parameters_to_vector(candidate.affine))
        assert torch.equal(y, model(batch).flatten())
