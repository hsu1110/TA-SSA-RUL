import copy

import pytest
import torch

from src.methods.online_rul import METHODS, OnlineRUL
from src.methods.source_stats import soft_histogram, source_statistics
from src.models.backbone_1d import ResNet1D18


def test_equal_bearing_stats_and_health_reference():
    rng = torch.Generator().manual_seed(17)
    features = [torch.randn(n, 4, generator=rng) + n for n in range(4, 12)]
    counts = [n // 2 for n in range(4, 12)]
    stats = source_statistics(features, counts, torch.nn.Linear(4, 1), k=3)
    mu = torch.stack([x.mean(0) for x in features]).mean(0)
    torch.testing.assert_close(stats["mu_S"], mu)
    v = stats["V_s"]
    life = [(x - mu) @ v for x in features]
    healthy = [x[:n] for x, n in zip(life, counts)]
    mu_h = torch.stack([x.mean(0) for x in healthy]).mean(0)
    torch.testing.assert_close(stats["var_all"], torch.stack([x.square().mean(0) for x in life]).mean(0))
    torch.testing.assert_close(stats["mu_H"], mu_h)
    torch.testing.assert_close(stats["var_H"], torch.stack([((x-mu_h)**2).mean(0) for x in healthy]).mean(0))
    torch.testing.assert_close(stats["std_H_within"],
                               torch.stack([(x.var(0, correction=0)+1e-6).sqrt() for x in healthy]).mean(0))


@pytest.mark.parametrize("method", METHODS)
def test_post_update_prediction_and_state(method):
    torch.manual_seed(42)
    initial = ResNet1D18().eval()
    batch = torch.randn(16, 2, 1024)
    low, high, cuts = torch.zeros(257), torch.ones(257), torch.linspace(0, 1, 7)
    stats = dict(mu_S=torch.zeros(256), V_s=torch.eye(256)[:, :32], var_all=torch.ones(32),
                 alpha=torch.ones(32), fr_min=low, fr_max=high, fr_cuts=cuts, fr_temperature=.01,
                 fr_prob=soft_histogram(torch.rand(30,257), low, high, cuts, .01))
    adapter = OnlineRUL(method, copy.deepcopy(initial), stats)
    pred = adapter.adapt_and_predict(batch)
    with torch.no_grad():
        expected = copy.deepcopy(adapter.model)(batch).flatten()
    torch.testing.assert_close(pred, expected)
    assert all(int(layer.num_batches_tracked) == int(method != "Source-Only") for layer in adapter.bn)
    for (name, parameter), (_, original) in zip(adapter.model.named_parameters(), initial.named_parameters()):
        if not parameter.requires_grad:
            assert torch.equal(parameter, original), name
    assert torch.isfinite(adapter.adapt_and_predict(batch[:1])).all()
    assert adapter.steps == int(method in ("SSA", "FR"))
