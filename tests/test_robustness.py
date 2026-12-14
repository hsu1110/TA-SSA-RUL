import numpy as np
import pytest
import torch

from src.utils.metrics import metrics
from src.utils.rul_robustness import penalties, scores


def test_asymmetric_components_and_boundary():
    up, down = penalties([-.13, 0., .10])
    np.testing.assert_allclose(up, [0, 0, np.expm1(1.)])
    np.testing.assert_allclose(down, [np.expm1(1.), 0, 0])
    assert penalties([.2])[0][0] > penalties([-.2])[1][0]
    with pytest.raises(ValueError):
        penalties([float("nan")])


def test_score_matches_existing_torch_and_exact_fpt():
    rng = np.random.default_rng(42)
    raw = rng.uniform(-.1, 1.2, size=(25, 16))
    row = scores(raw, 7, 16)
    truth = np.r_[np.ones(6), np.linspace(1., 0., 19)]
    ref = metrics(torch.from_numpy(truth).repeat_interleave(16), torch.from_numpy(raw.ravel()))
    for k in ref:
        assert row[k] == pytest.approx(ref[k])
    assert row["degrad_score"] == pytest.approx(row["degrad_over"]+row["degrad_under"])
    assert row["asymmetric_score"] == pytest.approx((7*row["health_score"]+18*row["degrad_score"])/25)
    assert row["peak10"] == pytest.approx(abs(np.diff(raw.clip(0,1).mean(1)[14:])).max())
    with pytest.raises(ValueError):
        scores(raw, 7, 17)
