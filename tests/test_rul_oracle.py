import numpy as np
import pytest

from src.utils.rul_oracle import best_file_mix, project, rmse_contribution, split_cost


def test_projection_is_symmetric_and_enforces_rul_limits():
    a = np.array([-.2,.5,.1,1.1,.2])
    b = np.array([-.1,.4,.9,1.3,.2])
    for l,r in ((a,b),(b,a)):
        np.testing.assert_allclose(project(.3,l,r),[0.,.4,.3,1.,.2])


def test_clipping_after_interpolation_can_change_the_optimum():
    # First coordinate stays clipped at zero until halfway through the interval.
    a = np.array([[-1.,0.],[.2,.2],[.1,.9]])
    b = np.array([[1.,1.],[.2,.2],[.1,.9]])
    pred,w = best_file_mix(a,b,[.6,.1,.8])
    assert w[0]==pytest.approx(.76)
    np.testing.assert_allclose(pred[0],[.52,.76])
    np.testing.assert_allclose(pred[1:],a[1:])


def test_file_optimum_beats_dense_grid_and_is_bounded_by_projection():
    rng = np.random.default_rng(2026)
    s,r = rng.uniform(-.8,1.8,(2,27,16))
    y = rng.uniform(0,1,27)
    y[:2] = [0.,1.]
    p,w = best_file_mix(s,r,y)
    assert np.all((w>=0)&(w<=1))
    np.testing.assert_allclose(p,np.clip(s+w[:,None]*(r-s),0,1))
    best = ((p-y[:,None])**2).sum(1)
    for alpha in np.linspace(0.,1.,1001):
        loss = ((np.clip(s+alpha*(r-s),0,1)-y[:,None])**2).sum(1)
        assert np.all(best<=loss+1e-12)
    assert np.all((project(y[:,None],s,r)-y[:,None])**2 <= (p-y[:,None])**2+1e-12)


@pytest.mark.parametrize("y",[[1.1],[np.nan],[0.,.5]])
def test_rejects_invalid_truth(y):
    with pytest.raises(ValueError):
        best_file_mix(np.zeros((1,16)),np.ones((1,16)),y)


def test_contributions_and_threshold_crossings():
    s = np.array([.20,.05,.15,-.2])
    p = np.array([.18,.25,.10,-.1])
    shared,extra,removed = split_cost((s>.1).astype(float),(p>.1).astype(float))
    assert (shared.sum(),extra.sum(),removed.sum())==(1,1,1)
    assert rmse_contribution(p,s).sum()==pytest.approx(np.sqrt((p*p).mean())-np.sqrt((s*s).mean()))
    assert not rmse_contribution(s*0,p*0).any()
