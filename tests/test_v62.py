import copy
import pytest
import torch

from src.methods.ta_ssa_v61 import V61Adapter
from src.methods.ta_ssa_v62 import TrendGuard, V62Adapter
from src.models.backbone_1d import ResNet1D18


def test_calibration_then_three_drops_and_rebound():
    guard = TrendGuard()
    for t,s in enumerate([.99,.98,.97,.96,.95,.94],1):
        assert guard.advance(t,s,3.,1.,0.)[-1]==0
    assert guard.advance(7,.93,2.,.8,.25)==pytest.approx((.03,1,.5,1,.5,.5,.8,.5))
    assert guard.advance(8,.93,3.,1.,0.)[-1]==0
    assert guard.advance(9,.95,3.,1.,0.)[-1]==0


@pytest.mark.parametrize("z,reset,weak,expected",[(1.,.8,.25,.2),(4.,0.,0.,0.),
                                                  (4.,.8,1.,.8),(3.,.8,.25,.5)])
def test_small_sustained_decline(z,reset,weak,expected):
    guard = TrendGuard()
    for t,s in enumerate([.90,.896,.891,.89],4):
        result = guard.advance(t,s,z,reset,weak)
    assert result[3]==pytest.approx(.5)
    assert result[-1]==pytest.approx(expected)


def test_same_trajectory_and_bounded_lowering():
    torch.manual_seed(62)
    model = ResNet1D18().eval()
    stats = dict(K=8,mu_S=torch.zeros(256),V_s=torch.eye(256)[:,:8],alpha=torch.ones(8),
                 mu_H=torch.ones(8),std_H_within=torch.ones(8))
    old,new = V61Adapter(copy.deepcopy(model),stats),V62Adapter(copy.deepcopy(model),stats)
    x = torch.randn(16,2,1024)
    for i,batch in enumerate([x]*10+[x*10000]+[x]*11):
        ref,w,_ = old.adapt_and_predict(batch)
        pred,weights,signals = new.adapt_and_predict(batch)
        assert torch.equal(pred[:-3],ref)
        assert torch.equal(new.queue,old.queue) and new.last_steps==old.last_steps
        assert torch.equal(w,weights)
        assert torch.all(pred[-3:]<=ref[-1])
        assert torch.all(pred[-3:]>=ref[-3])
        if i<3 or i>=20:
            assert torch.equal(pred[-3:],ref[-1].expand(3,-1))
            assert signals[-1]==0
