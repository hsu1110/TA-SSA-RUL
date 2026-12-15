import copy
import pytest
import torch

from src.methods.ta_ssa_v6 import V6Adapter
from src.methods.ta_ssa_v61 import LowerGuard,V61Adapter
from src.models.backbone_1d import ResNet1D18


def test_full_release_and_reentry():
    guard = LowerGuard()
    assert guard.advance(1.,.05,.5,False)==pytest.approx((1,.5,.5,.5))
    assert guard.advance(0.,.12,.25,False)==pytest.approx((1,0,.25,0))
    assert guard.advance(1.,.05,.625,False)==pytest.approx((1,.5,.625,.5))


def test_weak_decline_preserves_memory_until_stop():
    guard = LowerGuard()
    assert guard.advance(1.,.02,.5,False)==pytest.approx((0,.5,0,0))
    assert guard.advance(1.,.03,.75,False)==pytest.approx((.5,.75,.375,.375))
    assert guard.advance(1.,.02,.875,True)==pytest.approx((1,.875,.875,.875))
    assert guard.advance(0.,.02,.4375,True)==pytest.approx((1,0,.4375,0))


def test_same_trajectory_and_no_new_lowering():
    torch.manual_seed(61)
    model = ResNet1D18().eval()
    stats = dict(K=8,mu_S=torch.zeros(256),V_s=torch.eye(256)[:,:8],alpha=torch.ones(8),
                 mu_H=torch.ones(8),std_H_within=torch.ones(8))
    old,new = V6Adapter(copy.deepcopy(model),stats),V61Adapter(copy.deepcopy(model),stats)
    x = torch.randn(16,2,1024)
    for i,batch in enumerate([x]*10+[x*10000]+[x]*11):
        ref,w,_ = old.adapt_and_predict(batch)
        pred,weights,signals = new.adapt_and_predict(batch)
        assert torch.equal(pred[:-3],ref)
        assert torch.equal(new.queue,old.queue) and new.last_steps==old.last_steps
        assert torch.equal(w,weights)
        assert torch.all(pred[-3:]>=ref[-1]-2e-7)
        if i<3 or i>=20:
            assert torch.equal(pred[-3:],ref[-1].expand(3,-1))
            assert signals[-1]==0
