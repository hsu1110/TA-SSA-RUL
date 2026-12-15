import copy
import pytest
import torch

from src.methods.ta_ssa_v64 import V64Adapter
from src.methods.ta_ssa_v65 import GapTrust, V65Adapter
from src.models.backbone_1d import ResNet1D18


def test_age_uses_last_prior_insertion_not_median_change():
    control = GapTrust()
    for t in range(1,4):
        assert control.advance(t,.9,0.,.08,0.,3.,0.)[:3]==(0.,0.,0.)
    for t in range(4,8):
        control.advance(t,.9,.02,.08,.08,1.,0.)
    assert control.advance(8,.9,.04,.1,.08,1.,0.)[:3]==(7.,1.,0.)
    assert control.advance(9,.9,.02,.1,.08,1.,0.)[:3]==(7.,2.,0.)
    assert control.advance(10,.9,.04,.1,.08,1.,0.)[:3]==(9.,1.,0.)


def test_sustained_exposure_and_recovery():
    control = GapTrust()
    control.advance(4,.9,.01,.08,0.,1.,0.)
    for t in range(5,14):
        state = control.advance(t,.9,.04,.1,.08,3. if t>10 else 1.,0.)
    assert state==pytest.approx((4,9,3,.5,.5,.75,.06,.3,.3,.2))
    recovered = control.advance(14,.9,.04,.1,.08,.5,0.)
    assert recovered[2]==1.5 and recovered[5]>state[5]
    assert control.advance(15,.9,.04,.1,.08,3.,.2)[-3:]==(0.,0.,0.)


def test_missing_history_and_no_vibration():
    control = GapTrust()
    assert control.advance(4,.9,.04,.1,0.,5.,0.)[-3:]==pytest.approx((.5,.5,.5))
    control = GapTrust()
    control.advance(4,.9,.01,.1,0.,1.,0.)
    state = control.advance(5,.9,.04,.1,.08,1.,0.)
    assert state[5]==1. and state[-1]==pytest.approx(.1)


def test_same_trajectory_and_bounded_lowering():
    torch.manual_seed(65)
    model = ResNet1D18().eval()
    stats = dict(K=8,mu_S=torch.zeros(256),V_s=torch.eye(256)[:,:8],alpha=torch.ones(8),
                 mu_H=torch.ones(8),std_H_within=torch.ones(8))
    old,new = V64Adapter(copy.deepcopy(model),stats),V65Adapter(copy.deepcopy(model),stats)
    x = torch.randn(16,2,1024)
    for i,batch in enumerate([x]*10+[x*10000]+[x]*11):
        ref,w,_ = old.adapt_and_predict(batch)
        pred,weights,signals = new.adapt_and_predict(batch)
        assert torch.equal(pred[:-4],ref)
        assert torch.equal(new.queue,old.queue) and new.last_steps==old.last_steps
        assert torch.equal(w,weights)
        assert torch.all(pred[-4:]<=ref[-1]+1e-7)
        assert torch.all(pred[-4:]>=ref[-4]-1e-7)
        if i<3 or i>=20:
            assert torch.equal(pred[-4:],ref[-1].expand(4,-1))
            assert signals[-1]==0
