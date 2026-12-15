import copy
import pytest
import torch

from src.methods.ta_ssa_v63 import V63Adapter
from src.methods.ta_ssa_v64 import GapRelease, V64Adapter
from src.models.backbone_1d import ResNet1D18


def test_calibration_quiet_history_and_freeze():
    control = GapRelease()
    for t in range(1,4):
        assert control.advance(t,.9,0.,.9,0.,0.)[0]==0
    for i,gap in enumerate([.04,.06,.2]):
        assert control.advance(i+4,.9,0.,gap,0.,0.)[0]==i
    assert control.advance(7,.9,.04,.1,0.,1.)[:4]==pytest.approx((3,.06,.04,.2))
    assert control.advance(8,.9,.04,.03,0.,.3)[:4]==pytest.approx((3,.06,0,0))
    assert control.advance(9,.9,.01,.12,.2,0.)[0]==3
    assert control.advance(10,.9,.01,.12,.4,0.)[0]==3


def test_trailing_nine_and_negative_history():
    control = GapRelease()
    for t in range(4,14):
        control.advance(t,.9,0.,t/100,0.,0.)
    assert control.advance(14,.9,.04,.12,0.,1.)[:4]==pytest.approx((9,.09,.03,.15))
    control = GapRelease()
    for t in range(4,7):
        control.advance(t,.9,0.,-.04,0.,0.)
    assert control.advance(7,.9,.04,.08,0.,.8)[:4]==pytest.approx((3,0,.08,.4))


def test_release_never_rewinds_and_risk_can_return():
    control = GapRelease()
    def step(c,r):
        return control.advance(10,.9,.05,.1,c,r)[4:6]
    assert step(.1,1.)==pytest.approx((.5,.4))
    assert step(.2,0.)==pytest.approx((.5,.3))
    assert step(.4,0.)==pytest.approx((.55,.15))
    assert step(.6,1.)==pytest.approx((1.,.4))
    assert step(.8,0.)==pytest.approx((1.,.2))
    assert step(1.,0.)==pytest.approx((1.,0.))


def test_same_trajectory_and_bounded_lowering():
    torch.manual_seed(64)
    model = ResNet1D18().eval()
    stats = dict(K=8,mu_S=torch.zeros(256),V_s=torch.eye(256)[:,:8],alpha=torch.ones(8),
                 mu_H=torch.ones(8),std_H_within=torch.ones(8))
    old,new = V63Adapter(copy.deepcopy(model),stats),V64Adapter(copy.deepcopy(model),stats)
    x = torch.randn(16,2,1024)
    for i,batch in enumerate([x]*10+[x*10000]+[x]*11):
        ref,w,_ = old.adapt_and_predict(batch)
        pred,weights,signals = new.adapt_and_predict(batch)
        assert torch.equal(pred[:-3],ref)
        assert torch.equal(new.queue,old.queue) and new.last_steps==old.last_steps
        assert torch.equal(w,weights)
        assert torch.all(pred[-3:]<=ref[-4])
        assert torch.all(pred[-3:]>=ref[-1]-1e-7)
        if i<3 or i>=20:
            assert torch.equal(pred[-3:],ref[-1].expand(3,-1))
            assert signals[-1]==0
