import copy
import pytest
import torch

from src.methods.ta_ssa_v62 import V62Adapter
from src.methods.ta_ssa_v63 import ReturnControl, V63Adapter
from src.models.backbone_1d import ResNet1D18


@pytest.mark.parametrize("level,drop,gap",[(.6,.04,.1),(.8,.02,.1),(.8,.04,-.1)])
def test_no_risk(level,drop,gap):
    guard = ReturnControl()
    for clock in (0.,.2,.5,.8,1.):
        assert guard.advance(level,drop,gap,clock)==pytest.approx((gap,0.,clock,0.,0.))


def test_control_switch_and_irreversible_lead():
    guard = ReturnControl()
    assert guard.advance(.7,.03,.05,0.)==pytest.approx((.05,.125,0.,.0625,0.))
    assert guard.advance(.9,.05,.11,.2)==pytest.approx((.11,1.,.5,0.,.375))
    assert guard.advance(.5,.05,.11,.4)==pytest.approx((.11,0.,.7,0.,.5))
    assert guard.advance(.9,.05,.11,.6)==pytest.approx((.11,1.,1.,0.,1.))
    assert guard.advance(.5,.05,.11,.8)==pytest.approx((.11,0.,1.,0.,1.))
    assert guard.advance(.5,.05,.11,1.)==pytest.approx((.11,0.,1.,0.,0.))


def test_same_trajectory_and_bounded_lowering():
    torch.manual_seed(63)
    model = ResNet1D18().eval()
    stats = dict(K=8,mu_S=torch.zeros(256),V_s=torch.eye(256)[:,:8],alpha=torch.ones(8),
                 mu_H=torch.ones(8),std_H_within=torch.ones(8))
    old,new = V62Adapter(copy.deepcopy(model),stats),V63Adapter(copy.deepcopy(model),stats)
    x = torch.randn(16,2,1024)
    for i,batch in enumerate([x]*10+[x*10000]+[x]*11):
        ref,w,_ = old.adapt_and_predict(batch)
        pred,weights,signals = new.adapt_and_predict(batch)
        assert torch.equal(pred[:-3],ref)
        assert torch.equal(new.queue,old.queue) and new.last_steps==old.last_steps
        assert torch.equal(w,weights)
        assert torch.all(pred[-3:]<=ref[-1])
        assert torch.all(pred[-3:]>=torch.minimum(ref[-1],ref[0].clamp(0,1))-1e-7)
        if i<3 or i>=20:
            assert torch.equal(pred[-3:],ref[-1].expand(3,-1))
            assert signals[-1]==0
