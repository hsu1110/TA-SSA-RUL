import copy

import pytest
import torch

from src.methods.ta_ssa_v55 import V55Adapter
from src.methods.ta_ssa_v6 import JointRisk,V6Adapter
from src.models.backbone_1d import ResNet1D18


def test_two_sides_and_continuity_at_stop():
    s,b = torch.tensor([.8,.8]),torch.tensor([.9,.6])
    state = JointRisk()
    pre,p = state.advance(s,b,.8,.04,3.,.1,True,False)
    assert p==pytest.approx((1.,0.,.5,0.))
    assert torch.equal(pre[0],pre[-1]) and torch.equal(pre[1],b)
    assert pre[-1].tolist()==pytest.approx([.85,.6])
    post,q = state.advance(s,b,.8,0.,1.,-.1,True,True)
    assert q==pytest.approx((0.,1.,.25,.5))
    assert torch.equal(post[1],post[-1]) and torch.equal(post[0],b)
    assert post[-1].tolist()==pytest.approx([.875,.7])
    paths,sig = state.advance(s,b,.8,.04,3.,.1,False,True)
    assert not any(sig) and torch.equal(paths,b.expand(5,-1))


@pytest.mark.parametrize("level,drop",[(.5,.04),(.95,.15)])
def test_source_collapse_suppresses_new_adjustment(level,drop):
    s,b = torch.tensor([.5]),torch.tensor([.7])
    paths,sig = JointRisk().advance(s,b,level,drop,10.,.2,True,True)
    assert not any(sig) and torch.equal(paths,b.expand(5,-1))


def test_frozen_trajectory():
    torch.manual_seed(6)
    model = ResNet1D18().eval()
    stats = dict(K=8,mu_S=torch.zeros(256),V_s=torch.eye(256)[:,:8],alpha=torch.ones(8),
                 mu_H=torch.ones(8),std_H_within=torch.ones(8))
    old,new = V55Adapter(copy.deepcopy(model),stats),V6Adapter(copy.deepcopy(model),stats)
    x = torch.randn(16,2,1024)
    for i,batch in enumerate([x]*10+[x*10000]+[x]*11):
        ref,w,_ = old.adapt_and_predict(batch)
        pred,weights,signals = new.adapt_and_predict(batch)
        assert torch.equal(pred[:10],ref[[0,1,2,3,4,5,6,7,8,11]])
        assert torch.equal(new.queue,old.queue) and new.last_steps==old.last_steps
        assert torch.equal(w,weights)
        if i<3 or i>=20:
            assert torch.equal(pred[-5:],ref[8].expand(5,-1))
            assert not any(signals[-4:])
