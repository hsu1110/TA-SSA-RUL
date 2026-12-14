import copy

import pytest
import torch

from src.methods.ta_ssa_v54 import V54Adapter
from src.methods.ta_ssa_v55 import PositiveHandoff, V55Adapter
from src.models.backbone_1d import ResNet1D18


def test_gap_sign_and_completion():
    state = PositiveHandoff()
    source = torch.tensor([.75,.75])
    retained = torch.tensor([1.15,.65])
    base = torch.tensor([.95,.69])
    for _ in range(4):
        y,signals = state.advance(source,retained,base,1.,.25,False)
        assert torch.equal(y,base.expand(3,-1)) and signals[3]==0.
    y,signals = state.advance(source,retained,base,1.,.25,True)
    assert signals[1:4]==pytest.approx((1.,.5,.5))
    assert torch.equal(y[:,1],base[1].expand(3))
    assert y[:,0].tolist()==pytest.approx([.90,.75,.90])
    y,signals = state.advance(source,retained,base,1.,.25,True)
    assert signals[3]==1. and torch.equal(y[:,0],source[0].expand(3))


def test_level_guard_and_nonpositive_gap():
    source = torch.tensor([.5,.5])
    a = PositiveHandoff()
    _,f = a.advance(source,source+.25,source+.2,.5,0.,True)
    assert f[3]==pytest.approx(.2) and f[2]==pytest.approx(.325)
    b = PositiveHandoff()
    for _ in range(10):
        y,f = b.advance(source,source-.25,source-.1,.5,0.,True)
        assert torch.equal(y,(source-.1).expand(3,-1))
    assert f[3]==1. and f[1]==0.


def test_shared_state_and_pre_stop_output():
    torch.manual_seed(55)
    net = ResNet1D18().eval()
    stats = dict(K=8,mu_S=torch.zeros(256),V_s=torch.eye(256)[:,:8],alpha=torch.ones(8),
                 mu_H=torch.ones(8),std_H_within=torch.ones(8))
    old,new = V54Adapter(copy.deepcopy(net),stats),V55Adapter(copy.deepcopy(net),stats)
    x = torch.randn(16,2,1024)
    for batch in [x]*10+[x*10000]+[x]*11:
        ref,w,_ = old.adapt_and_predict(batch)
        pred,weights,signals = new.adapt_and_predict(batch)
        assert torch.equal(pred[:9],ref[[0,1,2,3,4,5,6,7,10]])
        assert torch.equal(new.queue,old.queue) and new.last_steps==old.last_steps
        assert torch.equal(w,weights)
        if new.gamma>=.001:
            assert torch.equal(pred[-3:],ref[-1].expand(3,-1))
    assert signals[-2]==1. and torch.equal(pred[-1],pred[0])
