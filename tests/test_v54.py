import copy

import pytest
import torch

from src.methods.ta_ssa_v53 import V53Adapter
from src.methods.ta_ssa_v54 import DriftResponse, V54Adapter
from src.models.backbone_1d import ResNet1D18


def test_nonoverlapping_means_fast_attack_then_gradual_release():
    rule = DriftResponse()
    for t in range(1,9):
        result = rule.advance(t,t>3,1.,1.,0.,1.,0.,0.)
        assert result[2]==0 and result[-1]==0
    result = rule.advance(9,True,3.,1.,0.,1.,0.,.5)
    assert result[:7]==pytest.approx((2.,1.,1.,0.,1.,1.,1.))
    assert result[-3:]==pytest.approx((.5,.5,1.))
    result = rule.advance(10,True,1.,1.,0.,1.,0.,0.)
    assert result[2]==result[5]==result[-1]==.5
    result = rule.advance(11,False,6.,1.,0.,1.,.3,0.)
    assert result[2]==0. and result[-3:]==(.3,.3,.3)


def test_plateau_does_not_attenuate_offset():
    rule = DriftResponse()
    for t in range(4,65):
        result = rule.advance(t,True,2.5,.95,0.,1.8,0.,0.)
        assert result[2]==0. and result[3]==1.8 and result[-1]==0.


def test_adapters_share_update_and_stop():
    torch.manual_seed(54)
    net = ResNet1D18().eval()
    stats = dict(K=8,mu_S=torch.zeros(256),V_s=torch.eye(256)[:,:8],alpha=torch.ones(8),
                 mu_H=torch.ones(8),std_H_within=torch.ones(8))
    old,new = V53Adapter(copy.deepcopy(net),stats),V54Adapter(copy.deepcopy(net),stats)
    x = torch.randn(16,2,1024)
    for i,batch in enumerate([x]*10+[x*10000]+[x]*10):
        ref,w,_ = old.adapt_and_predict(batch)
        p,weights,_ = new.adapt_and_predict(batch)
        assert torch.equal(p[:8],ref[[0,1,2,3,4,5,6,9]])
        assert torch.equal(new.queue,old.queue) and new.last_steps==old.last_steps
        assert torch.equal(w,weights)
        if i<8 or i>=10:
            assert torch.equal(p[-3:],ref[-1].expand(3,-1))
