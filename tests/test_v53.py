import copy

import pytest
import torch

from src.methods.ta_ssa_v52 import V52Adapter
from src.methods.ta_ssa_v53 import AdaptiveReference, V53Adapter
from src.models.backbone_1d import ResNet1D18


def test_offset_is_lagged_and_cannot_follow_a_warning_or_source_drop():
    obj = AdaptiveReference()
    before, allowed, after, target, ema, *strengths = obj.advance(1.,0.,2.,2.,0.,True)
    assert before==0 and allowed and after==pytest.approx(.2)
    assert (target,ema)==(.5,.25)
    assert strengths==[.5,.25,.25]
    assert obj.advance(1.,0.,3.,2.,0.,True)[1:4]==pytest.approx((False,.2,.4))
    assert obj.advance(1.,.03,2.,2.,.1,True)[1:3]==(False,.2)
    assert obj.advance(1.,0.,2.,2.,.1,False)[-3:]==(.1,.1,.1)


def test_stationary_offset_recovers_and_smoothing_decays():
    obj = AdaptiveReference()
    for _ in range(80):
        row = obj.advance(.9,0.,2.5,2.5,0.,True)
    assert 1.99<obj.offset<=2.
    assert row[-3]==0. and row[-2]>.6 and row[-1]<.001
    prior = obj.advance(1.,0.,4.,4.,0.,True)
    assert obj.advance(1.,0.,0.,0.,0.,True)[4]==pytest.approx(.5*prior[4])


def test_replay_no_feedback_and_identical_handoff():
    torch.manual_seed(53)
    net = ResNet1D18().eval()
    stats = dict(K=8,mu_S=torch.zeros(256),V_s=torch.eye(256)[:,:8],alpha=torch.ones(8),
                 mu_H=torch.ones(8),std_H_within=torch.ones(8))
    old,new = V52Adapter(copy.deepcopy(net),stats),V53Adapter(copy.deepcopy(net),stats)
    x = torch.randn(16,2,1024)
    for i,batch in enumerate([x]*5+[x*10000]+[x]*10):
        ref,w,_ = old.adapt_and_predict(batch)
        pred,weights,signals = new.adapt_and_predict(batch)
        assert torch.equal(pred[:7],ref[[0,1,2,3,5,6,-1]])
        assert torch.equal(new.queue,old.queue) and new.last_steps==old.last_steps
        assert torch.equal(w,weights)
        if i<3 or i>=5:
            assert not signals[10]
            assert torch.equal(pred[-3:],ref[5].expand(3,-1))
