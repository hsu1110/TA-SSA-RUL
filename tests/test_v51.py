import copy

import torch

from src.methods.ta_ssa_v5 import V5Adapter
from src.methods.ta_ssa_v51 import V51Adapter
from src.models.backbone_1d import ResNet1D18


def test_pre_only_and_no_future_inputs():
    torch.manual_seed(51)
    net = ResNet1D18().eval()
    stats = dict(K=8, mu_S=torch.zeros(256), V_s=torch.eye(256)[:, :8], alpha=torch.ones(8),
                 mu_H=torch.ones(8), std_H_within=torch.ones(8))
    reference = V5Adapter(copy.deepcopy(net), stats)
    candidate = V51Adapter(copy.deepcopy(net), stats)
    x = torch.randn(16,2,1024)
    for i,batch in enumerate([x]*5+[x*10000]+[x]*10):
        old,w,_ = reference.adapt_and_predict(batch)
        pred,weights,signals = candidate.adapt_and_predict(batch)
        assert torch.equal(pred[5],old[-1]) and torch.equal(w,weights)
        assert torch.equal(reference.queue,candidate.queue)
        assert reference.last_steps == candidate.last_steps
        if i < 3:
            assert signals[6:] == (0.,0.,0.,0.)
        if i < 5:
            assert torch.equal(pred[6],old[1])
            assert torch.all(pred[-1] <= pred[5]+1e-7)
        else:
            assert candidate.gamma < .001
            assert torch.equal(pred[6:],old[-1].expand(3,-1))
