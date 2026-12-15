"""Causal suppression of residual and weak-decline lowering on the v6 trajectory."""
import torch

from src.methods.ta_ssa_v54 import clip
from src.methods.ta_ssa_v6 import V6Adapter, SIGNALS as OLD_SIGNALS, METHODS as OLD_METHODS

METHODS = (*OLD_METHODS,"reset_only","weak_only","v61")
SIGNALS = (*OLD_SIGNALS,"weak_factor","reset_weight","weak_weight","weight_v61")


class LowerGuard:
    def __init__(self):
        self.memory = 0.

    def advance(self, evidence, drop, old_weight, stopped):
        self.memory = .5*(self.memory+evidence) if evidence>0 else 0.
        factor = 1. if stopped else clip((drop-.02)/.02)
        return factor,self.memory,old_weight*factor,self.memory*factor


class V61Adapter(V6Adapter):
    def __init__(self,model,stats):
        super().__init__(model,stats)
        self.guard = LowerGuard()

    def adapt_and_predict(self,batch_x):
        pred,weights,signals = super().adapt_and_predict(batch_x)
        with torch.no_grad():
            f = dict(zip(OLD_SIGNALS,signals,strict=True))
            state = self.guard.advance(f["positive_evidence"],f["drop"],f["lower_weight"],self.gamma<.001)
            if self.t>3 and f["clock"]<1:
                src = pred[0].clamp(0,1)
                raised = pred[OLD_METHODS.index("raise_only")]
                coeff = raised.new_tensor(state[1:])[:,None]
                paths = raised-coeff*(raised-src).clamp_min(0)
            else:
                paths = pred[-1].expand(3,-1)
            return torch.vstack((pred,paths)),weights,(*signals,*state)
