"""Accelerate positive gaps after stopping, sharing the entire v5.4 trajectory."""
import torch

from src.methods.ta_ssa_v54 import V54Adapter, SIGNALS as OLD_SIGNALS, clip

METHODS = ("Source-Only","v2","v4_1","v4_10","v5","v51","v52","v53","v54",
           "no_level","pos_now","v55")
SIGNALS = (*OLD_SIGNALS,"signed_gap","gap_factor","clock_no_level","clock_v55","weight_v55")


class PositiveHandoff:
    def __init__(self):
        self.no_level = self.clock = 0.

    @torch.no_grad()
    def advance(self,source,retained,base,level,limit,stopped):
        delta = retained-source
        gap = delta.double().mean().item()
        g = clip(gap/.10)
        if stopped:
            speed = .1+(1/3-.1)*level**2*g
            self.no_level = min(1.,self.no_level+speed+(1/2-1/3)*g)
            self.clock = min(1.,self.clock+.1+(.5-.1)*level**2*g)
            if self.clock >= 1-1e-12:
                self.no_level = self.clock = 1.
            elif self.no_level >= 1-1e-12:
                self.no_level = 1.
            clocks = source.new_tensor([self.no_level,1.,self.clock])[:,None]
            limited = retained-limit*delta.clamp_min(0)
            mixed = (1-clocks)*limited+clocks*source
            paths = torch.where(delta>0,mixed,base)
        else:
            paths = base.expand(3,-1)
        return paths,(gap,g,self.no_level,self.clock,limit)


class V55Adapter(V54Adapter):
    def __init__(self,model,stats):
        super().__init__(model,stats)
        self.handoff = PositiveHandoff()

    def adapt_and_predict(self,batch_x):
        pred,weights,signals = super().adapt_and_predict(batch_x)
        f = dict(zip(OLD_SIGNALS,signals,strict=True))
        paths,features = self.handoff.advance(pred[0],pred[1],pred[-1],f["source_level"],
                                              f["weight_v54"],self.gamma<.001)
        return torch.vstack((pred[:8],pred[-1],paths)),weights,(*signals,*features)
