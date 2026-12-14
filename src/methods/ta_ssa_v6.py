"""Joint pre/post-stop readout. Only causal inputs from the v5.4 trajectory."""
import torch

from src.methods.ta_ssa_v54 import clip
from src.methods.ta_ssa_v55 import V55Adapter, SIGNALS as OLD_SIGNALS

METHODS = ("Source-Only","v2","v4_1","v4_10","v5","v51","v52","v53","v54","v55",
           "pre_only","post_only","lower_only","raise_only","v6")
SIGNALS = (*OLD_SIGNALS,"positive_evidence","negative_evidence","lower_weight","raise_weight")


class JointRisk:
    def __init__(self):
        self.lower = self.raise_ = 0.

    @torch.no_grad()
    def advance(self,source,base,level,drop,mean_z,gap,enabled,stopped):
        if not enabled:
            self.lower = self.raise_ = 0.
            return base.expand(5,-1),(0.,0.,0.,0.)
        h = clip((level-.6)/.2)
        z = clip((mean_z-1)/2)
        pos = h*z*clip(drop/.02)*clip((.12-drop)/.04)
        neg = h*(1-z)*clip((.04-drop)/.02)*(gap<0)
        self.lower = .5*(self.lower+pos)
        self.raise_ = .5*(self.raise_+neg)
        b,s = base.clamp(0,1),source.clamp(0,1)
        lower = b-self.lower*(b-s).clamp_min(0)
        upper = b+self.raise_*(s-b).clamp_min(0)
        both = torch.where(b>s,lower,upper)
        pre,post = (base,both) if stopped else (both,base)
        return torch.stack((pre,post,lower,upper,both)),(pos,neg,self.lower,self.raise_)


class V6Adapter(V55Adapter):
    def __init__(self,model,stats):
        super().__init__(model,stats)
        self.risk = JointRisk()

    def adapt_and_predict(self,batch_x):
        pred,weights,signals = super().adapt_and_predict(batch_x)
        f = dict(zip(OLD_SIGNALS,signals,strict=True))
        paths,new = self.risk.advance(pred[0],pred[8],f["source_level"],f["drop"],f["mean_z"],
                                      f["signed_gap"],self.t>3 and f["clock"]<1,self.gamma<.001)
        return torch.vstack((pred[:9],pred[-1],paths)),weights,(*signals,*new)
