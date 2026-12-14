"""Pre-stop attenuation of the healthy offset and fast attack on positive uplift."""
from collections import deque

import torch

from src.methods.ta_ssa_v53 import V53Adapter, SIGNALS as OLD_SIGNALS

METHODS = ("Source-Only","v2","v4_1","v4_10","v5","v51","v52","v53","decay","fast","v54")
SIGNALS = (*OLD_SIGNALS,"rise","evidence","pressure","effective_offset","target_v54",
           "alpha_v54","extra_v54","weight_decay","weight_fast","weight_v54")


def clip(x):
    return max(0.,min(1.,x))


class DriftResponse:
    def __init__(self):
        self.history = deque(maxlen=3)
        self.pressure = 0.
        self.states = [0.,0.,0.]

    def advance(self, t, enabled, m, level, drop, offset, r, original):
        if not enabled:
            self.history.clear()
            self.states = [0.,0.,0.]
            self.pressure = 0.
            return 0.,0.,0.,offset,0.,0.,0.,r,r,r
        # m_6 is the first complete three-file mean after the calibration.
        rise = m-self.history[0] if len(self.history)==3 else 0.
        if t>=6:
            self.history.append(m)
        evidence = clip((m-1)/2)*clip(rise/2)
        self.pressure = max(evidence,.5*self.pressure)
        effective = offset*(1-self.pressure)
        q = clip((drop-.02)/.10)
        target = max(0.,level*clip((m-effective*(1-q)-1)/2)-r)
        for j,u in enumerate((target,original,target)):
            a = self.states[j]
            alpha = .5+.5*self.pressure if j!=0 and u>a else .5
            self.states[j] = (1-alpha)*a+alpha*u
        return (rise,evidence,self.pressure,effective,target,alpha,self.states[2],
                *(clip(r+a) for a in self.states))


class V54Adapter(V53Adapter):
    def __init__(self,model,stats):
        super().__init__(model,stats)
        self.response = DriftResponse()

    def adapt_and_predict(self,batch_x):
        old, weights, features = super().adapt_and_predict(batch_x)
        with torch.no_grad():
            enabled = self.t>3 and self.gamma>=.001
            f = dict(zip(OLD_SIGNALS,features,strict=True))
            state = self.response.advance(self.t,enabled,f["mean_z"],f["source_level"],f["drop"],
                                          f["offset"],f["limit_strength"],f["target_extra"])
            if enabled:
                coeff = old.new_tensor(state[-3:])[:,None]
                extra = old[1]-coeff*(old[1]-old[0]).clamp_min(0)
            else:
                extra = old[4].expand(3,-1)
            return torch.vstack((old[:7],old[-1],extra)),weights,(*features,*state)
