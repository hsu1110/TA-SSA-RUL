"""Reference adjustment and smooth positive-uplift suppression before the v2 stop."""
from src.methods.ta_ssa_v52 import V52Adapter
import torch

METHODS = ("Source-Only", "v2", "v4_1", "v4_10", "v5", "v51", "v52", "baseline", "gradual", "v53")
SIGNALS = ("source_level","drop","limit_strength","clock","z","mean_z","raw_count",
           "weight_v51","weight_v52","offset","update_allowed","offset_after",
           "target_extra","smooth_extra","weight_baseline","weight_gradual","weight_v53")


class AdaptiveReference:
    def __init__(self):
        self.offset = self.fixed_extra = self.extra = 0.

    def advance(self, level, drop, z, mean_z, r, enabled):
        prior = self.offset
        if not enabled:
            self.extra = self.fixed_extra = 0.
            return prior, False, prior, 0., 0., r, r, r
        q = min(1.,max(0.,(drop-.02)/.10))

        def target(reference):
            d = min(1.,max(0.,(mean_z-reference*(1-q)-1)/2))
            return max(0.,level*d-r)

        u = target(prior)
        self.fixed_extra = .5*(self.fixed_extra+target(0.))
        self.extra = .5*(self.extra+u)
        allowed = drop <= .02 and z < 3.
        if allowed:
            self.offset = .9*prior+.1*min(2.,max(0.,mean_z))
        return (prior,allowed,self.offset,u,self.extra,r+u,min(1.,r+self.fixed_extra),min(1.,r+self.extra))


class V53Adapter(V52Adapter):
    def __init__(self,model,stats):
        super().__init__(model,stats)
        self.reference = AdaptiveReference()

    def adapt_and_predict(self,batch_x):
        old, weights, features = super().adapt_and_predict(batch_x)
        with torch.no_grad():
            s, drop, r, _, clock, _, z, avg, _, joint, count = features[:11]
            enabled = self.t>3 and self.gamma>=.001
            state = self.reference.advance(s,drop,z,avg,r,enabled)
            if enabled:
                coeff = old.new_tensor(state[-3:])[:,None]
                extra = old[1]-coeff*(old[1]-old[0]).clamp_min(0)
            else:
                extra = old[5].expand(3,-1)
            pred = torch.vstack((old[[0,1,2,3,5,6,-1]],extra))
            return pred,weights,(s,drop,r,clock,z,avg,count,joint,features[-1],*state)
