"""Persistence check for the pre-stop v5.1 readout. No label or time horizon."""
import torch

from src.methods.ta_ssa_v51 import V51Adapter, SIGNALS as PREVIOUS_SIGNALS

ARMS = ("raw1", "raw2", "raw5", "smooth3", "v52")
METHODS = ("Source-Only", "v2", "v4_1", "v4_10", "v41", "v5", "v51", *ARMS)
SIGNALS = (*PREVIOUS_SIGNALS, "raw_count", "smooth_count", *("weight_"+m for m in ARMS))


class Persistence:
    def __init__(self):
        self.raw = self.smooth = 0

    def advance(self, z, mean_z, enabled):
        self.raw = self.raw+1 if enabled and z > 1 else 0
        self.smooth = self.smooth+1 if enabled and mean_z > 1 else 0
        return (self.raw >= 1, self.raw >= 2, self.raw >= 5, self.smooth >= 3, self.raw >= 3)


class V52Adapter(V51Adapter):
    def __init__(self, model, stats):
        super().__init__(model, stats)
        self.timer = Persistence()

    def adapt_and_predict(self, batch_x):
        old, weights, features = super().adapt_and_predict(batch_x)
        z, avg, _, combined = features[-4:]
        flags = self.timer.advance(z, avg, self.t > 3 and self.gamma >= .001)
        # Both paths already include the same handoff after the v2 stop.
        with torch.no_grad():
            controls = old[[0,1,2,3,4,5,8]]
            extra = torch.stack([old[-1] if flag else old[5] for flag in flags])
            strengths = tuple(combined if flag else features[2] for flag in flags)
            return (torch.vstack((controls, extra)), weights,
                    (*features, self.timer.raw, self.timer.smooth, *strengths))
