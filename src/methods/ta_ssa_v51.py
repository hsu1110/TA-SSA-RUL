"""Causal pre-stop drift supplement. The handoff always matches v5 exactly."""
from collections import deque

import torch

from src.methods.ta_ssa_v5 import V5Adapter

METHODS = ("Source-Only", "v2", "v4_1", "v4_10", "v41", "v5", "pre_none", "pre_drift", "v51")
SIGNALS = ("source_level", "drop", "limit_strength", "speed_factor", "clock", "positive_weight",
           "z", "mean_z", "drift_strength", "combined_strength")


class V51Adapter(V5Adapter):
    def __init__(self, model, stats):
        super().__init__(model, stats)
        self.recent_z = deque(maxlen=3)

    def adapt_and_predict(self, batch_x):
        old, weights, features = super().adapt_and_predict(batch_x)
        with torch.no_grad():
            if self.t == 3:
                self.center_distance = self.drift
            z = (self.raw_distance-self.center_distance)/self.scale if self.t > 3 else 0.
            self.recent_z.append(z)
            avg = sum(self.recent_z)/len(self.recent_z)
            r = features[2]
            if self.gamma < .001:
                extra = old[-1].expand(3, -1)
                drift, combined = r, r
            else:
                drift = features[0]*min(1., max(0., (avg-1)/2))
                combined = max(r, drift)
                uplift = (old[1]-old[0]).clamp_min(0)
                extra = torch.stack([old[1], old[1]-drift*uplift, old[1]-combined*uplift])
            return (torch.vstack((old[:5], old[-1], extra)), weights,
                    (*features, z, avg, drift, combined))
