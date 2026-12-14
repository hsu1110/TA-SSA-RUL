"""Causal variable-speed handoff after the v2 stop. No labels or file horizon."""
import math

import torch

from src.methods.ta_ssa_v4 import V4Adapter


def evidence(z, gap):
    """Normalize raw drift and signed readout difference before clipping RUL."""
    if not (math.isfinite(z) and math.isfinite(gap)):
        raise ValueError("Expected finite drift and readout gap")
    return min(1., max(0., (z-3.)/6.)), min(1., max(0., gap/.10))


class AdaptiveSwitch:
    def __init__(self):
        self.weight = 0.
        self.started = False

    def advance(self, skipped, factor):
        if not 0 <= factor <= 1:
            raise ValueError("Acceleration must lie in [0,1]")
        self.started |= bool(skipped)
        if self.started:
            self.weight += .1 + (1/3 - .1)*factor
            if self.weight >= 1-1e-12:
                self.weight = 1.
        return self.weight


class V41Adapter(V4Adapter):
    """Fixed controls and three readouts share one, unchanged adaptation state."""
    def __init__(self, model, stats):
        super().__init__(model, stats, lengths=(1, 10))
        self.adaptive = [AdaptiveSwitch() for _ in range(3)]

    def adapt_and_predict(self, batch_x):
        source, retained, fixed, fixed_weights = super().adapt_and_predict(batch_x)
        if self.t == 3:
            self.calibration_mean = self.drift
        z = (self.raw_distance-self.calibration_mean)/self.scale if self.t > 3 else math.nan
        gap = (retained-source).double().mean().item()
        d, g = evidence(z if self.t > 3 else 0., gap)
        weights = retained.new_tensor([a.advance(self.gamma < .001, factor)
                                       for a, factor in zip(self.adaptive, (d*g, d, g), strict=True)])
        mixed = retained * (1-weights[:, None]) + source * weights[:, None]
        return (torch.vstack((source, retained, fixed, mixed)),
                torch.cat((fixed_weights, weights)), (z, gap, d, g))
