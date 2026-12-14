"""Causal positive uplift control and source-level weighted handoff."""
from collections import deque

import torch

from src.methods.ta_ssa_v41 import AdaptiveSwitch, V41Adapter

METHODS = ("Source-Only", "v2", "v4_1", "v4_10", "v41", "limit", "handoff", "v5")
SIGNALS = ("source_level", "drop", "limit", "speed_factor", "clock", "positive_weight")


class V5Readout:
    """One instance per stream. No reference targets, sequence length or future files."""
    def __init__(self):
        self.levels = deque(maxlen=3)
        self.baseline = None
        self.switch = AdaptiveSwitch()

    @torch.no_grad()
    def advance(self, source, retained, fixed, stopped):
        level = source.double().clamp(0, 1).mean().item()
        self.levels.append(level)
        recent = sum(self.levels)/len(self.levels)
        if self.baseline is None:
            drop = 0.
            if len(self.levels) == 3:
                self.baseline = recent
        else:
            drop = self.baseline - recent
        strength = level * min(1., max(0., (drop-.02)/.10))
        gap = retained-source
        limited = retained-strength*gap.clamp_min(0)
        factor = level**2 * min(1., max(0., gap.double().mean().item()/.10))
        weight = self.switch.advance(stopped, factor)
        w = retained.new_tensor(weight)
        out = torch.stack(((1-fixed)*limited+fixed*source,
                           (1-w)*retained+w*source,
                           (1-w)*limited+w*source))
        return out, (level, drop, strength, factor, weight, weight+(1-weight)*strength)


class V5Adapter(V41Adapter):
    def __init__(self, model, stats):
        super().__init__(model, stats)
        self.readout = V5Readout()

    def adapt_and_predict(self, batch_x):
        prior, weights, _ = super().adapt_and_predict(batch_x)
        extra, signals = self.readout.advance(prior[0], prior[1], weights[1], self.gamma < .001)
        return torch.vstack((prior[:5], extra)), weights[:3], signals
