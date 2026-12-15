"""Causal gap baseline and release of excess positive-gap handoff progress."""
from collections import deque
from statistics import median

import torch

from src.methods.ta_ssa_v54 import clip
from src.methods.ta_ssa_v63 import V63Adapter, METHODS as OLD_METHODS, SIGNALS as OLD_SIGNALS

METHODS = (*OLD_METHODS, "gap_only64", "release_only64", "v64")
SIGNALS = (*OLD_SIGNALS, "history64", "baseline64", "excess64", "pre64",
           "clock64", "lead64", "post64")


class GapRelease:
    def __init__(self):
        self.history = deque(maxlen=9)
        self.previous = self.progress = 0.

    def advance(self, t, level, drop, gap, clock, risk):
        n = len(self.history)
        baseline = max(0., median(self.history)) if n>=3 else 0.
        excess = max(0., gap-baseline)
        pre = post = 0.
        if clock == 0 and t>3:
            pre = .5*clip((level-.6)/.2)*clip((drop-.02)/.02)*clip(excess/.1)
            if drop<=.02:
                self.history.append(gap)
        elif 0 < clock < 1:
            step = clock-self.previous
            lead = self.progress-self.previous
            extra = lead+risk*(.5-step) if risk>0 else .5*lead
            self.progress = min(1., max(self.progress, clock+extra))
            post = clip((self.progress-clock)/(1-clock))
        elif clock >= 1:
            self.progress = 1.
        self.previous = clock
        return float(n), baseline, excess, pre, self.progress, self.progress-clock, post


class V64Adapter(V63Adapter):
    def __init__(self, model, stats):
        super().__init__(model, stats)
        self.gap_release = GapRelease()

    def adapt_and_predict(self, batch_x):
        pred, weights, signals = super().adapt_and_predict(batch_x)
        with torch.no_grad():
            f = dict(zip(OLD_SIGNALS, signals, strict=True))
            state = self.gap_release.advance(self.t, f["source_level"], f["drop"],
                                             f["gap63"], f["clock"], f["risk63"])
            base = pred[OLD_METHODS.index("v62")]
            if self.t>3 and f["clock"]<1:
                diff = (base-pred[0].clamp(0,1)).clamp_min(0)
                updated = base-(state[3]+state[-1])*diff
            else:
                updated = base
            a,b = (updated,pred[-1]) if f["clock"]==0 else (pred[-1],updated)
            return torch.vstack((pred, a, b, updated)), weights, (*signals, *state)
