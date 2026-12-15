"""Causal two-stage control of the residual positive gap to Source-Only."""
import torch

from src.methods.ta_ssa_v54 import clip
from src.methods.ta_ssa_v62 import V62Adapter, METHODS as OLD_METHODS, SIGNALS as OLD_SIGNALS

METHODS = (*OLD_METHODS, "pre_guard", "fast_return", "v63")
SIGNALS = (*OLD_SIGNALS, "gap63", "risk63", "clock63", "pre_fraction", "post_fraction")


class ReturnControl:
    def __init__(self):
        self.previous = self.progress = 0.

    def advance(self, level, drop, gap, clock):
        risk = clip((level-.6)/.2)*clip((drop-.02)/.02)*clip(gap/.10)
        pre = post = 0.
        if clock == 0:
            pre = .5*risk
        elif clock < 1:
            step = clock-self.previous
            # Accumulate only the additional progress to avoid drift at zero risk.
            lead = self.progress-self.previous
            self.progress = min(1., clock+(lead+risk*(.5-step)))
            post = clip((self.progress-clock)/(1-clock))
        else:
            self.progress = 1.
        self.previous = clock
        return gap, risk, self.progress, pre, post


class V63Adapter(V62Adapter):
    def __init__(self, model, stats):
        super().__init__(model, stats)
        self.control = ReturnControl()

    def adapt_and_predict(self, batch_x):
        pred, weights, signals = super().adapt_and_predict(batch_x)
        with torch.no_grad():
            f = dict(zip(OLD_SIGNALS, signals, strict=True))
            base, src = pred[-1], pred[0].clamp(0,1)
            diff = base.clamp(0,1).double()-src.double()
            state = self.control.advance(f["source_level"], f["drop"], diff.mean().item(), f["clock"])
            pre, post = state[-2:]
            if self.t>3 and f["clock"]<1:
                coeff = base.new_tensor([pre, post, pre+post])[:,None]
                paths = base-coeff*(base-src).clamp_min(0)
            else:
                paths = base.expand(3,-1)
            return torch.vstack((pred, paths)), weights, (*signals, *state)
