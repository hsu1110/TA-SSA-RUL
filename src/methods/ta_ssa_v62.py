"""Relax weak-decline protection only on drift with a sustained source decline."""
from collections import deque

import torch

from src.methods.ta_ssa_v54 import clip
from src.methods.ta_ssa_v61 import V61Adapter, METHODS as OLD_METHODS, SIGNALS as OLD_SIGNALS

METHODS = (*OLD_METHODS, "drift_relief", "trend_relief", "v62")
SIGNALS = (*OLD_SIGNALS, "trend_fall", "consecutive_down", "drift_score", "trend_score",
           "joint_score62", "weight_drift62", "weight_trend62", "weight_v62")


class TrendGuard:
    def __init__(self):
        self.levels = deque(maxlen=4)

    def advance(self, t, level, mean_z, reset, weak):
        if t > 3:
            self.levels.append(level)
        s = self.levels
        fall = s[0]-s[-1] if len(s)==4 else 0.
        down = len(s)==4 and s[0]>s[1]>s[2]>s[3]
        drift = clip((mean_z-1)/2)
        trend = clip(fall/.02) if down else 0.
        scores = (drift, trend, drift*trend)
        return (fall, float(down), *scores, *(reset*(weak+(1-weak)*q) for q in scores))


class V62Adapter(V61Adapter):
    def __init__(self, model, stats):
        super().__init__(model, stats)
        self.trend_guard = TrendGuard()

    def adapt_and_predict(self, batch_x):
        pred, weights, signals = super().adapt_and_predict(batch_x)
        with torch.no_grad():
            f = dict(zip(OLD_SIGNALS, signals, strict=True))
            state = self.trend_guard.advance(self.t, f["source_level"], f["mean_z"],
                                             f["reset_weight"], f["weak_factor"])
            if self.t>3 and f["clock"]<1:
                raised = pred[OLD_METHODS.index("raise_only")]
                coeff = raised.new_tensor(state[-3:])[:, None]
                paths = raised-coeff*(raised-pred[0].clamp(0,1)).clamp_min(0)
            else:
                paths = pred[-1].expand(3,-1)
            return torch.vstack((pred, paths)), weights, (*signals, *state)
