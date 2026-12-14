"""Preserve the initial signed RUL correction before penalizing additional uplift."""

import torch

from src.methods.ta_ssa_v2 import TimingAdapter
from src.methods.ta_ssa_v3 import UpwardAdapter


class CalibratedUpwardAdapter(UpwardAdapter):
    def __init__(self, model, stats, strength=10., margin=.02, *, calibrated=True):
        super().__init__(model, stats, strength, margin)
        self.calibrated = calibrated
        self.initial_shifts = []
        self.offset = None

    def adapt_and_predict(self, batch_x):
        if self.t >= 3:
            return super().adapt_and_predict(batch_x)

        # Use the original v2 trajectory including Adam state for all nine steps.
        pred, drift, gamma = TimingAdapter.adapt_and_predict(self, batch_x)
        with torch.no_grad():
            source = self.model.predict_from_features(self.encoder_frozen(batch_x)).flatten()
            self.initial_shifts.append(pred - source)
            if self.t == 3:
                self.offset = torch.cat(self.initial_shifts).mean().item()
                if self.calibrated:
                    self.margin += self.offset
                self.initial_shifts.clear()
        return pred, drift, gamma
