"""Exploratory v2 policy switching to the frozen readout on the first skipped file."""

import torch

from src.methods.ta_ssa_v2 import TimingAdapter


class SourceFallback(TimingAdapter):
    def __init__(self, model, stats):
        super().__init__(model, stats)
        self.switched = False

    def adapt_and_predict(self, batch_x):
        if not self.switched:
            pred, drift, gamma = super().adapt_and_predict(batch_x)
            if gamma >= 1e-3:
                return pred, drift, gamma
            self.switched = True
        # No new monitoring or adaptation after switching. Drift stays at the trigger.
        self.last_steps = []
        with torch.no_grad():
            pred = self.model.predict_from_features(self.encoder_frozen(batch_x)).flatten()
        return pred, self.drift, self.gamma
