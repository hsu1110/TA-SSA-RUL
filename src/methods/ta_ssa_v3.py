"""Source-LOCO candidate: v2 timing with a one-sided prediction penalty."""
import math

import torch

from src.methods.ta_ssa_v2 import TimingAdapter


def upward_cost(prediction, reference, margin):
    """Penalize each window before clipping, including values above one."""
    return (prediction - reference.detach() - margin).relu().square().mean()


class UpwardAdapter(TimingAdapter):
    def __init__(self, model, stats, strength=10., margin=.02):
        super().__init__(model, stats)
        if not all(math.isfinite(v) and v >= 0 for v in (strength, margin)):
            raise ValueError("Expected finite nonnegative strength and margin")
        self.strength = strength
        self.margin = margin

    def adapt_and_predict(self, batch_x):
        # Keep the locked v1/v2 code intact. Only the objective changes.
        self.update_gate(batch_x)
        self.last_steps = []
        enabled = self.gamma >= 1e-3
        if enabled and len(self.queue) + len(batch_x) >= 2:
            with torch.no_grad():
                ref = self.model.predict_from_features(self.encoder_frozen(batch_x)).flatten()
            for _ in range(3 if self.t <= 3 else 1):
                features = self.model.extract_features(batch_x)
                recent = torch.cat((self.queue, self.project(features)))[-64:]
                var, mean = torch.var_mean(recent, dim=0, correction=0)
                alignment = (self.stats["alpha"] * self.alignment_cost(mean, var)).sum()
                pred = self.model.predict_from_features(features).flatten()
                penalty = upward_cost(pred, ref, self.margin)
                self.step(self.gamma * (alignment + self.strength * penalty))
                self.last_steps[-1].update(alignment=alignment.item(), upward=penalty.item())
        with torch.no_grad():
            features = self.model.extract_features(batch_x)
            if enabled:
                self.queue = torch.cat((self.queue, self.project(features)))[-64:].detach()
            pred = self.model.predict_from_features(features).flatten()
        return pred, self.drift, self.gamma
