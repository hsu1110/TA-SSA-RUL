"""Timing-only TA-SSA v2 for source validation."""

import torch

from src.methods.ta_ssa import TASSAAdapter


class TimingAdapter(TASSAAdapter):
    """Keep v1's soft loss gate until a large or sustained raw drift."""

    def __init__(self, model, stats):
        super().__init__(model, stats)
        self.warning_run = 0

    @torch.no_grad()
    def update_gate(self, x):
        super().update_gate(x)
        if self.t == 3:
            self.warning_threshold = self.drift + 3 * self.scale
        if self.t <= 3:
            return
        self.warning_run = self.warning_run + 1 if self.raw_distance >= self.warning_threshold else 0
        if self.raw_distance >= self.threshold or self.warning_run >= 3:
            # v1's running minimum keeps the gate closed on future batches.
            self.gamma = 0.
