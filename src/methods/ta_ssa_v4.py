"""Causal v4 readouts sharing the same v2 adaptation trajectory."""
import torch

from src.methods.ta_ssa_v2 import TimingAdapter


class LinearSwitch:
    """Count the trigger file as the first step. The switch is irreversible."""
    def __init__(self, length):
        if type(length) is not int or length < 1:
            raise ValueError("length must be a positive integer")
        self.length = length
        self.count = 0

    def advance(self, skipped):
        if skipped or self.count:
            self.count = min(self.count + 1, self.length)
        return self.count / self.length


class V4Adapter(TimingAdapter):
    """One model per bearing/seed. Readout weights never affect adaptation."""
    def __init__(self, model, stats, lengths=(1, 3, 5, 10)):
        super().__init__(model, stats)
        if not lengths or len(set(lengths)) != len(lengths):
            raise ValueError("Expected distinct switch lengths")
        self.switches = [LinearSwitch(length) for length in lengths]

    def adapt_and_predict(self, batch_x):
        retained, _, gamma = super().adapt_and_predict(batch_x)
        with torch.no_grad():
            source = self.model.predict_from_features(self.encoder_frozen(batch_x)).flatten()
            weights = retained.new_tensor([s.advance(gamma < .001) for s in self.switches])
            mixture = (1 - weights[:, None]) * retained + weights[:, None] * source
        return source, retained, mixture, weights
