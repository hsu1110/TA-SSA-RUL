import torch
from torch import nn

from src.methods.source_stats import soft_histogram


METHODS = ("Source-Only", "BN-adapt", "FR", "SSA")


class OnlineRUL:
    """Independent per-bearing state. Each call consumes only the current normalized batch."""

    def __init__(self, method, model, stats):
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        self.model = model.requires_grad_(False)
        self.model.train(method != "Source-Only")
        self.bn = [layer for layer in model.encoder.modules() if isinstance(layer, nn.BatchNorm1d)]
        self.stats = stats
        self.steps = 0
        self.opt = None
        if method == "SSA":
            for layer in self.bn:
                layer.requires_grad_(True)
            self.opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.002)
        elif method == "FR":
            self.model.encoder.requires_grad_(True)
            self.opt = torch.optim.Adam(self.model.encoder.parameters(), lr=.0001)

    def alignment_loss(self, z):
        s = self.stats
        if self.method == "FR":
            values = torch.cat((z, self.model.predict_from_features(z)), dim=1)
            q = soft_histogram(values, s["fr_min"], s["fr_max"], s["fr_cuts"], s["fr_temperature"])
            # Smooth both normalized histograms identically, including empty bins.
            p = (s["fr_prob"] + 1e-8) / (1 + 1e-8 * q.shape[1])
            q = (q + 1e-8) / (1 + 1e-8 * q.shape[1])
            return .5 * ((p - q) * (p.log() - q.log())).sum()
        projection = (z - s["mu_S"]) @ s["V_s"]
        variance, mean = torch.var_mean(projection, dim=0, correction=0)
        target = variance + 1e-6
        source = s["var_all"]
        divergence = .5 * ((target + mean.square()) / source + (source + mean.square()) / target - 2)
        return (s["alpha"] * divergence).sum()

    def adapt_and_predict(self, batch_x):
        if self.method == "Source-Only" or len(batch_x) < 2:
            self.model.eval()
            with torch.no_grad():
                prediction = self.model(batch_x).flatten()
            self.model.train(self.method != "Source-Only")
            return prediction
        if self.opt is None:
            with torch.no_grad():
                self.model(batch_x)
        else:
            self.opt.zero_grad(set_to_none=True)
            loss = self.alignment_loss(self.model.extract_features(batch_x))
            if not loss.isfinite():
                raise FloatingPointError(f"Nonfinite {self.method} loss")
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.encoder.parameters(), 1.0, error_if_nonfinite=True)
            self.opt.step()
            self.steps += 1
        # Use current-batch BN for prediction as during adaptation. Write buffers once per file.
        for layer in self.bn:
            layer.track_running_stats = False
        try:
            with torch.no_grad():
                return self.model(batch_x).flatten()
        finally:
            for layer in self.bn:
                layer.track_running_stats = True
