"""Task A online adapters with the source BN running statistics fixed."""

import copy
import math

import torch
from torch import nn
from torch.nn.utils import parameters_to_vector

from src.methods.online_rul import ssa_loss


class FrozenBNSSA:
    def __init__(self, model, stats):
        self.model = model.eval().requires_grad_(False)
        self.stats = stats
        for module in model.encoder.modules():
            if isinstance(module, nn.BatchNorm1d):
                module.requires_grad_(True)
        self.affine = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.Adam(self.affine, lr=.002)
        self.last_steps = []

    def step(self, loss):
        if not loss.isfinite():
            raise FloatingPointError("Nonfinite alignment loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(self.affine, 1., error_if_nonfinite=True)
        with torch.no_grad():
            before = parameters_to_vector(self.affine)
            self.optimizer.step()
            displacement = (parameters_to_vector(self.affine) - before).double().norm().item()
        self.last_steps.append(dict(loss=loss.item(), grad_norm=grad.item(), lr=self.optimizer.param_groups[0]["lr"],
                                    step_l2=displacement))

    def adapt_and_predict(self, batch_x):
        self.last_steps = []
        if len(batch_x) >= 2:
            self.step(ssa_loss(self.model.extract_features(batch_x), self.stats))
        with torch.no_grad():
            return self.model(batch_x).flatten()


class TASSAAdapter(FrozenBNSSA):
    def __init__(self, model, stats, gate_mode="loss"):
        super().__init__(model, stats)
        if gate_mode not in ("none", "loss", "lr"):
            raise ValueError(f"Unknown gate mode: {gate_mode}")
        self.gate_mode = gate_mode
        self.base_lr = self.optimizer.param_groups[0]["lr"]
        self.encoder_frozen = copy.deepcopy(model.encoder).eval().requires_grad_(False)
        self.monitor_weights = stats["alpha"] / stats["alpha"].sum()
        self.initial = []
        self.queue = stats["V_s"].new_empty(0, stats["K"])
        self.t = 0
        self.gamma = 1.
        self.drift = self.raw_distance = self.threshold = math.nan

    def project(self, features):
        return (features - self.stats["mu_S"]) @ self.stats["V_s"]

    @torch.no_grad()
    def update_gate(self, x):
        mon = self.project(self.encoder_frozen(x))
        self.t += 1
        if self.t <= 3:
            self.initial.append(mon)
            if self.t == 3:
                initial = torch.cat(self.initial)
                self.center = initial.mean(0)
                radii = self.radii(initial)
                rng = torch.Generator(device=initial.device).manual_seed(0)
                idx = torch.randint(len(initial), (200, 16), generator=rng, device=initial.device)
                bootstrap = radii[idx].mean(1)
                self.drift = bootstrap.mean().item()
                self.scale = max(bootstrap.std(correction=0).item(), .10 * self.drift) + 1e-6
                self.threshold = self.drift + 4.5 * self.scale
                self.initial.clear()
            return
        self.raw_distance = self.radii(mon).mean().item()
        self.drift = .7 * self.drift + .3 * self.raw_distance
        logit = -2 * (self.drift - self.threshold) / self.scale
        self.gamma = min(self.gamma, torch.sigmoid(torch.tensor(logit, dtype=torch.float64)).item())

    def radii(self, projection):
        return (((projection - self.center).square() * self.monitor_weights).sum(-1) + 1e-8).sqrt()

    def adapt_and_predict(self, batch_x):
        self.update_gate(batch_x)
        self.last_steps = []
        weight = 1. if self.gate_mode == "none" else self.gamma
        enabled = weight >= 1e-3
        if self.gate_mode == "lr":
            self.optimizer.param_groups[0]["lr"] = self.base_lr * weight
        if enabled and len(self.queue) + len(batch_x) >= 2:
            for _ in range(3 if self.t <= 3 else 1):
                current = self.project(self.model.extract_features(batch_x))
                recent = torch.cat((self.queue, current))[-64:]
                var, mean = torch.var_mean(recent, dim=0, correction=0)
                diff_std = (var + 1e-6).sqrt() - self.stats["std_H_within"]
                cost = (mean - self.stats["mu_H"]).square() + diff_std.square()
                loss = (self.stats["alpha"] * cost).sum()
                self.step(weight * loss if self.gate_mode == "loss" else loss)
        with torch.no_grad():
            features = self.model.extract_features(batch_x)
            if enabled:
                self.queue = torch.cat((self.queue, self.project(features)))[-64:].detach()
            pred = self.model.predict_from_features(features).flatten()
        return pred, self.drift, weight
