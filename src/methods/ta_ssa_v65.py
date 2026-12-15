"""Age and sustained vibration evidence discount a historical gap before stopping."""
import torch

from src.methods.ta_ssa_v54 import clip
from src.methods.ta_ssa_v64 import V64Adapter, METHODS as OLD_METHODS, SIGNALS as OLD_SIGNALS

METHODS = (*OLD_METHODS, "age_only65", "vibration_only65", "no_release65", "v65")
SIGNALS = (*OLD_SIGNALS, "last_update65", "age65", "dose65", "age_score65",
           "vibration_score65", "trust65", "baseline65", "pre_age65", "pre_vibration65", "pre65")


class GapTrust:
    def __init__(self):
        self.last = 0
        self.dose = 0.

    def advance(self, t, level, drop, gap, baseline, mean_z, clock):
        if t<=3 or clock>0:
            return (float(self.last), 0., 0., 0., 0., 1., baseline, 0., 0., 0.)
        last = self.last
        age = t-last if last else 0
        strength = clip((mean_z-1)/2)
        self.dose = self.dose+strength if strength>0 else self.dose/2
        a = age/(age+9)
        v = self.dose/(self.dose+3)
        trust = 1-a*v
        scale = .5*clip((level-.6)/.2)*clip((drop-.02)/.02)
        coeff = tuple(scale*clip((gap-baseline*q)/.1) for q in (1-a,1-v,trust))
        if drop<=.02:
            self.last = t
        return (float(last), float(age), self.dose, a, v, trust, baseline*trust, *coeff)


class V65Adapter(V64Adapter):
    def __init__(self, model, stats):
        super().__init__(model, stats)
        self.gap_trust = GapTrust()

    def adapt_and_predict(self, batch_x):
        pred, weights, signals = super().adapt_and_predict(batch_x)
        with torch.no_grad():
            f = dict(zip(OLD_SIGNALS, signals, strict=True))
            state = self.gap_trust.advance(self.t, f["source_level"], f["drop"], f["gap63"],
                                           f["baseline64"], f["mean_z"], f["clock"])
            if self.t>3 and f["clock"]==0:
                base = pred[OLD_METHODS.index("v62")]
                coeff = base.new_tensor(state[-3:])[:,None]
                age, vibration, final = base-coeff*(base-pred[0].clamp(0,1)).clamp_min(0)
                no_release = final
            else:
                age = vibration = final = pred[-1]
                no_release = pred[OLD_METHODS.index("v63")]
            paths = torch.vstack((pred,age,vibration,no_release,final))
            return paths, weights, (*signals, *state)
