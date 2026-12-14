"""Asymmetric RUL risk for the Task A robustness audit (offline only)."""
import numpy as np


def penalties(error):
    """Each component averages over all windows, with zero on the opposite side."""
    e = np.asarray(error, dtype=np.float64)
    if not e.size or not np.isfinite(e).all():
        raise ValueError("Empty or nonfinite residuals")
    return np.expm1(np.maximum(e, 0)/.10), np.expm1(np.maximum(-e, 0)/.13)


def scores(pred, fpt, trigger):
    """fpt and trigger are one-based. The FPT file is still healthy."""
    n = len(pred)
    if not (pred.shape == (n, 16) and 0 < fpt < n and 1 < trigger <= n-9):
        raise ValueError("Expected a complete stream and ten trigger-aligned jumps")
    p = np.asarray(pred, dtype=np.float64).clip(0, 1)
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite prediction")
    truth = np.minimum(1., (n-np.arange(1, n+1))/(n-fpt))
    e = p - truth[:, None]
    pos, neg = penalties(e)
    total = pos+neg
    de = e[fpt:]
    risk = total[fpt:]
    count = int(np.ceil(risk.size*.01))
    top = np.partition(risk.ravel(), -count)[-count:]
    jumps = np.abs(np.diff(p.mean(1)[trigger-2:trigger+9]))
    return dict(health_mae=np.abs(e[:fpt]).mean(), degrad_rmse=np.sqrt((de**2).mean()),
                rmse=np.sqrt((e**2).mean()), mae=np.abs(e).mean(), asymmetric_score=total.mean(),
                health_score=total[:fpt].mean(), degrad_score=risk.mean(),
                degrad_over=pos[fpt:].mean(), degrad_under=neg[fpt:].mean(),
                bias=de.mean(), positive_mean=de.clip(min=0).mean(), over_rate=(de>0).mean(),
                over_010=(de>.10).mean(), peak10=jumps.max(),
                top_1pct_share=top.sum()/risk.sum() if risk.sum() else 0.)
