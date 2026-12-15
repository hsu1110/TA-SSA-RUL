"""Raw source-only replay and independent v6.2 verification."""
import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

prior = import_module("63_replay_loco_v61")
fit = prior.fit
from src.methods.ta_ssa_v62 import V62Adapter, METHODS, SIGNALS

CACHE = Path("data/processed/loco_v62")
OUT = fit.OUT/"v62"


def audit(old,pred,weights,trace,signals):
    assert old["methods"].tolist()==list(prior.METHODS) and old["inputs"].tolist()==list(prior.SIGNALS)
    assert pred.shape==(len(METHODS),len(trace),16) and np.isfinite(pred).all()
    assert signals.shape==(len(trace),len(SIGNALS)) and np.isfinite(signals).all()
    np.testing.assert_array_equal(pred[:-3],old["pred"])
    np.testing.assert_array_equal(trace,old["trace"])
    np.testing.assert_array_equal(weights,old["weights"])
    np.testing.assert_array_equal(signals[:,:len(prior.SIGNALS)],old["signals"])
    f = dict(zip(prior.SIGNALS,old["signals"].T,strict=True))
    p = old["pred"].astype(float)
    level = p[0].clip(0,1).mean(axis=1)
    history = np.lib.stride_tricks.sliding_window_view(level[3:],4)
    fall = np.r_[np.zeros(6),history[:,0]-history[:,-1]]
    down = np.r_[np.zeros(6),np.all(np.diff(history,axis=1)<0,axis=1)]
    d = np.clip(.5*f["mean_z"]-.5,0,1)
    t = down*np.clip(50*fall,0,1)
    q = np.column_stack([d,t,d*t])
    lo,hi = f["weight_v61"],f["reset_weight"]
    expected = np.column_stack([fall,down,q,lo[:,None]+q*(hi-lo)[:,None]])
    actual = signals[:,-8:]
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-10)
    # Interpolate stored predictions, independently of the online weight calculation.
    reset,base = p[prior.METHODS.index("reset_only")],p[-1]
    ref = base+q.T[:,:,None]*(reset-base)
    np.testing.assert_allclose(pred[-3:],ref,rtol=0,atol=3e-7)
    fixed = (trace[:,4]==0)|(f["positive_evidence"]==0)|(f["weak_factor"]==1)
    for path,score in zip(pred[-3:],q.T,strict=True):
        mask = fixed|(score==0)
        np.testing.assert_array_equal(path[mask],base[mask])
    assert np.all(pred[-3:]>=reset) and np.all(pred[-3:]<=base)
    return np.abs(pred[-3:]-ref).max(),np.abs(actual-expected).max()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=int,choices=(1,2),required=True)
    torch.set_num_threads(4)
    prior.prior.prior.replayer.replay(parser.parse_args().source,V62Adapter,CACHE,prior.CACHE,METHODS,SIGNALS,audit)
