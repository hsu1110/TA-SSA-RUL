"""Replay v6 from source data and check independent reconstruction from v5.5."""
import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

prior = import_module("53_replay_loco_v55")
fit = prior.fit
from src.methods.ta_ssa_v6 import V6Adapter, METHODS, SIGNALS

CACHE = Path("data/processed/loco_v6")
OUT = fit.OUT/"v6"


def audit(old,pred,weights,trace,signals):
    assert old["methods"].tolist()==list(prior.METHODS) and old["inputs"].tolist()==list(prior.SIGNALS)
    assert pred.shape==(len(METHODS),len(trace),16) and np.isfinite(pred).all()
    assert signals.shape==(len(trace),len(SIGNALS)) and np.isfinite(signals).all()
    np.testing.assert_array_equal(pred[:10],old["pred"][[0,1,2,3,4,5,6,7,8,11]])
    np.testing.assert_array_equal(trace,old["trace"])
    np.testing.assert_array_equal(weights,old["weights"])
    np.testing.assert_array_equal(signals[:,:len(prior.SIGNALS)],old["signals"])
    f = dict(zip(prior.SIGNALS,old["signals"].T,strict=True))
    src,adapted = old["pred"][:2]
    base = old["pred"][8]
    s,b = src.astype(float).clip(0,1),base.astype(float).clip(0,1)
    level = s.mean(axis=1)
    d = np.zeros_like(level)
    d[3:] = level[:3].mean()-np.lib.stride_tricks.sliding_window_view(level,3)[1:].mean(axis=1)
    z = ((f["mean_z"]-1)/2).clip(0,1)
    active = (np.arange(len(trace))>=3)&(f["clock"]<1)
    guard = ((level-.6)/.2).clip(0,1)*active
    gap = (adapted-src).astype(float).mean(axis=1)
    risks = np.column_stack([guard*z*(d/.02).clip(0,1)*((.12-d)/.04).clip(0,1),
                             guard*(1-z)*((.04-d)/.02).clip(0,1)*(gap<0)])
    smooth = np.zeros_like(risks)
    for i in np.flatnonzero(active):
        smooth[i] = (risks[i]+smooth[i-1])/2
    expected = np.column_stack([risks,smooth])
    actual = signals[:,len(prior.SIGNALS):]
    np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=0)
    lo,hi = smooth.T[:,:,None]
    mixed = b+np.where(b>s,lo,hi)*(s-b)
    post = (trace[:,4]==0)[:,None]
    candidate = np.stack((np.where(post,base,mixed),np.where(post,mixed,base),
                          np.minimum(b,mixed),np.maximum(b,mixed),mixed))
    ref = np.where(active[:,None],candidate,base)
    np.testing.assert_allclose(pred[10:],ref,rtol=0,atol=3e-7)
    np.testing.assert_array_equal(pred[10:,~active],np.broadcast_to(base[~active],pred[10:,~active].shape))
    assert np.all(pred[-1].clip(0,1)>=np.minimum(s,b)-2e-7)
    assert np.all(pred[-1].clip(0,1)<=np.maximum(s,b)+2e-7)
    return np.abs(pred[10:]-ref).max(),np.abs(actual-expected).max()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=int,choices=(1,2),required=True)
    torch.set_num_threads(4)
    prior.replayer.replay(parser.parse_args().source,V6Adapter,CACHE,prior.CACHE,METHODS,SIGNALS,audit)
