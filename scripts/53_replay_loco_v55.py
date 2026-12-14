"""Replay each source fold and independently reconstruct the positive clocks."""
import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

prior = import_module("50_replay_loco_v54")
fit = prior.fit
replayer = import_module("36_replay_loco_v5")
from src.methods.ta_ssa_v55 import V55Adapter, METHODS, SIGNALS

CACHE = Path("data/processed/loco_v55")
OUT = fit.OUT/"v55"


def audit(old,pred,weights,trace,signals):
    assert old["methods"].tolist()==list(prior.METHODS) and old["inputs"].tolist()==list(prior.SIGNALS)
    assert pred.shape==(len(METHODS),len(trace),16) and np.isfinite(pred).all()
    assert signals.shape==(len(trace),len(SIGNALS)) and np.isfinite(signals).all()
    np.testing.assert_array_equal(pred[:9],old["pred"][[0,1,2,3,4,5,6,7,10]])
    np.testing.assert_array_equal(trace,old["trace"])
    np.testing.assert_array_equal(weights,old["weights"])
    np.testing.assert_array_equal(signals[:,:len(prior.SIGNALS)],old["signals"])
    f = dict(zip(prior.SIGNALS,old["signals"].T,strict=True))
    src,adapted = old["pred"][:2]
    base = old["pred"][-1]
    level = src.astype(float).clip(0,1).mean(axis=1)
    gap = (adapted-src).astype(float).mean(axis=1)
    g = (gap/.10).clip(0,1)
    post = trace[:,4]==0
    assert post.any() and np.array_equal(post,np.maximum.accumulate(post))
    d = .1+(1/3-.1)*level**2*g
    c = np.minimum(1.,np.cumsum(post*(d+level**2*g/6)))
    u = np.minimum(1.,np.cumsum(post*(d+g/6)))
    assert np.all(c+1e-12>=f["clock"]) and np.all(u+1e-12>=c)
    r = f["weight_v54"]
    expected = np.column_stack([gap,g,u,c,r])
    actual = signals[:,len(prior.SIGNALS):]
    np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=0)
    pos = post[:,None] & (adapted>src)
    clocks = np.vstack([u,post,c])
    w = (clocks+(1-clocks)*r)[:,:,None]
    ref = np.where(pos,w*src+(1-w)*adapted,base)
    np.testing.assert_allclose(pred[9:],ref,rtol=0,atol=3e-7)
    np.testing.assert_array_equal(pred[9:,~pos],np.broadcast_to(base[~pos],pred[9:,~pos].shape))
    assert np.all(pred[9:]<=base+2e-7)
    return np.abs(pred[9:]-ref).max(),np.abs(actual-expected).max()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=int,choices=(1,2),required=True)
    torch.set_num_threads(4)
    replayer.replay(parser.parse_args().source,V55Adapter,CACHE,prior.CACHE,METHODS,SIGNALS,audit)
