"""Replay raw Task A source folds, then reconstruct from the v5.3 archive."""
import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

prior = import_module("46_replay_loco_v53")
fit = prior.fit
from src.methods.ta_ssa_v54 import V54Adapter, METHODS, SIGNALS

CACHE = Path("data/processed/loco_v54")
OUT = fit.OUT/"v54"


def reconstruct(old):
    f = dict(zip(prior.SIGNALS,old["signals"].T,strict=True))
    src,kept = old["pred"][:2].astype(float)
    n = len(src)
    live = (np.arange(n)>=3)&(old["trace"][:,4]>0)
    m = f["mean_z"]
    rise = np.zeros(n)
    rise[8:] = m[8:]-m[5:-3]
    rise[~live] = 0.
    e = np.clip((m-1)/2,0,1)*np.clip(rise/2,0,1)
    pressure = np.zeros(n)
    for i in np.flatnonzero(live):
        pressure[i] = max(e[i],pressure[i-1]/2)
    offset = f["offset"]*(1-pressure)
    q = np.clip((f["drop"]-.02)/.10,0,1)
    r = f["limit_strength"]
    u = np.maximum(0.,f["source_level"]*np.clip((m-offset*(1-q)-1)/2,0,1)-r)*live
    targets = np.vstack([u,f["target_extra"],u])
    smooth = np.zeros_like(targets)
    alpha = np.zeros(n)
    for i in np.flatnonzero(live):
        change = targets[:,i]-smooth[:,i-1]
        rate = .5+.5*pressure[i]*(change>0)
        rate[0] = .5
        smooth[:,i] = smooth[:,i-1]+change*rate
        alpha[i] = rate[2]
    strengths = np.minimum(1.,r+smooth)
    weight = strengths[:,:,None]*(kept>src)
    out = np.where(live[None,:,None],weight*src+(1-weight)*kept,old["pred"][4])
    return out,np.column_stack((rise,e,pressure,offset,u,alpha,smooth[2],strengths.T))


def audit(old,pred,weights,trace,signals):
    assert old["methods"].tolist()==list(prior.METHODS) and old["inputs"].tolist()==list(prior.SIGNALS)
    assert pred.shape==(len(METHODS),len(trace),16) and np.isfinite(pred).all()
    assert signals.shape==(len(trace),len(SIGNALS)) and np.isfinite(signals).all()
    np.testing.assert_array_equal(pred[:8],old["pred"][[0,1,2,3,4,5,6,9]])
    np.testing.assert_array_equal(trace,old["trace"])
    np.testing.assert_array_equal(weights,old["weights"])
    np.testing.assert_array_equal(signals[:,:len(prior.SIGNALS)],old["signals"])
    ref,expected = reconstruct(old)
    current = signals[:,len(prior.SIGNALS):]
    np.testing.assert_allclose(pred[8:],ref,rtol=0,atol=3e-7)
    np.testing.assert_allclose(current,expected,rtol=0,atol=1e-10)
    shared = (trace[:,4]==0)|(np.arange(len(trace))<8)
    np.testing.assert_array_equal(pred[8:,shared],np.repeat(pred[7:8,shared],3,axis=0))
    assert np.all(pred[-1]<=pred[7]+2e-7)
    return np.abs(pred[8:]-ref).max(),np.abs(current-expected).max()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=int,choices=(1,2),required=True)
    torch.set_num_threads(4)
    prior.replayer.replay(parser.parse_args().source,V54Adapter,CACHE,prior.CACHE,METHODS,SIGNALS,audit)
