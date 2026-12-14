"""Recheck source controls and reconstruct the three new readouts from the v5.2 archive."""
import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

prior = import_module("42_replay_loco_v52")
replayer = import_module("36_replay_loco_v5")
fit = prior.fit
from src.methods.ta_ssa_v53 import V53Adapter, METHODS, SIGNALS

CACHE = Path("data/processed/loco_v53")
OUT = fit.OUT/"v53"


def reconstruct(old):
    a = dict(zip(prior.SIGNALS,old["signals"].T,strict=True))
    src,retained = old["pred"][:2].astype(float)
    level = src.clip(0,1).mean(axis=1)
    n = len(level)
    drop = np.zeros(n)
    drop[3:] = level[:3].mean()-np.lib.stride_tricks.sliding_window_view(level,3)[1:].mean(axis=1)
    q = np.clip((drop-.02)/.1,0,1)
    r = level*q
    live = (np.arange(n)>=3)&(old["trace"][:,4]>0)
    update = live & (drop<=.02) & (a["z"]<3.)
    offset = np.zeros(n+1)
    m = a["mean_z"]
    for i in range(n):
        offset[i+1] = offset[i]+(.1*(np.clip(m[i],0.,2.)-offset[i]) if update[i] else 0.)
    d = np.clip((m-offset[:-1]*(1-q)-1)/2,0.,1.)
    u = np.where(live,np.maximum(0.,level*d-r),0.)
    smooth = lambda x: np.where(live,np.convolve(x,.5**np.arange(1,n+1))[:n],0.)
    extra = smooth(u)
    grad = smooth(np.where(live,a["combined_strength"]-r,0.))
    strengths = np.clip(np.array([r+u,r+grad,r+extra]),0.,1.)
    positive = retained>src
    blend = strengths[:,:,None]*positive
    ref = np.where(live[None,:,None],blend*src+(1-blend)*retained,old["pred"][5])
    signals = np.column_stack((level,drop,r,a["clock"],a["z"],m,a["raw_count"],
                  a["combined_strength"],a["weight_v52"],offset[:-1],update,offset[1:],u,extra,strengths.T))
    return ref,signals


def audit(old,pred,weights,trace,signals):
    assert old["methods"].tolist()==list(prior.METHODS) and old["inputs"].tolist()==list(prior.SIGNALS)
    assert pred.shape==(len(METHODS),len(trace),16) and np.isfinite(pred).all()
    assert signals.shape==(len(trace),len(SIGNALS)) and np.isfinite(signals).all()
    np.testing.assert_array_equal(pred[:7],old["pred"][[0,1,2,3,5,6,-1]])
    np.testing.assert_array_equal(trace,old["trace"])
    np.testing.assert_array_equal(weights,old["weights"])
    ref, expected = reconstruct(old)
    np.testing.assert_allclose(pred[7:],ref,atol=3e-7,rtol=0)
    np.testing.assert_allclose(signals,expected,atol=1e-10,rtol=0)
    shared = (trace[:,4]==0)|(np.arange(len(trace))<3)
    np.testing.assert_array_equal(pred[7:,shared],np.repeat(pred[4:5,shared],3,axis=0))
    return np.abs(pred[7:]-ref).max(),np.abs(signals-expected).max()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=int,choices=(1,2),required=True)
    torch.set_num_threads(4)
    replayer.replay(parser.parse_args().source,V53Adapter,CACHE,prior.CACHE,METHODS,SIGNALS,audit)
