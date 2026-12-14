"""Replay v5.2 from raw signals, then reconstruct the decisions from v5.1."""
import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

prior = import_module("39_replay_loco_v51")
fit, run = prior.fit, prior.run
from src.methods.ta_ssa_v52 import V52Adapter, ARMS, METHODS, SIGNALS

CACHE = Path("data/processed/loco_v52")
OUT = fit.OUT/"v52"


def counts(test):
    idx = np.arange(len(test))
    return idx-np.maximum.accumulate(np.where(test, -1, idx))


def audit(old, pred, weights, trace, signals):
    assert old["methods"].tolist()==list(prior.METHODS)
    assert old["inputs"].tolist()==list(prior.SIGNALS)
    assert pred.shape==(len(METHODS),len(trace),16) and np.isfinite(pred).all()
    assert signals.shape==(len(trace),len(SIGNALS)) and np.isfinite(signals).all()
    prev = old["pred"]
    np.testing.assert_array_equal(pred[:7],prev[[0,1,2,3,4,5,8]])
    np.testing.assert_array_equal(trace,old["trace"])
    np.testing.assert_array_equal(weights,old["weights"])
    np.testing.assert_array_equal(signals[:,:10],old["signals"])
    pre = trace[:,4]>0
    assert pre[:3].all() and not pre[-1] and np.array_equal(pre,np.minimum.accumulate(pre))
    z = np.zeros(len(trace))
    mu = trace[2,1]
    z[3:] = (trace[3:,0]-mu)*4.5/(trace[2,2]-mu)
    avg = np.convolve(z,np.ones(3)/3,mode="full")[:len(z)]
    raw, smooth = counts(pre & (z>1)), counts(pre & (avg>1))
    np.testing.assert_array_equal(signals[:,10:12],np.column_stack([raw,smooth]))
    flags = np.array([raw>=1, raw>=2, raw>=5, smooth>=3, raw>=3])
    ref = np.where(flags[:,:,None],prev[8],prev[5])
    strengths = np.where(flags.T,old["signals"][:,9:10],old["signals"][:,2:3])
    np.testing.assert_array_equal(pred[7:],ref)
    np.testing.assert_array_equal(signals[:,12:],strengths)
    np.testing.assert_array_equal(pred[7:,~pre],np.repeat(prev[5:6,~pre],len(ARMS),axis=0))
    return np.abs(pred[7:]-ref).max(),np.abs(signals[:,12:]-strengths).max()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=int,choices=(1,2),required=True)
    torch.set_num_threads(4)
    prior.prior.replay(parser.parse_args().source,V52Adapter,CACHE,prior.CACHE,METHODS,SIGNALS,audit)
