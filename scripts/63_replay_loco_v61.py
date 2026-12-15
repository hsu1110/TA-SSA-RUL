"""Raw source-only replay and independent v6.1 verification."""
import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

prior = import_module("58_replay_loco_v6")
fit = prior.fit
from src.methods.ta_ssa_v61 import V61Adapter, METHODS, SIGNALS

CACHE = Path("data/processed/loco_v61")
OUT = fit.OUT/"v61"


def audit(old,pred,weights,trace,signals):
    assert old["methods"].tolist()==list(prior.METHODS) and old["inputs"].tolist()==list(prior.SIGNALS)
    assert pred.shape==(len(METHODS),len(trace),16) and np.isfinite(pred).all()
    assert signals.shape==(len(trace),len(SIGNALS)) and np.isfinite(signals).all()
    np.testing.assert_array_equal(pred[:-3],old["pred"])
    np.testing.assert_array_equal(trace,old["trace"])
    np.testing.assert_array_equal(weights,old["weights"])
    np.testing.assert_array_equal(signals[:,:len(prior.SIGNALS)],old["signals"])
    f = dict(zip(prior.SIGNALS,old["signals"].T,strict=True))
    post = trace[:,4]==0
    src,base = old["pred"][[0,8]].astype(float).clip(0,1)
    active = (np.arange(len(trace))>=3)&(f["clock"]<1)
    factor = np.where(post,1.,np.clip(50*f["drop"]-1,0,1))
    e = f["positive_evidence"]
    # Reconstruct the exponential average over contiguous evidence runs only.
    reset = np.zeros_like(e)
    start = 0
    for i,v in enumerate(e):
        if v==0:
            start = i+1
        else:
            reset[i] = np.dot(e[start:i+1],.5**np.arange(i-start+1,0,-1))
    expected = np.column_stack([factor,reset,factor*f["lower_weight"],factor*reset])
    actual = signals[:,-4:]
    np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=0)
    coeff = np.where(base>src,expected[:,1:].T[:,:,None],f["raise_weight"][:,None])
    ref = np.where(active[:,None],base+coeff*(src-base),old["pred"][-1])
    np.testing.assert_allclose(pred[-3:],ref,rtol=0,atol=3e-7)
    np.testing.assert_array_equal(pred[-3:,~active],np.broadcast_to(pred[-4,~active],pred[-3:,~active].shape))
    assert np.all(pred[-3:]>=pred[-4]-2e-7)
    assert np.all(pred[-3:]<=pred[METHODS.index("raise_only")]+2e-7)
    return np.abs(pred[-3:]-ref).max(),np.abs(actual-expected).max()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=int,choices=(1,2),required=True)
    torch.set_num_threads(4)
    prior.prior.replayer.replay(parser.parse_args().source,V61Adapter,CACHE,prior.CACHE,METHODS,SIGNALS,audit)
