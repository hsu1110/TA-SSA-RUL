"""Source conditions only. Verify the v5.1 outputs against previous v5 traces."""
import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

prior = import_module("36_replay_loco_v5")
fit, run = prior.fit, prior.run
from src.methods.ta_ssa_v51 import V51Adapter, METHODS, SIGNALS

CACHE = Path("data/processed/loco_v51")
OUT = fit.OUT/"v51"


def audit(old, pred, weights, trace, signals):
    assert old["methods"].tolist() == list(prior.METHODS)
    assert old["inputs"].tolist() == list(prior.SIGNALS)
    assert pred.shape == (len(METHODS), len(trace), 16)
    assert np.isfinite(pred).all() and np.isfinite(signals).all()
    prev = old["pred"]
    np.testing.assert_array_equal(pred[:6],prev[[0,1,2,3,4,-1]])
    np.testing.assert_array_equal(trace,old["trace"])
    np.testing.assert_array_equal(weights,old["weights"])
    np.testing.assert_array_equal(signals[:,:6],old["signals"])
    mu = trace[2,1]
    scale = (trace[2,2]-mu)/4.5
    z = np.zeros(len(trace))
    z[3:] = (old["trace"][3:,0]-mu)/scale
    mean = np.convolve(z,np.ones(3)/3,mode="full")[:len(z)]
    stopped = old["trace"][:,4]==0
    assert not stopped[:3].any() and stopped.any() and np.array_equal(stopped,np.maximum.accumulate(stopped))
    s = prev[0].astype(float).clip(0,1).mean(axis=1)
    r = old["signals"][:,2]
    d = np.where(stopped,r,s*np.clip((mean-1)/2,0,1))
    joint = np.maximum(r,d)
    expected = np.column_stack((z,mean,d,joint))
    np.testing.assert_allclose(signals[:,6:],expected,atol=1e-10,rtol=1e-10)
    refs = []
    for strength in (np.zeros_like(r),d,joint):
        a,b = prev[1].astype(float),prev[0].astype(float)
        effective = strength[:,None]*(a>b)
        refs.append(np.where(stopped[:,None],prev[-1],(1-effective)*a+effective*b))
    np.testing.assert_allclose(pred[6:],refs,atol=3e-7,rtol=0)
    np.testing.assert_array_equal(pred[6:,stopped],np.repeat(prev[-1:,stopped],3,axis=0))
    return np.abs(pred[6:]-refs).max(), np.abs(signals[:,8:]-expected[:,2:]).max()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=int, choices=(1, 2), required=True)
    torch.set_num_threads(4)
    prior.replay(parser.parse_args().source, V51Adapter, CACHE, prior.CACHE, METHODS, SIGNALS, audit)
