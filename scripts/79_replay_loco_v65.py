"""Raw source-only replay and independent v6.5 verification."""
import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

prior = import_module("75_replay_loco_v64")
fit = prior.fit
from src.methods.ta_ssa_v65 import V65Adapter, METHODS, SIGNALS

CACHE = Path("data/processed/loco_v65")
OUT = fit.OUT/"v65"


def audit(old,pred,weights,trace,signals):
    assert old["methods"].tolist()==list(prior.METHODS) and old["inputs"].tolist()==list(prior.SIGNALS)
    assert pred.shape==(len(METHODS),len(trace),16) and np.isfinite(pred).all()
    assert signals.shape==(len(trace),len(SIGNALS)) and np.isfinite(signals).all()
    np.testing.assert_array_equal(pred[:-4],old["pred"])
    np.testing.assert_array_equal(trace,old["trace"])
    np.testing.assert_array_equal(weights,old["weights"])
    np.testing.assert_array_equal(signals[:,:len(prior.SIGNALS)],old["signals"])
    f = dict(zip(prior.SIGNALS,old["signals"].T,strict=True))
    p = old["pred"].astype(float)
    base = p[prior.METHODS.index("v62")]
    src = p[0].clip(0,1)
    gap = (base.clip(0,1)-src).mean(axis=1)
    c = f["clock"]
    stopped = trace[:,4]==0
    np.testing.assert_array_equal(stopped,c>0)
    eligible = np.flatnonzero((np.arange(len(c))>=3)&~stopped&(f["drop"]<=.02))
    n = np.searchsorted(eligible,np.arange(len(c)))
    baseline = np.array([np.median(gap[eligible[max(0,j-9):j]]) if j>=3 else 0.
                         for j in n]).clip(min=0)
    t = np.arange(1,len(c)+1)
    active = (t>3)&~stopped
    last = np.r_[0,eligible+1][n]
    age = np.where(active&(last>0),t-last,0)
    # Each observation contributes with one half-life per subsequent quiet file.
    strength = np.where(active,np.clip(.5*f["mean_z"]-.5,0,1),0)
    quiet = np.cumsum(strength==0)
    dose = np.zeros_like(c)
    for i in np.flatnonzero(active):
        dose[i] = strength[:i+1] @ np.exp2(quiet[:i+1]-quiet[i])
    a,v = age/(age+9),dose/(dose+3)
    trusts = np.column_stack([1-a,1-v,1-a*v])
    scale = .5*np.clip(5*src.mean(axis=1)-3,0,1)*np.clip(50*f["drop"]-1,0,1)
    coeff = (scale*active)[:,None]*np.clip(10*(gap[:,None]-baseline[:,None]*trusts),0,1)
    expected = np.column_stack([last,age,dose,a,v,trusts[:,-1],baseline*trusts[:,-1],coeff])
    actual = signals[:,-10:]
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-10)
    v63 = p[prior.METHODS.index("v63")]
    before = base-coeff.T[:,:,None]*np.maximum(0,base-src)
    paths = np.where(active[:,None],before,p[-1])
    refs = np.stack([paths[0],paths[1],np.where(active[:,None],before[2],v63),paths[2]])
    np.testing.assert_allclose(pred[-4:],refs,rtol=0,atol=3e-7)
    for path in pred[[-4,-3,-1]]:
        np.testing.assert_array_equal(path[~active],p[-1,~active])
    np.testing.assert_array_equal(pred[-2,~active],v63[~active])
    np.testing.assert_array_equal(pred[-2,active],pred[-1,active])
    assert np.all(pred[-4:]<=p[-1]+1e-7) and np.all(pred[-4:]>=v63-1e-7)
    assert np.all(pred[-4:-2]<=pred[-1]+1e-7)
    return np.abs(pred[-4:]-refs).max(),np.abs(actual-expected).max()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=int,choices=(1,2),required=True)
    torch.set_num_threads(4)
    import_module("36_replay_loco_v5").replay(parser.parse_args().source,V65Adapter,CACHE,prior.CACHE,METHODS,SIGNALS,audit)
