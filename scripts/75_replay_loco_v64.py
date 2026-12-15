"""Raw source-only replay and independent v6.4 verification."""
import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

prior = import_module("71_replay_loco_v63")
fit = prior.fit
from src.methods.ta_ssa_v64 import V64Adapter, METHODS, SIGNALS

CACHE = Path("data/processed/loco_v64")
OUT = fit.OUT/"v64"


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
    excess = np.maximum(0,gap-baseline)
    scale = np.clip(5*src.mean(axis=1)-3,0,1)*np.clip(50*f["drop"]-1,0,1)
    pre = np.where(stopped,0.,.5*scale*np.clip(10*excess,0,1))
    # Reconstruct in lead coordinates instead of the adapter's absolute progress.
    lead = np.zeros_like(c)
    for i in np.flatnonzero(stopped):
        step = c[i]-c[i-1]
        risk = f["risk63"][i]
        prev = lead[i-1]
        extra = prev+risk*(.5-step) if risk>0 else max(prev-step,prev/2)
        lead[i] = min(extra,1-c[i])
    post = np.divide(lead,1-c,out=np.zeros_like(c),where=c<1)
    expected = np.column_stack([np.minimum(n,9),baseline,excess,pre,c+lead,lead,post])
    actual = signals[:,-7:]
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-10)
    assert np.all(np.diff(actual[:,4])>=0) and np.all(actual[:,5]>=0)
    assert np.all(actual[:,4]<=f["clock63"]+1e-12)
    ref = base-(pre+post)[:,None]*np.maximum(0,base-src)
    refs = np.stack([np.where(stopped[:,None],p[-1],ref),
                     np.where(stopped[:,None],ref,p[-1]),ref])
    np.testing.assert_allclose(pred[-3:],refs,rtol=0,atol=3e-7)
    np.testing.assert_array_equal(pred[-3,stopped],p[-1,stopped])
    np.testing.assert_array_equal(pred[-2,~stopped],p[-1,~stopped])
    np.testing.assert_array_equal(pred[-1],np.where(stopped[:,None],pred[-2],pred[-3]))
    assert np.all(pred[-3:]<=base) and np.all(pred[-3:]>=p[-1]-1e-7)
    return np.abs(pred[-3:]-refs).max(),np.abs(actual-expected).max()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=int,choices=(1,2),required=True)
    torch.set_num_threads(4)
    import_module("36_replay_loco_v5").replay(parser.parse_args().source,V64Adapter,CACHE,prior.CACHE,METHODS,SIGNALS,audit)
