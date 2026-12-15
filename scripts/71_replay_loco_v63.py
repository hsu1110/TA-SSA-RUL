"""Raw source-only replay and independent v6.3 verification."""
import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

prior = import_module("67_replay_loco_v62")
fit = prior.fit
from src.methods.ta_ssa_v63 import V63Adapter, METHODS, SIGNALS

CACHE = Path("data/processed/loco_v63")
OUT = fit.OUT/"v63"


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
    src,base = p[[0,-1]].clip(0,1)
    level = src.mean(axis=1)
    d = np.zeros_like(level)
    d[3:] = level[:3].mean()-np.convolve(level,np.ones(3)/3,"valid")[1:]
    gap = (base-src).mean(axis=1)
    risk = np.clip(5*level-3,0,1)*np.clip(50*d-1,0,1)*np.clip(10*gap,0,1)
    c = f["clock"]
    stopped = trace[:,4]==0
    assert np.array_equal(c>0, stopped)
    step = np.diff(c,prepend=0.)
    a = np.minimum(1.,np.cumsum(step+stopped*risk*(.5-step)))
    a[c==1] = 1.
    pre = np.where(stopped,0.,.5*risk)
    post = np.divide(a-c,1-c,out=np.zeros_like(c),where=c<1)
    expected = np.column_stack([gap,risk,a,pre,post])
    actual = signals[:,-5:]
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-10)
    assert np.all(np.diff(actual[:,2])>=-1e-12) and np.all(actual[:,2]>=c-1e-12)
    coeff = np.stack([pre,post,pre+post])[:,:,None]
    ref = (1-coeff)*p[-1]+coeff*np.minimum(p[-1],src)
    np.testing.assert_allclose(pred[-3:],ref,rtol=0,atol=3e-7)
    np.testing.assert_array_equal(pred[-3,stopped],p[-1,stopped])
    np.testing.assert_array_equal(pred[-2,~stopped],p[-1,~stopped])
    np.testing.assert_array_equal(pred[-1],np.where(stopped[:,None],pred[-2],pred[-3]))
    assert np.all(pred[-3:]<=p[-1]) and np.all(pred[-3:]>=np.minimum(p[-1],src)-1e-7)
    return np.abs(pred[-3:]-ref).max(),np.abs(actual-expected).max()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=int,choices=(1,2),required=True)
    torch.set_num_threads(4)
    import_module("36_replay_loco_v5").replay(parser.parse_args().source,V63Adapter,CACHE,prior.CACHE,METHODS,SIGNALS,audit)
