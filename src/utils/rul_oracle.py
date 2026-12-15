"""Offline diagnostics only. These bounds use labels and must never drive adaptation."""
import numpy as np


def project(y, left, right):
    """Optimal per-window output of a convex combination, clipped to the RUL range."""
    a,b = np.clip(np.stack([left,right]),0.,1.)
    return np.clip(y,np.minimum(a,b),np.maximum(a,b))


def best_file_mix(source, retained, truth):
    """Minimize per-file SSE after clipping raw mixtures, exactly between breakpoints."""
    s,r = (np.asarray(x,dtype=np.float64) for x in (source,retained))
    y = np.asarray(truth,dtype=np.float64)
    if s.ndim!=2 or r.shape!=s.shape or y.shape!=(len(s),) or not s.size:
        raise ValueError("Expected two equally sized matrices and one label per file")
    if not (np.isfinite(s).all() and np.isfinite(r).all() and ((y>=0)&(y<=1)).all()):
        raise ValueError("Expected finite inputs and labels in [0,1]")
    delta = r-s
    roots = [np.divide(k-s,delta,out=np.zeros_like(s),where=delta!=0) for k in (0.,1.)]
    cuts = np.sort(np.column_stack([np.zeros(len(s)),*roots,np.ones(len(s))]).clip(0,1),axis=1)
    lo,hi = cuts[:,:-1],cuts[:,1:]
    mid = s[:,None,:]+((lo+hi)/2)[:,:,None]*delta[:,None,:]
    live = (mid>0)&(mid<1)
    denom = (live*(delta**2)[:,None,:]).sum(axis=2)
    numer = (live*((y[:,None]-s)*delta)[:,None,:]).sum(axis=2)
    optimum = np.divide(numer,denom,out=lo.copy(),where=denom>0)
    weights = np.column_stack([cuts,np.clip(optimum,lo,hi)])
    predictions = np.clip(s[:,None,:]+weights[:,:,None]*delta[:,None,:],0,1)
    loss = ((predictions-y[:,None,None])**2).sum(axis=2)
    idx = np.arange(len(s)),loss.argmin(axis=1)
    return predictions[idx],weights[idx]


def split_cost(source, candidate):
    """Shared, added and removed nonnegative costs, before aggregation."""
    shared = np.minimum(source,candidate)
    return shared,candidate-shared,source-shared


def rmse_contribution(error, reference):
    """Additive shares of a paired RMSE delta on one stream and phase."""
    scale = np.sqrt(np.mean(error**2))+np.sqrt(np.mean(reference**2))
    if scale==0:
        return np.zeros_like(error)
    return (error**2-reference**2)/(scale*error.size)
