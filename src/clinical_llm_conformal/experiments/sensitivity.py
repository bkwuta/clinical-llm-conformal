"""Scalar energy statistic and permutation test extracted from EXP-B."""
import numpy as np

def energy(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    return max(0.,float(2*np.abs(x[:,None]-y).mean()-np.abs(x[:,None]-x).mean()-np.abs(y[:,None]-y).mean()))

def test(x,y,B,seed):
    z=np.r_[x,y]; n=len(x); rng=np.random.default_rng(seed); obs=energy(x,y)
    # Vectorized permutation batches; biased empirical energy statistic (not its square root).
    d=np.abs(z[:,None]-z); m=len(y); exceed=0
    for start in range(0,B,128):
        ix=np.argsort(rng.random((min(128,B-start),len(z))),axis=1)[:,:n]
        w=np.full((len(ix),len(z)),-1/m); np.put_along_axis(w,ix,1/n,axis=1)
        vals=-np.einsum('bi,ij,bj->b',w,d,w)
        exceed+=int(np.sum(vals>=obs-1e-12))
    return obs,(1+exceed)/(B+1)
