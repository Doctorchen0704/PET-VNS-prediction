"""Independent QR calculations for the whole-brain sensitivity analysis."""

import numpy as np
import pandas as pd
from scipy.stats import t


def indexed(path):
    table=pd.read_csv(path).set_index("study_id")
    assert table.index.is_unique
    return table


def sd_within(values, y):
    return np.sqrt(sum(((v-v.mean(axis=0))**2).sum(axis=0) for v in (values[y==0],values[y==1]))/(len(y)-2))


def fit(design, values, y):
    design=np.asarray(design,float)
    values=np.asarray(values,float).reshape(len(y),-1)
    q,r=np.linalg.qr(design)
    left=np.linalg.solve(r,q.T)
    coefficient=left[1]@values
    residual=values-q@(q.T@values)
    se=np.linalg.norm((left[1]/(1-(q*q).sum(axis=1)))[:,None]*residual,axis=0)
    s=sd_within(values,y)
    half=t.ppf(.975,len(y)-design.shape[1])*se
    return np.array([coefficient,coefficient/s,(coefficient-half)/s,(coefficient+half)/s,coefficient/se]).T


def permutation_check(design, values, strata, draws=99999):
    # Under the reduced null, the fitted nuisance mean is in both column spaces.
    q,r=np.linalg.qr(design)
    q0=np.linalg.qr(np.delete(design,1,axis=1))[0]
    errors=values-q0@(q0.T@values)
    row=np.linalg.solve(r,q.T)[1]
    influence=row/(1-np.sum(q*q,axis=1))
    def statistic(z):
        resid=z-q@(q.T@z)
        return np.abs((row@z)/np.sqrt(np.sum((influence[:,None]*resid)**2,axis=-2)))
    observed=statistic(values)
    count=np.zeros(len(observed),int)
    rng=np.random.default_rng(415100)
    blocks=[np.flatnonzero(strata==g) for g in sorted(set(strata))]
    for start in range(0,draws,500):
        n=min(500,draws-start)
        idx=np.tile(np.arange(len(design)),(n,1))
        for group in blocks:
            idx[:,group]=rng.permuted(idx[:,group],axis=1)
        maximum=statistic(errors[idx]).max(axis=-1)
        count+=(maximum[:,None]>=observed).sum(axis=0)
    return (count+1)/(draws+1)
