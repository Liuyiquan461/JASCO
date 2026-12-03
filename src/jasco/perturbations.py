"""Label-free, mean-preserving JEV score diagnostics on PPE."""
import numpy as np

def mean_match(raw, target):
    lo, hi = -2., 2.
    for _ in range(70):
        b = (lo+hi)/2
        if np.clip(raw+b,.5,1).mean() < target: lo=b
        else: hi=b
    b = (lo+hi)/2
    q = np.clip(raw+b,.5,1)
    np.testing.assert_allclose(q.mean(),target,rtol=0,atol=2e-15)
    return q,b


def transform(q, valid, variant, ds):
    if variant not in ('spread', 'noise'):
        raise ValueError(variant)
    x = q[valid]
    mu = x.mean()
    eps = None
    if variant == 'spread':
        raw = mu + 2.*(x-mu)
    else:
        rng = np.random.default_rng(2026110701)
        eps = rng.normal(0,.1,len(x))
        eps -= eps.mean()
        raw = x+eps
    changed,b = mean_match(raw,mu)
    result = q.copy();result[valid]=changed
    return result,dict(mean=mu,offset_after_clipping=b,
                       noise_mean_before_clipping=float(eps.mean()) if eps is not None else None,
                       noise_sd_before_clipping=float(eps.std()) if eps is not None else None)
