"""Paired validation gain per CPU second for a complete graph edit."""
import numpy as np


def marginal_credit(y, parent, child, *, scale, seconds, penalty=1., floor=.005):
    """Return an operator reward, with a conservative one-SE discount.

    These observations are shared across proposals, so this is a heuristic
    score and not a statistical test. The floor stabilizes cache hits.
    """
    y,p,c = (np.asarray(a,dtype=float) for a in (y,parent,child))
    if (y.ndim!=1 or y.size<2 or p.shape!=y.shape or c.shape!=y.shape or
            not all(np.isfinite(a).all() for a in (y,p,c)) or
            not np.isfinite([scale,seconds,penalty,floor]).all() or
            scale<=0 or seconds<0 or penalty<0 or floor<=0):
        raise ValueError("Invalid paired data or cost")
    delta=c-p
    g=2*(y-p)*delta-delta**2
    mean=float(g.mean())
    se=float(g.std(ddof=1)/np.sqrt(len(g)))
    discounted=(mean-penalty*se)/(scale*scale)
    rate=discounted/max(seconds,floor)
    return dict(gain=mean,se=se,discounted=discounted,rate=rate,
                reward=float(np.tanh(max(0.,rate))))
