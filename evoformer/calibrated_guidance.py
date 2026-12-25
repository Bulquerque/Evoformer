"""Permutation-calibrated residual guidance for Evoformer research.

This is an *exploratory search heuristic*, not a confirmatory p-value:
models are selected adaptively on reusable holdouts, and residuals need not be
exchangeable under heteroscedasticity or dependence. It does not inspect test y.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

_METRICS = ('linear', 'nonlinear', 'partition')

@dataclass(frozen=True)
class GuidanceResult:
    strength: float
    raw: dict
    permutation_tail: dict
    bonferroni_min: float
    diagnostic_rows: int
    permutations: int

    def as_dict(self):
        return dict(strength=self.strength, raw=self.raw,
                    permutation_tail=self.permutation_tail,
                    bonferroni_min=self.bonferroni_min,
                    diagnostic_rows=self.diagnostic_rows,
                    permutations=self.permutations)


def calibrated_residual_guidance(X, residual, *, seed: int,
                                 permutations: int=63, alpha: float=.15):
    """Calibrate maxima of three diagnostic families against a permutation null.

    The global 3-family Bonferroni adjustment is conservative under the
    exchangeable null. Do not interpret these probabilities as hypothesis-test
    p-values after adaptive reuse of the same diagnostic split.
    """
    from .growth import residual_diagnostics
    if isinstance(permutations, bool) or not isinstance(permutations, int) or permutations < 19 or permutations > 4095:
        raise ValueError('permutations must be an integer in [19,4095]')
    if not 0 < float(alpha) < 1 or not np.isfinite(alpha):
        raise ValueError('alpha must be in (0,1)')
    X=np.asarray(X,float)
    r=np.asarray(residual,float).reshape(-1)
    if X.ndim != 2 or X.shape[1] < 1:
        raise ValueError('Diagnostic X must be a 2D array with at least one feature')
    raw=residual_diagnostics(X,r)
    n,p=X.shape
    z=(X-X.mean(0))/np.maximum(X.std(0),1e-10)
    rz=(r-r.mean())/max(float(r.std()),1e-10)
    q=z*z
    q=(q-q.mean(0))/np.maximum(q.std(0),1e-9)
    masks=(z<=np.median(z,axis=0)).astype(float)
    c=masks.sum(0)
    # A tied median can leave one side empty. Match residual_diagnostics
    # exactly: an undefined contrast contributes zero to every permutation.
    valid = (c > 0) & (c < n)
    offsets = np.zeros((p, n))
    counts = c[valid, None]
    left = masks[:, valid].T
    offsets[valid] = left / counts - (1 - left) / (n - counts)
    rng=np.random.default_rng(int(seed))
    order=np.argsort(rng.random((permutations,n)),axis=1)
    perm=rz[order].T
    perm_scores={
      'linear':np.max(np.abs(z.T@perm/n),axis=0),
      'nonlinear':np.max(np.abs(q.T@perm/n),axis=0),
      'partition':np.max(np.abs(offsets@perm),axis=0),
    }
    tails={name:float((1+int(np.sum(perm_scores[name]>=raw[name]-1e-12))) /(permutations+1))
           for name in _METRICS}
    adjusted=min(1.,3*min(tails.values()))
    strength=float(np.clip(1-adjusted/alpha,0,1))
    return GuidanceResult(strength,raw,tails,float(adjusted),n,permutations)
