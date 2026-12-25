"""Cross-fitted conditional residual probe for choosing local graph mutation sites.

This is a SCREENING heuristic, *not* an unbiased marginal effect estimator.
The held-out diagnostic partition must be disjoint from the partition used to
fit the champion and from the validation partition used to accept mutations.
The probe never sees the external test set.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def _features(value: np.ndarray, output: np.ndarray) -> np.ndarray:
    """Low-dimensional, node-specific information beyond current output.

    No y-derived features. This captures positive/negative residual correction,
    nonlinear calibration, and component mismatch; no model is refit here.
    """
    d = value - output
    return np.column_stack((value, value * value, d, d * d))


def conditional_marginal_sites(values: dict[str, np.ndarray], y: np.ndarray, *,
                               output_id: str, random_state: int = 0,
                               n_folds: int = 2,
                               ridge_alpha: float = 3.0,
                               stability_penalty: float = .35) -> dict[str, float]:
    """Score incremental predictive signal about a champion's held-out error.

    For each scalar node, fit a tiny Ridge correction r=y-f_current on one
    fraction of the diagnostic holdout and evaluate it on a separate fraction;
    repeat across folds. The score is the lower-confidence estimated fraction
    of squared residual explained. It never selects a final architecture.

    Important: this is NOT an unbiased estimate of the *effect of insertion*
    because the full graph will be retrained and ancestors can change.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    if output_id not in values or len(y) < max(16, 5 * n_folds):
        raise ValueError('Need output predictions and sufficient diagnostic rows')
    if n_folds < 2 or n_folds > len(y) // 5 or ridge_alpha <= 0 or stability_penalty < 0:
        raise ValueError('Invalid cross-fitting configuration')
    output = np.asarray(values[output_id], dtype=float).reshape(-1)
    if output.shape != y.shape or not np.isfinite(output).all() or not np.isfinite(y).all():
        raise ValueError('Invalid output or labels')
    residual = y - output
    splits = tuple(KFold(n_splits=n_folds,shuffle=True,random_state=random_state).split(y))
    scores={}
    for key, arr in values.items():
        v = np.asarray(arr, dtype=float)
        if v.ndim != 1 or v.shape != y.shape or not np.isfinite(v).all():
            continue
        z = _features(v,output)
        improvements=[]
        for fit, check in splits:
            ridge=make_pipeline(StandardScaler(), Ridge(alpha=ridge_alpha))
            ridge.fit(z[fit],residual[fit])
            correction=ridge.predict(z[check])
            base=float(np.mean(residual[check]**2))
            improved=float(np.mean((residual[check]-correction)**2))
            improvements.append((base-improved)/max(base,1e-10))
        # Penalise instability: isolated lucky fold must not dominate selection.
        lower=float(np.mean(improvements)-stability_penalty*np.std(improvements))
        scores[key] = max(0., min(1., lower))
    return scores
