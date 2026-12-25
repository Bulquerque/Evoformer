"""Optional batch-only unlabeled covariate-shift safeguard for fixed strong-anchor selection.

This is an exploratory safeguard, not a formal distribution-free guarantee.
Do not apply it to single-row or temporally dependent batches without calibration.
"""
from __future__ import annotations
from dataclasses import dataclass
from scipy.stats import norm
import numpy as np
from .anchored_selection import GuardedOutcome,fit_guarded_evo
from .graph import GraphModel
from .morphogenesis import MorphogenesisConfig
from .runtime import derive_seed
from threadpoolctl import threadpool_limits

@dataclass
class ShiftSafetyOutcome:
    base: GuardedOutcome
    reference_mean: np.ndarray
    reference_var: np.ndarray
    reference_n: int
    fallback: object
    alpha: float=.05
    min_effect_size: float=.5

    def detect_batch_shift(self, X):
        X=np.asarray(X,float)
        if X.ndim!=2 or X.shape[1]!=len(self.reference_mean) or len(X)<20:
            raise ValueError('Batch shift tests require >=20 rows and original feature dimension')
        if not np.isfinite(X).all():raise ValueError('Nonfinite features')
        n=len(X);avg=X.mean(0);vv=X.var(0,ddof=1)
        den=np.sqrt(self.reference_var/self.reference_n+vv/n).clip(min=1e-10)
        z=np.abs(avg-self.reference_mean)/den
        difference=np.abs(avg-self.reference_mean)/np.sqrt(self.reference_var).clip(min=1e-10)
        cutoff=float(norm.isf(self.alpha/(2*len(z))))
        shifted=(z>cutoff)&(difference>self.min_effect_size)
        return {'shifted':bool(np.any(shifted)),'features_detected':np.flatnonzero(shifted).tolist(),
                'max_z':float(z.max()),'z_cutoff':cutoff,'max_standardized_difference':float(difference.max()),
                'batch_n':n,'alpha':self.alpha}

    def predict(self,X):
        """Ordinary prediction uses the learned gate; no unlabeled batch test."""
        return self.base.predict(X)

    def predict_batch_safely(self,X):
        """Transductive inference: switching depends on the whole unlabeled batch X."""
        status=self.detect_batch_shift(X)
        if status['shifted'] and self.base.selected!='Evoformer':
            pred=np.asarray(self.fallback.predict(np.asarray(X,float)),float).ravel()
            status['used']='Evoformer_fallback'
        else:
            pred=self.base.predict(X);status['used']=self.base.selected
        return pred,status


def fit_shift_safe_evo(X,y,*,config:MorphogenesisConfig,
                       alpha:float=.05,min_effect_size:float=.5,
                       policy:str='best_gate'):
    if not 0<alpha<1 or not 0<min_effect_size<10: raise ValueError('Invalid shift-safety parameters')
    X=np.asarray(X,float);y=np.asarray(y,float)
    base=fit_guarded_evo(X,y,config=config,policy=policy)
    if base.selected=='Evoformer':fallback=base.model
    else:
        # Refit same graph selected without gate labels on entire available training sample.
        fallback=GraphModel(base.outcome.selected_spec,
            random_state=derive_seed(config.growth.random_state,'morphogenesis-common'),
            n_folds=config.growth.n_folds)
        with threadpool_limits(limits=1):fallback.fit(X,y)
    return ShiftSafetyOutcome(base=base,reference_mean=X.mean(0),
        reference_var=np.var(X,axis=0,ddof=1).clip(min=1e-10),reference_n=len(X),
        fallback=fallback,alpha=alpha,min_effect_size=min_effect_size)
