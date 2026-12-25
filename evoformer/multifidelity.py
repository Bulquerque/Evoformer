"""Successive-halving evaluation: cheaper screening before full-data training.

Holdout remains fixed; only candidates promoted from each rung receive more
training rows. Refits from scratch (no unsafe reuse of fitted weights).
"""
from dataclasses import dataclass
import time
import numpy as np
from sklearn.metrics import mean_squared_error
from .budget import _make_model, _key, BudgetOutcome
from .validation import ValidationSpec, holdout_indices, split_digest
from .runtime import derive_seed
from .graph import GraphSpec
from .specs import Base


@dataclass(frozen=True)
class FidelityConfig:
    fractions: tuple[float, ...] = (.35, .70, 1.)
    reduction: int = 2
    validation: ValidationSpec = ValidationSpec()
    random_state: int = 42

    def __post_init__(self):
        if self.reduction < 2 or len(self.fractions) < 2 or self.fractions[-1] != 1.:
            raise ValueError("Require >=2 stages ending at 100% and reduction>=2")
        if any(x <= 0 or x > 1 for x in self.fractions) or list(self.fractions)!=sorted(set(self.fractions)):
            raise ValueError("Fractions must be increasing, distinct, in (0,1]")


def _subset(train_idx, fraction, seed, mode, groups=None):
    k=max(12,int(np.ceil(len(train_idx)*fraction)))
    if len(train_idx)<=k:
        return train_idx
    if mode=='time':
        return train_idx[-k:]
    rng=np.random.default_rng(seed)
    if mode=='group':
        unique=np.unique(groups[train_idx])
        rng.shuffle(unique)
        chosen=[]
        for group in unique:
            chosen.extend(train_idx[groups[train_idx]==group].tolist())
            if len(chosen)>=k:
                break
        return np.sort(np.asarray(chosen,int))
    return np.sort(rng.choice(train_idx,size=k,replace=False))


def successive_halving(X,y,*,candidates,config:FidelityConfig,groups=None):
    X,y=np.asarray(X,float),np.asarray(y,float)
    if X.ndim!=2 or y.shape!=(len(X),) or len(X)<40 or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Expected >=40 finite rows")
    if config.validation.mode=='time' and any(not isinstance(s,Base) for s in candidates):
        raise ValueError("Time safe halving currently supports leaf bases only")
    candidates=tuple(candidates)
    if not candidates or len({_key(s) for s in candidates})!=len(candidates):
        raise ValueError("Need unique candidate pool")
    groups=None if groups is None else np.asarray(groups)
    tr,va=holdout_indices(len(y),config.validation,groups)
    var=max(float(np.var(y[va])),1e-10)
    active=list(range(len(candidates)))
    history=[]
    t0=time.perf_counter()
    for rung, fraction in enumerate(config.fractions):
        idx=_subset(tr,fraction,derive_seed(config.random_state,'fidelity',rung),
                    config.validation.mode,groups)
        results=[]
        for candidate_idx in active:
            start=time.perf_counter()
            try:
                s=candidates[candidate_idx]
                model=_make_model(s,derive_seed(config.random_state,'fidelity-model',_key(s)))
                model.fit(X[idx],y[idx],**({'groups':groups[idx]} if groups is not None else {}))
                loss=float(mean_squared_error(y[va],model.predict(X[va]))/var)
                if not np.isfinite(loss):
                    raise ValueError("Nonfinite loss")
                error=None
            except (ValueError,RuntimeError,ArithmeticError,ImportError,OverflowError) as exc:
                loss,error=float('inf'),str(exc)
            results.append((loss,candidate_idx))
            history.append({'rung':rung,'fraction':fraction,'n_train':len(idx),
                            'index':candidate_idx,'loss':loss,
                            'fit_seconds':time.perf_counter()-start,'error':error})
        results.sort(key=lambda z:(z[0],z[1]))
        if rung < len(config.fractions)-1:
            active=[j for _,j in results[:max(1,int(np.ceil(len(results)/config.reduction)))]]
        else:
            active=[j for _,j in results if np.isfinite(_)]
    if not active:
        raise RuntimeError("No successful full-fidelity finalist")
    selected=next(candidates[j] for _,j in sorted((r['loss'],r['index']) for r in history if r['rung']==len(config.fractions)-1 and np.isfinite(r['loss'])))
    model=_make_model(selected,derive_seed(config.random_state,'fidelity-final',_key(selected)))
    model.fit(X,y,**({'groups':groups} if groups is not None else {}))
    return {'model':model,'selected':selected, 'history':history,'duration_seconds':time.perf_counter()-t0,
            'split_sha256':split_digest(tr,va),'n_full_fidelity':len(active)}
