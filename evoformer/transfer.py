"""Experimental cross-task topology prior; caller must enforce held-out tasks."""
from dataclasses import dataclass
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from .budget import _encode, _key


@dataclass(frozen=True)
class PriorExample:
    task_id: str
    spec: object
    n_samples: int
    n_features: int
    validation_nmse: float
    seconds_fit: float


class TransferPrior:
    """Predict candidate NMSE across source datasets using meta-features.

    Uses only source-task *internal validation* labels. Never train a prior on
    the target task (or a duplicate of it) before using it for cold start.
    """
    def __init__(self, alpha=20.):
        self.alpha=float(alpha)

    def fit(self, examples, *, excluded_task_ids=()):
        examples=list(examples)
        blocked=set(excluded_task_ids)
        if len(examples)<6 or len({e.task_id for e in examples})<2:
            raise ValueError("Need >=6 examples across >=2 source datasets")
        if any(e.task_id in blocked for e in examples):
            raise ValueError("Excluded/target task cannot appear in source meta-training")
        if any(e.n_samples<1 or e.n_features<1 or not np.isfinite(e.validation_nmse) or e.seconds_fit<0 for e in examples):
            raise ValueError("Invalid source metadata/targets")
        self.source_tasks_=frozenset(e.task_id for e in examples)
        z=np.vstack([_encode(e.spec,e.n_samples,e.n_features) for e in examples])
        self.model_=make_pipeline(StandardScaler(),Ridge(alpha=self.alpha)).fit(z,
                          np.asarray([e.validation_nmse for e in examples]))
        self.time_model_=make_pipeline(StandardScaler(),Ridge(alpha=self.alpha)).fit(z,
                          np.log1p([e.seconds_fit for e in examples]))
        return self

    def rank(self, candidates, *, target_task_id, n_samples, n_features, time_weight=0.):
        if target_task_id in self.source_tasks_:
            raise ValueError("Target task appeared in prior training: leakage")
        candidates=tuple(candidates)
        z=np.vstack([_encode(s,n_samples,n_features) for s in candidates])
        errors=self.model_.predict(z)
        times=np.maximum(0.,np.expm1(self.time_model_.predict(z)))
        return sorted([{'index':i,'spec_sha256':_key(candidates[i]),'predicted_nmse':float(errors[i]),
                        'predicted_fit_seconds':float(times[i])} for i in range(len(candidates))],
                      key=lambda r:r['predicted_nmse']+time_weight*r['predicted_fit_seconds'])
