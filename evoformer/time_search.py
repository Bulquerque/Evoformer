"""Deadline-aware, isolated, paired topology search with optional surrogate.

Every architecture is evaluated in a fresh process with a per-evaluation time
and sampled native RSS cap. The search clock includes model/worker startup and
surrogate overhead; final refit is intentionally OUTSIDE the search deadline.
External test labels never enter this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import time
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .budget import _encode, _key


def _program_key(s):
    return s.fingerprint() if isinstance(s, TrainableGraph) else _key(s)

from .graph import GraphSpec, estimated_graph_fits
from .policies import TrainableGraph
from .specs import Base, Wrap, estimated_fits
from .validation import ValidationSpec, holdout_indices, split_digest
from .isolation import ResourceLimits, evaluate_isolated
from .runtime import derive_seed
from .pareto import pareto_indices


@dataclass(frozen=True)
class TimeSearchConfig:
    wall_seconds: float = 20.
    candidate_seconds: float = 8.
    rss_mib: float = 512.
    start_method: str = "spawn"
    max_evaluations: int = 15
    warmup: int = 5
    min_launch_seconds: float = 0.7
    surrogate_every: int = 2
    quality_ratio: float = .95
    random_state: int = 42
    validation: ValidationSpec = ValidationSpec()
    max_estimated_fits: int = 80
    exploration: float = .15
    cost_weight: float = .05

    def __post_init__(self):
        if self.wall_seconds <= 0 or self.candidate_seconds <= 0 or self.rss_mib < 32:
            raise ValueError('Invalid resource caps')
        ResourceLimits(seconds=self.candidate_seconds,rss_mib=self.rss_mib,start_method=self.start_method)
        if not 2 <= self.warmup < self.max_evaluations or self.surrogate_every < 1:
            raise ValueError('Invalid evaluation/warmup configuration')
        if not 0 < self.quality_ratio < 1 or self.min_launch_seconds <= 0 or self.candidate_seconds < self.min_launch_seconds:
            raise ValueError('Invalid surrogate/launch configuration')
        if self.max_estimated_fits < 1 or self.exploration < 0 or self.cost_weight < 0:
            raise ValueError('Invalid complexity/exploration constraints')


@dataclass
class TimeSearchOutcome:
    arm: str
    selected_spec: object | None
    history: list[dict]
    frontier: list[dict]
    duration_seconds: float
    surrogate_seconds: float
    split_sha256: str
    quality_mae_ratio: float | None

    def report(self):
        return {'arm':self.arm, 'selected':None if self.selected_spec is None else self.selected_spec.to_dict(),
                'history':self.history, 'frontier':self.frontier,
                'duration_seconds':self.duration_seconds,'surrogate_seconds':self.surrogate_seconds,
                'split_sha256':self.split_sha256, 'surrogate_quality_mae_ratio':self.quality_mae_ratio,
                'resource_note':'RSS sampled every 15ms; wall budget excludes external test/refit. No test leakage.'}


def search_time_budget(X,y,*,candidates,config:TimeSearchConfig,arm:Literal['random','surrogate','adaptive']='adaptive',
                       task:Literal['regression','classification']='regression',groups=None):
    """Run search under a wall deadline. To compare arms, freeze candidates/splits/seeds."""
    if arm not in ('random','surrogate','adaptive') or task not in ('regression','classification'):
        raise ValueError('Invalid arm or task')
    X, y = np.asarray(X,float),np.asarray(y)
    if X.ndim != 2 or len(X) != len(y) or len(X) < 40 or not np.isfinite(X).all():
        raise ValueError('Expected >=40 finite aligned samples')
    if task=='regression' and not np.isfinite(np.asarray(y,float)).all():
        raise ValueError('Nonfinite regression target')
    pool=tuple(candidates)
    if len(pool)<config.max_evaluations or len({_program_key(s) for s in pool})!=len(pool):
        raise ValueError('Unique frozen pool must cover max_evaluations')
    if not all(isinstance(s,(Base,Wrap,GraphSpec,TrainableGraph)) for s in pool):
        raise TypeError('Invalid candidate')
    if task=='classification' and any(not isinstance(s,(Base,Wrap)) for s in pool):
        raise ValueError('Classification requires Base/Wrap candidates')
    if config.validation.mode=='time' and any(not isinstance(s,Base) and not (isinstance(s,TrainableGraph) and s.training=='joint') for s in pool):
        raise ValueError('Temporal evaluation forbids nested random OOF wrappers/graphs')
    if config.validation.mode=='group' and any(isinstance(s,Wrap) for s in pool):
        raise ValueError('Group evaluation forbids tree wrappers with ungrouped inner OOF; use bases or group-aware GraphModel')
    tr,va=holdout_indices(len(y),config.validation,groups)
    train_groups=None if groups is None else np.asarray(groups)[tr]
    feature=np.vstack([np.r_[_encode(s.graph if isinstance(s,TrainableGraph) else s,len(tr),X.shape[1]),
             1. if isinstance(s,TrainableGraph) and s.training=='joint' else 0.,
             np.log1p(s.epochs) if isinstance(s,TrainableGraph) and s.training=='joint' else 0.,
             s.lr if isinstance(s,TrainableGraph) and s.training=='joint' else 0.] for s in pool])
    rng=np.random.default_rng(derive_seed(config.random_state,'time-search-order'))
    ordering=list(map(int,rng.permutation(len(pool))))
    records=[]
    seen=set()
    quality=None
    surrogate=None
    cost_surrogate=None
    surrogate_seconds=0.
    tic=time.perf_counter()
    deadline=tic+config.wall_seconds
    while len(records)<config.max_evaluations:
        remaining_time=deadline-time.perf_counter()
        if remaining_time<config.min_launch_seconds:
            break
        available=[i for i in ordering if i not in seen]
        if not available:
            break
        chosen=available[0]
        decision='random'
        successful=[r for r in records if r['status']=='ok']
        step=len(records)
        if arm!='random' and step>=config.warmup and len(successful)>=6:
            if surrogate is None or (step-config.warmup)%config.surrogate_every==0:
                started=time.perf_counter()
                idx=np.array([r['index'] for r in successful],int)
                zx=feature[idx]
                losses=np.asarray([r['loss'] for r in successful],float)
                surrogate=make_pipeline(StandardScaler(),Ridge(alpha=12.)).fit(zx,losses)
                cost_surrogate=make_pipeline(StandardScaler(),Ridge(alpha=18.)).fit(zx,
                             np.log1p([r['elapsed_seconds'] for r in successful]))
                with __import__('warnings').catch_warnings():
                    __import__('warnings').simplefilter('ignore')
                    preds=cross_val_predict(make_pipeline(StandardScaler(),Ridge(alpha=12.)),
                                            zx, losses, cv=LeaveOneOut())
                baseline=(losses.sum()-losses)/(len(losses)-1)
                quality=float(np.mean(np.abs(preds-losses))/max(np.mean(np.abs(losses-baseline)),1e-8))
                surrogate_seconds+=time.perf_counter()-started
            expected_fits=max(0,min(config.max_evaluations-step,
                                    int(max(0, deadline-time.perf_counter())/max(1e-6,np.median([r['elapsed_seconds'] for r in successful])))))
            amortized=(expected_fits*np.median([r['elapsed_seconds'] for r in successful]) >
                       3*surrogate_seconds)
            qualified=bool(quality is not None and quality<config.quality_ratio and amortized)
            if surrogate is not None and (arm=='surrogate' or qualified):
                started=time.perf_counter()
                cand=np.asarray(available,int)
                mu=surrogate.predict(feature[cand])
                estimated=np.maximum(0,np.expm1(cost_surrogate.predict(feature[cand])))
                z=StandardScaler().fit_transform(feature)
                observed=np.asarray([r['index'] for r in successful],int)
                dist=np.linalg.norm(z[cand,None,:]-z[None,observed,:],axis=2).min(axis=1)
                uncertainty=dist/(1+dist)*float(np.std([r['loss'] for r in successful]))
                cost_unit=max(float(np.median([r['elapsed_seconds'] for r in successful])),1e-6)
                acquisition=(mu-config.exploration*uncertainty+
                             config.cost_weight*estimated/cost_unit)
                chosen=int(cand[np.argmin(acquisition)])
                decision='surrogate'
                surrogate_seconds+=time.perf_counter()-started
            elif arm=='adaptive':
                decision='adaptive_fallback'
        seen.add(chosen)
        spec=pool[chosen]
        count=(1 if isinstance(spec,TrainableGraph) and spec.training=='joint' else
               estimated_graph_fits(spec.graph,2) if isinstance(spec,TrainableGraph) else
               estimated_graph_fits(spec,2) if isinstance(spec,GraphSpec) else estimated_fits(spec))
        base={'step':step,'index':chosen,'fingerprint':_program_key(spec),'decision':decision,
              'estimated_fit_operations':count}
        if count > config.max_estimated_fits:
            record={**base,'status':'skipped','loss':None,'elapsed_seconds':0.,
                    'peak_rss_mib':0.,'error':'Static fit budget exceeded'}
        else:
            allowed=min(config.candidate_seconds,max(0.,deadline-time.perf_counter()))
            if allowed < config.min_launch_seconds:
                break
            trial=evaluate_isolated(spec,X[tr],y[tr],X[va],y[va],task=task,
                  seed=derive_seed(config.random_state,'candidate',_program_key(spec)),n_folds=2,
                  groups=train_groups,limits=ResourceLimits(seconds=allowed,rss_mib=config.rss_mib,start_method=config.start_method))
            loss=(trial.metrics.get('rmse') if task=='regression'
                  else trial.metrics.get('log_loss'))
            record={**base,'status':trial.status,'loss':loss,
                    'metrics':trial.metrics,'elapsed_seconds':trial.elapsed_seconds,
                    'peak_rss_mib':trial.peak_rss_mib,'error':trial.error}
        records.append(record)
    valid=[r for r in records if r['status']=='ok' and r['loss'] is not None]
    if not valid:
        selected=None
        front=[]
    else:
        idx=pareto_indices(valid,keys=('loss','elapsed_seconds','peak_rss_mib'))
        front=[valid[i] for i in idx]
        best=min(valid,key=lambda r:(r['loss'],r['elapsed_seconds'],r['index']))
        selected=pool[best['index']]
    return TimeSearchOutcome(arm,selected,records,front,
                             time.perf_counter()-tic,surrogate_seconds,
                             split_digest(tr,va),quality)


__all__ = ['TimeSearchConfig','TimeSearchOutcome','search_time_budget']
