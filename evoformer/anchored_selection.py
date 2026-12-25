"""Experimental disjoint-validation safeguard for Evoformer (IID regression only).

Strong RF/XGBoost models are *not* inserted into the mutating DAG grammar.
Only training rows are used by each candidate; an outer gate is kept disjoint
from both evolved-graph search and strong-anchor fitting. The selected model
is then refit on all caller-supplied training observations.
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.base import clone
from .graph import GraphModel
from .morphogenesis import MorphogenesisConfig, morphogenetic_search
from .runtime import derive_seed


def fixed_anchors(seed):
    from xgboost import XGBRegressor
    return {
        'RandomForest80': RandomForestRegressor(n_estimators=80,max_depth=7,
            min_samples_leaf=5,n_jobs=1,random_state=seed),
        'XGBoost80': XGBRegressor(n_estimators=80,max_depth=3,learning_rate=.08,
            n_jobs=1,random_state=seed,verbosity=0),
    }

@dataclass
class GuardedOutcome:
    model: object
    selected: str
    inner_graph_hash: str
    gate_scores: dict
    gate_counts: dict
    search_cpu_seconds: float
    total_cpu_seconds: float
    fit_rows: int
    gate_rows: int
    outcome: object
    def predict(self,X):
        p=np.asarray(self.model.predict(X),float).ravel()
        if not np.isfinite(p).all():raise ValueError('Nonfinite prediction')
        return p


def fit_guarded_evo(X,y,*,config:MorphogenesisConfig,
                     gate_fraction:float=.22,gate_strength:float=.55,
                     min_relative_mse_gain:float=.012,
                     policy:str='best_gate') -> GuardedOutcome:
    """Policy = 'best_gate' or 'guarded_evo'.

    best_gate: select the minimum gate MSE among Evo, RF and XGB (exploratory).
    guarded_evo: leave Evo in place unless an anchor has a paired MSE gain above
      the predeclared gain/SE hurdle; strong anchors compared on same gate.

    Never interpret gate as an untouched test set after repeated iterations.
    """
    if policy not in ('best_gate','guarded_evo'):raise ValueError('Unknown selection policy')
    if not 0.1 <= gate_fraction <= 0.4: raise ValueError('Invalid gate fraction')
    if not 0 <= gate_strength <= 4 or not 0 <= min_relative_mse_gain < 1:raise ValueError('Invalid gate threshold')
    X=np.asarray(X,float);y=np.asarray(y,float)
    if X.ndim!=2 or y.ndim!=1 or X.shape[0]!=len(y) or len(y)<110 or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('Expected finite IID regression data with >=110 rows')
    start=time.process_time();seed=config.growth.random_state
    fit_idx,gate_idx=train_test_split(np.arange(len(y)),test_size=gate_fraction,
                                      random_state=derive_seed(seed,'strong-anchor-gate'))
    evo=morphogenetic_search(X[fit_idx],y[fit_idx],config=config)
    anchors=fixed_anchors(seed)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        predictions={'Evoformer':np.asarray(evo.model.predict(X[gate_idx]),float).ravel()}
        for key,model in anchors.items():
            model.fit(X[fit_idx],y[fit_idx]);predictions[key]=np.asarray(model.predict(X[gate_idx]),float).ravel()
    losses={k:(y[gate_idx]-v)**2 for k,v in predictions.items()}
    scores={k:float(v.mean()) for k,v in losses.items()}
    if policy=='best_gate': selected=min(scores,key=scores.get)
    else:
        selected='Evoformer'
        for key in ('RandomForest80','XGBoost80'):
            gains=losses['Evoformer']-losses[key]
            se=float(gains.std(ddof=1)/np.sqrt(len(gains)))
            if (gains.mean()>gate_strength*se and
                scores[key]<scores['Evoformer']*(1-min_relative_mse_gain) and
                scores[key]<scores[selected]):selected=key
    if selected=='Evoformer':
        # Do not tune or evolve with outer gate labels; refit frozen graph on full training set.
        model=GraphModel(evo.selected_spec,random_state=derive_seed(seed,'morphogenesis-common'),
                         n_folds=config.growth.n_folds)
    else:model=clone(anchors[selected])
    with threadpool_limits(limits=1):model.fit(X,y)
    return GuardedOutcome(model=model,selected=selected,
        inner_graph_hash=evo.selected_spec.fingerprint(),gate_scores=scores,
        gate_counts={k:int((v<losses['Evoformer']).sum()) for k,v in losses.items()},
        search_cpu_seconds=evo.search_cpu_seconds,total_cpu_seconds=time.process_time()-start,
        fit_rows=len(fit_idx),gate_rows=len(gate_idx),outcome=evo)
