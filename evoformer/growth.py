"""Evoformer AGG: budgeted, diagnostic-guided growth of heterogeneous learning DAGs.

Research scope: scalar IID regression; supervised parent edges are cross-fitted by
GraphModel.  Mutation proposals may depend on a *diagnostic* partition; ranking
uses a distinct validation partition, never the caller's external test set.
Model fits are from scratch after topology changes (not parameter warm-start).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
import random
import time
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from .graph import GraphNode, GraphSpec, GraphModel, estimated_graph_fits
from .runtime import derive_seed

BASES = ('ridge', 'tree', 'extra_tree', 'mlp', 'hist_boost', 'xgboost', 'forest')
FEATURES = ('standard', 'fourier', 'polynomial')
COMBINERS = ('mean', 'stack', 'attention', 'blend')
OPS = ('tune', 'replace', 'residual', 'branch', 'deepen', 'merge',
       'feature', 'rewire', 'prune', 'wrapper_tune', 'crossover', 'restart',
       'bag', 'boost', 'optimizer')


@dataclass(frozen=True)
class GrowthConfig:
    rounds: int = 4
    proposals_per_round: int = 6
    max_evaluations: int = 27  # baseline included, full-budget evaluations only
    max_nodes: int = 9
    max_estimated_fits: int = 65
    n_folds: int = 2
    validation_fraction: float = .23
    diagnostic_fraction: float = .22
    max_search_seconds: float = 90.0  # soft in-process; hard per-candidate with isolated=True
    max_candidate_seconds: float = 12.0
    max_final_seconds: float = 30.0
    max_rss_mib: float = 768.0
    isolated: bool = False
    start_method: str = 'spawn'
    selection_complexity: float = .002
    selection_time: float = .0005
    minimum_improvement: float = .0001
    patience: int = 3
    exploration: float = .20
    archive_size: int = 5
    random_state: int = 42
    split_strategy: str = 'iid'  # chronological for grouped time-series panels
    time_group_size: int = 1
    embargo_groups: int = 0
    bases: tuple[str, ...] = BASES
    # Two-stage selection: use a data subset for cheap screening.
    pilot_fraction: float = .70
    finalists_per_round: int = 2

    def __post_init__(self):
        if self.rounds < 1 or self.proposals_per_round < 1 or self.max_evaluations < 2:
            raise ValueError('Positive rounds/proposals and >=2 evaluations required')
        if not 2 <= self.max_nodes <= 40 or self.max_estimated_fits < 1 or self.n_folds < 2:
            raise ValueError('Invalid topology or OOF budget')
        if not 0.1 <= self.validation_fraction <= .4 or not 0.1 <= self.diagnostic_fraction <= .4:
            raise ValueError('Invalid holdout fractions')
        if min(self.max_search_seconds, self.max_candidate_seconds, self.max_final_seconds, self.max_rss_mib) <= 0:
            raise ValueError('Resource limits must be positive')
        if self.selection_complexity < 0 or self.selection_time < 0 or self.minimum_improvement < 0:
            raise ValueError('Nonnegative selection penalties required')
        if not 0 <= self.exploration <= 1 or self.patience < 1 or self.archive_size < 1:
            raise ValueError('Invalid exploration, patience, or archive')
        if not .4 <= self.pilot_fraction <= 1 or self.finalists_per_round < 1:
            raise ValueError('Invalid screening settings')
        if self.split_strategy not in ('iid','chronological') or self.time_group_size < 1 or self.embargo_groups < 0:
            raise ValueError('Invalid temporal split parameters')
        if not self.bases or any(b not in BASES for b in self.bases):
            raise ValueError('Unsupported base family')


def _new_id(spec: GraphSpec, prefix: str) -> str:
    names = {node.id for node in spec.nodes}
    i = 0
    while f'{prefix}{i}' in names:
        i += 1
    return f'{prefix}{i}'


def _param(kind: str, rng: random.Random) -> dict:
    if kind == 'ridge': return {'alpha': rng.choice([.1,1.,10.,50.])}
    if kind in ('tree','extra_tree'): return {'max_depth': rng.choice([2,3,5,7]), 'min_samples_leaf': rng.choice([2,5,10])}
    if kind == 'forest': return {'n_estimators': rng.choice([48,96,160]), 'max_depth': rng.choice([5,7,9]), 'min_samples_leaf':rng.choice([5,8,12])}
    if kind == 'mlp': return {'hidden_layer_sizes': [rng.choice([6,12,20])], 'alpha':rng.choice([.01,.1]), 'max_iter':rng.choice([70,100])}
    if kind == 'hist_boost': return {'max_iter': rng.choice([25,45]), 'max_leaf_nodes':rng.choice([7,15]), 'learning_rate':.08}
    if kind == 'xgboost': return {'n_estimators':rng.choice([25,45]), 'max_depth':rng.choice([2,3]), 'learning_rate':.08}
    raise ValueError(kind)


def _scalar_ids(nodes):
    return [n.id for n in nodes if n.output_type == 'regression.scalar']


def _weights(values, eps=1e-8):
    a = np.asarray(values, dtype=float)
    a = np.maximum(a, 0.) + eps
    return a / a.sum()


def residual_diagnostics(X, residual):
    """Only a disjoint, non-ranking diagnostic split may be passed here.

    Partition signal measures dissimilarity in residual means across a median
    split; nonlinear signal measures covariance with squared centered features.
    All returned statistics are descriptive, not a proof of causality or OOD.
    """
    X = np.asarray(X, float)
    residual = np.asarray(residual, float).reshape(-1)
    if X.ndim != 2 or X.shape[0] != len(residual) or len(residual) < 8:
        raise ValueError('Need matched diagnostic X and residual')
    if not np.isfinite(X).all() or not np.isfinite(residual).all():
        raise ValueError('Nonfinite diagnostic inputs')
    x = (X - X.mean(0)) / np.maximum(X.std(0), 1e-10)
    r = (residual-residual.mean()) / max(float(residual.std()),1e-10)
    n = len(r)
    linear = np.abs(x.T @ r / n)
    quadratic = np.abs(((x*x)-np.mean(x*x, axis=0)).T @ r /
                       np.maximum(np.std(x*x,axis=0),1e-9) / n)
    # Scale-aware mean-shift across a single covariate split.
    partition = []
    for j in range(x.shape[1]):
        mask = x[:,j] <= np.median(x[:,j])
        partition.append(abs(r[mask].mean()-r[~mask].mean()) if mask.any() and (~mask).any() else 0.)
    return {'linear':float(np.max(linear)), 'nonlinear':float(np.max(quadratic)),
            'partition':float(max(partition,default=0.)), 'residual_std':float(np.std(residual)),
            'dominant_feature':int(np.argmax(linear))}


def suggested_base(diag: dict, rng: random.Random, bases=BASES):
    """Stochastic proposal informed by residual patterns; not a magic oracle."""
    preference = {'ridge': .65 + 1.5*diag.get('linear',0.),
                  'tree': .65 + 1.1*diag.get('partition',0.),
                  'extra_tree': .55 + diag.get('partition',0.),
                  'mlp': .65 + 1.5*diag.get('nonlinear',0.),
                  'hist_boost': .55 + .7*diag.get('partition',0.),
                  'xgboost': .55 + .7*diag.get('partition',0.),
                  'forest': .55 + .9*diag.get('partition',0.)}
    kinds = list(bases)
    return rng.choices(kinds,weights=[preference[x] for x in kinds],k=1)[0]


def random_graph(rng: random.Random, config: GrowthConfig):
    kind = rng.choice(config.bases)
    nodes=[GraphNode('root0','base',kind=kind,params=_param(kind,rng))]
    spec=GraphSpec(tuple(nodes),'root0')
    if rng.random()<.5 and config.max_nodes>=3:
        kind2=rng.choice(config.bases)
        nodes.append(GraphNode('root1','base',kind=kind2,params=_param(kind2,rng)))
        nodes.append(GraphNode('merge0',rng.choice(['mean','stack']),parents=('root0','root1')))
        spec=GraphSpec(tuple(nodes),'merge0')
    return spec


def _crossover(a: GraphSpec, b: GraphSpec, rng: random.Random, max_nodes):
    """Merge two ancestor subgraphs with collision-free renaming."""
    na=list(a.ancestors(a.output).nodes)
    nb=list(b.ancestors(b.output).nodes)
    if len(na)+len(nb)+1>max_nodes:
        return None
    left={n.id:'a_'+n.id for n in na}
    right={n.id:'b_'+n.id for n in nb}
    combined=[replace(n,id=left[n.id],parents=tuple(left[p] for p in n.parents)) for n in na]
    combined += [replace(n,id=right[n.id],parents=tuple(right[p] for p in n.parents)) for n in nb]
    combined.append(GraphNode('cross_out',rng.choice(['mean','stack']),parents=(left[a.output],right[b.output])))
    return GraphSpec(tuple(combined),'cross_out')


def mutate(spec: GraphSpec, rng: random.Random, *, cfg: GrowthConfig,
           diagnostics: dict | None = None, arm='guided', archive=(), action: str | None = None):
    """Generate one valid, potentially very asymmetric DAG mutation.

    `arm='random'` ignores residual diagnostics but keeps the exact same grammar.
    """
    if arm not in ('guided','random'):
        raise ValueError('arm must be guided/random')
    diag = diagnostics if (arm=='guided' and diagnostics is not None and rng.random()>cfg.exploration) else None
    nodes=list(spec.nodes)
    current=next(n for n in nodes if n.id==spec.output)
    acts=['tune','replace','residual','branch','deepen','merge','feature','rewire',
          'prune','wrapper_tune','restart','bag','boost','optimizer']
    if archive: acts.append('crossover')
    if action is None:
        preferences={'residual':5,'branch':4,'tune':3,'replace':3,'feature':2,'deepen':2,
                     'merge':2,'prune':2,'rewire':2,'wrapper_tune':1,'restart':1,'crossover':1,
                     'bag':1,'boost':1,'optimizer':1}
        probs=[preferences[a] if diag else 1 for a in acts]
        action=rng.choices(acts,weights=probs,k=1)[0]
    if action not in OPS:
        raise ValueError('Invalid mutation')
    output=spec.output
    scalar=_scalar_ids(nodes)
    kind=lambda: suggested_base(diag,rng,cfg.bases) if diag else rng.choice(cfg.bases)
    def append(n):
        nodes.append(n)
    if action=='restart':
        return random_graph(rng,cfg),action
    if action=='crossover':
        peers=[g for g in archive if g.fingerprint()!=spec.fingerprint()]
        crossed = _crossover(spec,rng.choice(peers),rng,cfg.max_nodes) if peers else None
        return (crossed if crossed is not None else spec),action
    if action=='tune':
        choices=[i for i,n in enumerate(nodes) if n.op in ('base','residual')]
        if choices:
            i=rng.choice(choices)
            n=nodes[i]
            settings=_param(n.kind,rng)
            if settings==n.params: settings=_param(n.kind,rng)
            nodes[i]=replace(n,params=settings)
    elif action=='replace':
        choices=[i for i,n in enumerate(nodes) if n.op in ('base','residual')]
        if choices:
            i=rng.choice(choices)
            options=[b for b in cfg.bases if b!=nodes[i].kind]
            if options:
                k=kind()
                if k==nodes[i].kind: k=rng.choice(options)
                nodes[i]=replace(nodes[i],kind=k,params=_param(k,rng),optimizer='auto')
    elif action=='residual' and len(nodes)<cfg.max_nodes:
        k=kind()
        nid=_new_id(spec,'res')
        append(GraphNode(nid,'residual',parents=(output,),kind=k,params=_param(k,rng)))
        output=nid
    elif action=='branch' and len(nodes)+2<=cfg.max_nodes:
        k=kind()
        nid=_new_id(spec,'branch')
        # A branch can depend on an earlier scalar node or on raw features only.
        previous=tuple(rng.sample(scalar,1)) if rng.random()<.45 else ()
        append(GraphNode(nid,'base',parents=previous,kind=k,params=_param(k,rng)))
        mid=_new_id(GraphSpec(tuple(nodes),output),'join')
        append(GraphNode(mid,rng.choice(['mean','stack','blend']),parents=(output,nid)))
        output=mid
    elif action=='deepen' and len(nodes)<cfg.max_nodes:
        k=kind()
        nid=_new_id(spec,'deep')
        append(GraphNode(nid,'base',parents=(output,),kind=k,params=_param(k,rng),
                         input_mode=rng.choice(['concat','concat','parents_only'])))
        output=nid
    elif action=='merge' and len(nodes)<cfg.max_nodes and len(scalar)>=2:
        other=rng.choice([x for x in scalar if x!=output])
        nid=_new_id(spec,'merge')
        op=rng.choice(COMBINERS)
        params=({'alpha':rng.choice([.1,1.,10.])} if op!='mean' and rng.random()<.5 else {})
        append(GraphNode(nid,op,parents=(output,other),params=params))
        output=nid
    elif action=='feature' and len(nodes)+3<=cfg.max_nodes:
        f=_new_id(spec,'feature')
        m=rng.choice(FEATURES)
        append(GraphNode(f,'feature',kind=m,params=({'n_frequencies':2} if m=='fourier' else {'degree':2} if m=='polynomial' else {})))
        k=kind()
        bid=_new_id(GraphSpec(tuple(nodes),output),'feature_base')
        append(GraphNode(bid,'base',kind=k,parents=(f,),params=_param(k,rng)))
        mid=_new_id(GraphSpec(tuple(nodes),output),'join')
        append(GraphNode(mid,'mean',parents=(output,bid)))
        output=mid
    elif action=='rewire':
        choices=[i for i,n in enumerate(nodes) if n.op=='base' and i>0]
        if choices:
            i=rng.choice(choices)
            earlier=[n.id for n in nodes[:i] if n.output_type=='regression.scalar']
            if earlier:
                parent=rng.choice(earlier)
                nodes[i]=replace(nodes[i],parents=(parent,),input_mode=rng.choice(['concat','parents_only']))
    elif action=='prune':
        scalar_parents=[p for p in current.parents if next(n for n in nodes if n.id==p).output_type=='regression.scalar']
        if scalar_parents and current.op in ('base','residual','mean','stack','attention','blend','bag','boost'):
            if current.op in ('mean','stack','attention','blend') and len(current.parents)>2:
                to_drop=rng.choice(current.parents)
                nodes=[replace(n,parents=tuple(p for p in n.parents if p!=to_drop))
                       if n.id==output else n for n in nodes]
            else:
                output=rng.choice(scalar_parents)
    elif action=='wrapper_tune':
        choices=[i for i,n in enumerate(nodes) if n.op in ('stack','attention','blend')]
        if choices:
            i=rng.choice(choices)
            n=nodes[i]
            nodes[i]=replace(n,params={'alpha':rng.choice([.1,1.,10.])} if n.op in ('stack','blend')
                             else {'alpha':rng.choice([.5,2.,5.]),'max_iter':rng.choice([30,50])})
    elif action in ('bag','boost') and len(nodes)<cfg.max_nodes:
        nid=_new_id(spec,action)
        params=({'n_estimators':rng.choice([2,3]),'sample_fraction':rng.choice([.65,.8])}
                if action=='bag' else {'n_estimators':rng.choice([2,3]),'learning_rate':rng.choice([.3,.6])})
        append(GraphNode(nid,action,parents=(output,),params=params))
        output=nid
    elif action=='optimizer':
        candidates=[i for i,n in enumerate(nodes) if n.op in ('base','residual') and n.kind in ('ridge','mlp')]
        if candidates:
            i=rng.choice(candidates)
            n=nodes[i]
            modes=('auto','closed_form','gradient_descent') if n.kind=='ridge' else ('auto','adam','gradient_descent')
            choices=[mode for mode in modes if mode!=n.optimizer]
            nodes[i]=replace(n,optimizer=rng.choice(choices))
    # GraphSpec checks referential order, type compatibility, and output existence.
    new=GraphSpec(tuple(nodes),output).ancestors(output)
    if len(new.nodes)>cfg.max_nodes:
        return spec,action
    return new,action


def _split(X, y, cfg):
    """Independent search/diagnostic folds; chronological panel groups are never split.

    Finance callers must sort rows by time and supply one constant-size group per
    rebalance date. embargo_groups removes whole dates at each fold boundary.
    The final fit may use all caller-supplied labels, which must already have
    ended before the caller's as-of cutoff.
    """
    idx=np.arange(len(y))
    if cfg.split_strategy == 'iid':
        work, val=train_test_split(idx,test_size=cfg.validation_fraction,random_state=cfg.random_state)
        core, diag=train_test_split(work,test_size=cfg.diagnostic_fraction,random_state=cfg.random_state+1)
        return np.sort(core),np.sort(diag),np.sort(val),np.sort(work)
    k=cfg.time_group_size
    if len(y)%k:
        raise ValueError('Time-group rows must form complete rebalance groups')
    n=len(y)//k
    nval=max(3,int(np.ceil(n*cfg.validation_fraction)))
    start_val=n-nval
    end_diag=start_val-cfg.embargo_groups
    ndiag=max(3,int(np.ceil(end_diag*cfg.diagnostic_fraction)))
    start_diag=end_diag-ndiag
    end_core=start_diag-cfg.embargo_groups
    if end_core < 5:
        raise ValueError('Insufficient chronological periods after embargo')
    def select(lo,hi):
        return np.arange(lo*k,hi*k,dtype=int)
    core=select(0,end_core)
    diag=select(start_diag,end_diag)
    val=select(start_val,n)
    work=np.concatenate([core,diag])
    return core,diag,val,work


@dataclass
class GrowthOutcome:
    selected_spec: GraphSpec
    model: GraphModel
    history: list[dict]
    rounds: list[dict]
    archive: list[dict]
    config: GrowthConfig
    split_hash: str
    elapsed_seconds: float
    final_fit_seconds: float
    full_evaluations: int
    pilot_evaluations: int
    stopped_reason: str
    arm: str

    def to_dict(self):
        return {'type':'evoformer.agg.v1','arm':self.arm,'selected_graph':self.selected_spec.to_dict(),
                'selected_hash':self.selected_spec.fingerprint(), 'config':asdict(self.config),
                'split_hash':self.split_hash,'elapsed_search_seconds':self.elapsed_seconds,
                'final_fit_seconds':self.final_fit_seconds,'full_evaluations':self.full_evaluations,
                'pilot_evaluations':self.pilot_evaluations,'stop':self.stopped_reason,
                'rounds':self.rounds,'history':self.history,'archive':self.archive,
                'caveats':['IID scalar regression only','Holdout reused adaptively by search; independent external test required',
                           'Changed graphs refit from scratch; no cross-topology parameter warm-start',
                           'In-process deadline is soft unless isolated=True',
                           'Estimated refits are not equal to CPU time or GPU memory']}

    def save(self, path):
        with open(path,'w',encoding='utf8') as f:
            json.dump(self.to_dict(),f,indent=2,ensure_ascii=False)


def grow_graph(X, y, *, config: GrowthConfig | None = None, arm='guided', initial:GraphSpec|None=None):
    """Grow & select a graph solely from the supplied training dataset.

    External test data must never be provided to this API. Selection validation
    is held out from model fit and residual diagnostics. After selection, the
    chosen graph is refit on all supplied data for final deployment.
    """
    cfg=config or GrowthConfig()
    if arm not in ('guided','random','terrain'):
        raise ValueError('arm must be guided, random or terrain')
    X,y=np.asarray(X,float),np.asarray(y,float)
    if X.ndim!=2 or y.ndim!=1 or len(X)!=len(y) or len(y)<80 or X.shape[1]<1:
        raise ValueError('Need >=80 rows, numeric X and 1D y')
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('All rows must be finite')
    if initial is not None and not isinstance(initial,GraphSpec):
        raise TypeError('initial must be GraphSpec')
    core,diag_ix,val_ix,work=_split(X,y,cfg)
    # These indices are deterministic and independent of candidate selection.
    split_hash=hashlib.sha256(core.astype('<i8').tobytes()+b'|'+diag_ix.astype('<i8').tobytes()+b'|'+val_ix.astype('<i8').tobytes()).hexdigest()
    scale=max(float(np.std(y[work])),1e-10)
    rng=random.Random(cfg.random_state)
    tic=time.perf_counter()
    history=[]; rounds=[]; registry={}; pilot_registry={}
    full_evals=0; pilot_evals=0
    champion=initial or GraphSpec((GraphNode('root0','base',kind='ridge',params={'alpha':1.}),),'root0')
    archive={}

    def budget_ok():
        return time.perf_counter()-tic < cfg.max_search_seconds

    def objective(rmse, fits, seconds):
        return float(rmse/scale+cfg.selection_complexity*math.log1p(fits)+cfg.selection_time*seconds)

    def evaluate(spec, action, round_no, tier='full'):
        nonlocal full_evals,pilot_evals
        key=spec.fingerprint()
        cache=registry if tier=='full' else pilot_registry
        if key in cache:return cache[key]
        if tier=='full' and full_evals>=cfg.max_evaluations:return None
        if not budget_ok():return None
        fits=estimated_graph_fits(spec,cfg.n_folds)
        if len(spec.nodes)>cfg.max_nodes or fits>cfg.max_estimated_fits:
            record={'hash':key,'round':round_no,'tier':tier,'action':action,'status':'rejected_budget',
                    'nodes':len(spec.nodes),'estimated_fits':fits}
            history.append(record)
            return None
        start=time.perf_counter()
        if tier=='pilot' and cfg.pilot_fraction < 1:
            selected=np.random.default_rng(derive_seed(cfg.random_state,key,'pilot')).choice(
                work,max(20,int(len(work)*cfg.pilot_fraction)),replace=False)
            tr=np.sort(selected)
        else:
            tr=work
        try:
            if cfg.isolated:
                from .isolation import ResourceLimits, evaluate_isolated
                result=evaluate_isolated(spec,X[tr],y[tr],X[val_ix],y[val_ix],seed=derive_seed(cfg.random_state,'candidate',key),
                                         n_folds=cfg.n_folds,
                                         limits=ResourceLimits(seconds=cfg.max_candidate_seconds,rss_mib=cfg.max_rss_mib,start_method=cfg.start_method))
                if result.status!='ok':
                    raise RuntimeError(f'{result.status}: {result.error}')
                rmse=float(result.metrics['rmse'])
                seconds=result.elapsed_seconds
            else:
                from threadpoolctl import threadpool_limits
                with threadpool_limits(limits=1):
                    model=GraphModel(spec,random_state=derive_seed(cfg.random_state,'candidate',key),n_folds=cfg.n_folds).fit(X[tr],y[tr])
                    predictions=model.predict(X[val_ix])
                rmse=float(np.sqrt(np.mean((predictions-y[val_ix])**2)))
                seconds=time.perf_counter()-start
            if not np.isfinite(rmse): raise ValueError('Nonfinite validation error')
            record={'hash':key,'round':round_no,'tier':tier,'action':action,'status':'ok',
                    'rmse':rmse,'objective':objective(rmse,fits,seconds),'seconds':seconds,
                    'nodes':len(spec.nodes),'edges':sum(len(n.parents) for n in spec.nodes),
                    'estimated_fits':fits,'kinds':sorted({n.kind for n in spec.nodes if n.op in ('base','residual')})}
        except Exception as exc:
            record={'hash':key,'round':round_no,'tier':tier,'action':action,'status':'failed',
                    'reason':f'{type(exc).__name__}: {str(exc)[:220]}', 'seconds':time.perf_counter()-start,
                    'nodes':len(spec.nodes),'estimated_fits':fits}
        history.append(record)
        cache[key]=record
        if tier=='full':full_evals+=1
        else:pilot_evals+=1
        return record

    baseline=evaluate(champion,'initial',0,'full')
    if baseline is None or baseline['status']!='ok':
        raise RuntimeError(f'Initial graph failed: {baseline}')
    champion_record=baseline
    archive[champion.fingerprint()]=(champion,baseline)
    no_improve=0; stopped='rounds_exhausted'
    for round_no in range(1,cfg.rounds+1):
        if not budget_ok():stopped='time_budget';break
        if full_evals>=cfg.max_evaluations:stopped='evaluation_budget';break
        # Diagnostic split is independent of selection holdout; only controls proposals.
        diagnostics={}
        if arm=='guided' and budget_ok():
            try:
                from threadpoolctl import threadpool_limits
                with threadpool_limits(limits=1):
                    t0=time.perf_counter()
                    dm=GraphModel(champion,random_state=derive_seed(cfg.random_state,champion.fingerprint(),'diag'),
                                  n_folds=cfg.n_folds).fit(X[core],y[core])
                    residual=y[diag_ix]-dm.predict(X[diag_ix])
                    diagnostics=residual_diagnostics(X[diag_ix],residual)
                    diagnostics['fit_seconds']=time.perf_counter()-t0
            except Exception as exc:
                diagnostics={'diagnostic_failure':f'{type(exc).__name__}: {exc}'}
        proposals=[]; hashes={champion.fingerprint()}
        tries=0
        # Guaranteed diversity in structural operations where feasible, plus stochastic ordering.
        priority=['residual','branch','deepen','prune','tune','replace','rewire','feature',
                  'merge','wrapper_tune','bag','boost','optimizer','crossover','restart']
        rng.shuffle(priority)
        while len(proposals)<cfg.proposals_per_round and tries<cfg.proposals_per_round*20:
            tries+=1
            candidates=list(archive.values())
            try:
                if arm=='terrain':
                    # Independent random program construction: does not inherit
                    # topology from the current champion or diagnostics.
                    trial=random_graph(rng,cfg)
                    for _ in range(rng.randint(1,4)):
                        trial,_=mutate(trial,rng,cfg=cfg,arm='random',
                                       action=rng.choice(['branch','deepen','residual','merge','feature','tune','replace','bag','boost']))
                    what='terrain_random_program'
                else:
                    source=champion if rng.random()<.65 or not candidates else rng.choice(candidates)[0]
                    act=priority[(tries-1)%len(priority)] if tries<=len(priority) else None
                    trial,what=mutate(source,rng,cfg=cfg,diagnostics=diagnostics,arm=arm,
                                      archive=[v[0] for v in candidates],action=act)
            except (ValueError,TypeError):continue
            fingerprint=trial.fingerprint()
            if fingerprint in hashes or fingerprint in registry or fingerprint in pilot_registry:continue
            if len(trial.nodes)>cfg.max_nodes or estimated_graph_fits(trial,cfg.n_folds)>cfg.max_estimated_fits:continue
            hashes.add(fingerprint)
            proposals.append((trial,what))
        if not proposals:
            stopped='no_valid_proposals';break
        # Cheaper preliminary stage. Only finalists are compared with full-fit models.
        shortlist=proposals
        if cfg.pilot_fraction<1 and len(proposals)>cfg.finalists_per_round:
            trials=[]
            for p,act in proposals:
                record=evaluate(p,act,round_no,'pilot')
                if record and record['status']=='ok':trials.append((p,act,record))
            trials.sort(key=lambda r:(r[2]['objective'],r[0].fingerprint()))
            shortlist=[(p,act) for p,act,_ in trials[:cfg.finalists_per_round]]
        round_records=[]
        for p,act in shortlist:
            record=evaluate(p,act,round_no,'full')
            if record is None:continue
            round_records.append(record)
            if record['status']=='ok':
                archive[record['hash']]=(p,record)
                # Keep a diverse archive: best utility plus one per topology family.
                ranked=sorted(archive.values(),key=lambda item:item[1]['objective'])
                kept={}
                for entry in ranked:
                    shape=tuple(n.op for n in entry[0].nodes)
                    if shape not in kept:kept[shape]=entry
                    if len(kept)>=cfg.archive_size:break
                # If every candidate has the same operator sequence, fill archive by merit.
                out={t[0].fingerprint():t for t in kept.values()}
                for entry in ranked:
                    if len(out)>=cfg.archive_size:break
                    out[entry[0].fingerprint()]=entry
                archive=out
                if record['objective']+cfg.minimum_improvement < champion_record['objective']:
                    champion,champion_record=p,record
        improved=(champion_record['round']==round_no)
        no_improve=0 if improved else no_improve+1
        rounds.append({'round':round_no,'champion_hash':champion.fingerprint(),
                       'champion_validation_rmse':champion_record['rmse'],
                       'champion_objective':champion_record['objective'],
                       'champion_nodes':len(champion.nodes), 'improved':improved,
                       'diagnostics':diagnostics,'proposals_generated':len(proposals),
                       'full_evaluated':len(round_records), 'elapsed_seconds':time.perf_counter()-tic})
        if no_improve>=cfg.patience:
            stopped='patience';break
    elapsed=time.perf_counter()-tic
    # The final selected model refits on ALL supplied training rows. Independent
    # caller-held test labels are still inaccessible to the search process.
    from threadpoolctl import threadpool_limits
    start=time.perf_counter()
    if cfg.isolated:
        from .isolation import ResourceLimits,fit_graph_isolated
        try:
            model, final_meta=fit_graph_isolated(champion,X,y,
                           seed=derive_seed(cfg.random_state,'final',champion.fingerprint()),
                           n_folds=cfg.n_folds,
                           limits=ResourceLimits(seconds=cfg.max_final_seconds,
                                                 rss_mib=cfg.max_rss_mib,start_method=cfg.start_method))
        except (TimeoutError,MemoryError,RuntimeError):
            # Fall back deterministically through the archive without examining
            # external test data. Do not silently claim the winning graph fit.
            fallback=sorted(archive.values(),key=lambda item:(item[1]['objective'],len(item[0].nodes)))
            for alternative,rec in fallback:
                if alternative.fingerprint()==champion.fingerprint():continue
                try:
                    model, final_meta=fit_graph_isolated(alternative,X,y,
                               seed=derive_seed(cfg.random_state,'final',alternative.fingerprint()),
                               n_folds=cfg.n_folds,
                               limits=ResourceLimits(seconds=cfg.max_final_seconds,
                                                     rss_mib=cfg.max_rss_mib,start_method=cfg.start_method))
                    champion=alternative
                    stopped+=';final_refit_fallback'
                    break
                except (TimeoutError,MemoryError,RuntimeError):continue
            else:raise RuntimeError('All validated graph refits exceeded final resource limits')
    else:
        with threadpool_limits(limits=1):
            model=GraphModel(champion,random_state=derive_seed(cfg.random_state,'final',champion.fingerprint()),
                             n_folds=cfg.n_folds).fit(X,y)
    final_seconds=time.perf_counter()-start
    archive_rows=[{'hash':h,'nodes':len(g.nodes),'rmse':record['rmse'],
                   'objective':record['objective'],'graph':g.to_dict()}
                  for h,(g,record) in sorted(archive.items(),key=lambda row:row[1][1]['objective'])]
    return GrowthOutcome(champion,model,history,rounds,archive_rows,cfg,split_hash,
                         elapsed,final_seconds,full_evals,pilot_evals,stopped,arm)
