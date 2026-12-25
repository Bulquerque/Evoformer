"""Budgeted evolution of heterogeneous DAGs with functional diversity.

Production promise: none. This is a reproducible research implementation for
finite, IID tabular regression. External test labels never enter the API.
"""
from __future__ import annotations
from .marginal import marginal_credit
from .controller import AdaptiveController

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import random
import time

import numpy as np
from threadpoolctl import threadpool_limits

from .compiler import compile_graph
from .fit_cache import LeafFitCache
from .graph import GraphModel,GraphNode,GraphSpec
from .growth import (GrowthConfig, _param, _split, mutate, random_graph,
                     residual_diagnostics)
from .intelligent_growth import (describe, legal_growth_actions,
                                 contextual_action, MutationBandit)
from .provenance_cache import ProvenanceOOFCache
from .local_growth import (node_error_diagnostics, propose_local_mutation, scalar_nodes)
from .marginal_diagnostics import conditional_marginal_sites
from .site_credit import SiteCreditBook
from .runtime import derive_seed
from .calibrated_guidance import calibrated_residual_guidance


@dataclass(frozen=True)
class MorphogenesisConfig:
    growth: GrowthConfig = field(default_factory=lambda:GrowthConfig(
        rounds=4, proposals_per_round=5,max_evaluations=12,max_nodes=8,
        max_estimated_fits=50,n_folds=2,max_search_seconds=35,
        bases=('ridge','tree','extra_tree','hist_boost')))
    arm: str = 'guided'  # guided, random, terrain
    cache: bool = True
    diversity: bool = True
    max_archive: int = 12
    min_functional_distance: float = .025
    exploration_probability: float = .20
    objective_complexity: float = .002
    objective_latency: float = .0001
    diagnostic_frequency: int = 1
    diagnostics_enabled: bool = True  # ablation: skip residual probes without changing parent-selection policy
    reuse_champion_diagnostics: bool = False  # optional exact memoization of unchanged winner probes
    base_seed_pool: tuple[str,...] = ('ridge','tree','extra_tree')
    cache_max_bytes: int = 64*1024*1024
    max_proposals_per_evaluation: int = 16
    use_terrain_restarts: bool = True
    local_search: bool = False
    local_probability: float = .40
    local_exploration: float = .20
    local_site_strategy: str = 'correlation'  # correlation | conditional | random | credit
    marginal_probe_folds: int = 2
    selection_gate: str = 'none'  # none | paired_se
    gate_strength: float = .75
    local_trigger: str = 'always'  # always | branch_aware
    empty_site_fallback: str = 'uniform'  # uniform | legacy_first
    credit_diagnostic_weight: float = .5
    max_search_cpu_seconds: float|None = None  # cooperative, excludes final deployment refit
    contextual_override_probability: float = 0.0  # opt-in; old v2.3 used .30
    diagnostic_calibration: str = 'none'  # none | permutation (experimental)
    diagnostic_permutations: int = 63
    diagnostic_alpha: float = .15
    stability_repeats: int = 0  # actual retraining on perturbed training subsets
    stability_fraction: float = .90
    stability_weight: float = 0.0  # scaled prediction perturbation penalty
    tail_risk_weight: float = 0.0  # empirical tail RMSE on selection validation (CVaR-inspired)
    tail_fraction: float = 0.20
    use_mutation_bandit: bool = True
    normalize_bandit_reward_by_cpu: bool = True  # opt-out for time-independent search ranking
    pareto_parent_sampling: bool = False  # Pareto-front sampler, NOT full NSGA-II
    shuffle_diagnostic_residuals: bool = False  # negative control for residual guidance

    marginal_policy: bool = False
    adaptive_policy: bool = False

    def __post_init__(self):
        if self.adaptive_policy and (self.max_search_cpu_seconds is None or self.arm!='guided'
                or not self.use_mutation_bandit or self.marginal_policy or self.selection_gate!='none'):
            raise ValueError('Adaptive policy needs a CPU budget, guided bandit, and no fixed overrides')
        if self.arm not in ('guided','random','terrain'):
            raise ValueError('arm must be guided/random/terrain')
        if self.growth.isolated:
            raise ValueError('Morphogenesis v2 runs in-process only; isolation requires an external worker')
        if self.max_archive<1 or self.cache_max_bytes<1024 or self.max_proposals_per_evaluation<1:
            raise ValueError('Invalid resource limits')
        if (not 0<=self.exploration_probability<=1
                or not np.isfinite(self.min_functional_distance)
                or self.min_functional_distance<0):
            raise ValueError('Invalid exploration/diversity threshold')
        if any(not np.isfinite(value) or value < 0
               for value in (self.objective_complexity, self.objective_latency)):
            raise ValueError('Objective penalties must be finite and nonnegative')
        if self.diagnostic_frequency<1:
            raise ValueError('Invalid diagnostic frequency')
        if not 0<=self.local_probability<=1 or not 0<=self.local_exploration<=1:
            raise ValueError('Invalid local mutation probability')
        if self.local_site_strategy not in ('correlation','conditional','random','credit'):
            raise ValueError('Invalid local site strategy')
        if self.marginal_probe_folds < 2:
            raise ValueError('At least two diagnostic probe folds required')
        if self.local_trigger not in ('always','branch_aware'):
            raise ValueError('Invalid local trigger')
        if self.empty_site_fallback not in ('uniform','legacy_first'):
            raise ValueError('Invalid site fallback')
        if not 0<=self.credit_diagnostic_weight<=1:
            raise ValueError('Invalid credit diagnostic weight')
        if self.max_search_cpu_seconds is not None and (not np.isfinite(self.max_search_cpu_seconds)
                                                       or self.max_search_cpu_seconds<=0):
            raise ValueError('CPU budget must be finite and positive')
        if not 0<=self.contextual_override_probability<=1:
            raise ValueError('Invalid contextual override probability')
        if self.diagnostic_calibration not in ('none','permutation'):
            raise ValueError('Unknown diagnostic calibration')
        if not isinstance(self.diagnostic_permutations,int) or not 19<=self.diagnostic_permutations<=4095:
            raise ValueError('Invalid diagnostic permutation count')
        if not np.isfinite(self.diagnostic_alpha) or not 0<self.diagnostic_alpha<1:
            raise ValueError('Invalid diagnostic alpha')
        if (self.diagnostics_enabled and self.arm == "guided"
                and self.diagnostic_calibration == "permutation"
                and 3 / (self.diagnostic_permutations + 1) >= self.diagnostic_alpha):
            import warnings
            warnings.warn("Residual guidance cannot activate: increase permutations "
                          "until 3/(B+1) < alpha.", UserWarning, stacklevel=2)
        if not isinstance(self.stability_repeats,int) or not 0<=self.stability_repeats<=4:
            raise ValueError('Stability repeats must be integer in [0,4]')
        if not .5<=self.stability_fraction<1:
            raise ValueError('Stability subset fraction must be in [0.5,1)')
        if not np.isfinite(self.stability_weight) or self.stability_weight<0:
            raise ValueError('Stability weight must be finite nonnegative')
        if self.stability_weight and self.stability_repeats==0:
            raise ValueError('Stability penalty requires actual retraining')
        if (not np.isfinite(self.tail_risk_weight) or self.tail_risk_weight<0 or
            not 0 < self.tail_fraction <= 1):
            raise ValueError('Invalid tail-risk penalty')
        if self.selection_gate not in ('none','paired_se'):
            raise ValueError('Invalid selection gate')
        if not np.isfinite(self.gate_strength) or self.gate_strength < 0 or self.gate_strength > 4:
            raise ValueError('Invalid gate strength')
        if not self.base_seed_pool or any(x not in self.growth.bases for x in self.base_seed_pool):
            raise ValueError('Seed families must be among enabled bases')


def paired_gate(champion_prediction, candidate_prediction, targets, *, strength=.75):
    """Heuristic lower-confidence guard on paired validation MSE improvement.

    Uses a fixed, otherwise unmodified selection holdout. Repeated search
    queries invalidate literal confidence-interval or p-value interpretations.
    Use this strictly as a conservative decision rule, not hypothesis testing.
    """
    old=np.asarray(champion_prediction,float).reshape(-1)
    new=np.asarray(candidate_prediction,float).reshape(-1)
    y=np.asarray(targets,float).reshape(-1)
    if old.shape!=new.shape or old.shape!=y.shape or len(y)<3:
        raise ValueError('Paired prediction arrays must align')
    if not all(np.isfinite(a).all() for a in (old,new,y)) or not 0<=strength<=4:
        raise ValueError('Invalid predictions or strength')
    improvement=(y-old)**2-(y-new)**2
    mean=float(np.mean(improvement))
    standard_error=float(np.std(improvement,ddof=1)/np.sqrt(len(y)))
    return {'accepted':bool(mean>strength*standard_error),
            'paired_mse_gain':mean,
            'standard_error':standard_error,
            'signal_to_noise':float(mean/max(standard_error,1e-12))}


@dataclass
class Candidate:
    spec: GraphSpec
    rmse: float
    objective: float
    fit_wall: float
    fit_cpu: float
    infer_ms: float
    prediction: np.ndarray = field(repr=False)
    action: str = ''
    parent_hash: str = ''
    step: int = 0
    retrain_stability: float | None = None

    @property
    def hash(self):
        return self.spec.fingerprint()


def prediction_distance(a,b,scale):
    aa,bb=np.asarray(a,float),np.asarray(b,float)
    if aa.shape!=bb.shape or len(aa)==0:
        raise ValueError('Predictions must be aligned')
    return float(np.sqrt(np.mean((aa-bb)**2))/max(float(scale),1e-12))


class FunctionalArchive:
    """Archive: objective best per functional niche; Pareto computed on demand."""
    def __init__(self,max_size=12,threshold=.025):
        self.max_size=max_size
        self.threshold=threshold
        self.items: list[Candidate]=[]
        self.insertions=0
        self.replacements=0

    def add(self,candidate: Candidate,scale: float):
        similar=[(i,entry) for i,entry in enumerate(self.items)
                 if prediction_distance(candidate.prediction,entry.prediction,scale)<=self.threshold]
        if similar:
            # Similarity at a threshold is not transitive. Reject against *all*
            # nearby elites, or replace every dominated neighbour so the archive
            # does not preserve multiple near-identical inferior solutions.
            if any(existing.objective<=candidate.objective for _,existing in similar):
                return False
            for i,_ in sorted(similar,reverse=True):
                del self.items[i]
            self.replacements+=len(similar)
        self.items.append(candidate)
        self.items.sort(key=lambda x:(x.objective,x.hash))
        if len(self.items)>self.max_size:
            self.items.pop()
        included=any(e.hash==candidate.hash for e in self.items)
        self.insertions+=int(included)
        return included

    def novelty(self,prediction,scale):
        return min((prediction_distance(prediction,x.prediction,scale) for x in self.items),default=1.)

    def choose_parent(self,rng:random.Random,scale:float):
        if len(self.items)==1:return self.items[0]
        # Pareto-like preference with novelty, without requiring strict
        # comparability of noisy wall times in a tiny sample.
        errors=np.array([x.objective for x in self.items])
        gap=(errors-errors.min())/max(np.std(errors),.02)
        novelty=np.array([min((prediction_distance(x.prediction,y.prediction,scale)
                                    for j,y in enumerate(self.items) if i!=j),default=1.)
                         for i,x in enumerate(self.items)])
        novelty=novelty/(novelty.max()+1e-12)
        weights=np.exp(-np.clip(gap,0,8))*(.3+.7*novelty)+.05
        return rng.choices(self.items,weights=weights,k=1)[0]

    def pareto(self):
        dimensions=np.array([[x.rmse,x.fit_cpu,x.infer_ms] for x in self.items])
        if not len(dimensions):return []
        active=[]
        for i,row in enumerate(dimensions):
            dominated=any(np.all(other<=row) and np.any(other<row)
                          for j,other in enumerate(dimensions) if i!=j)
            if not dominated:active.append(self.items[i])
        return active

    def summary(self,scale):
        return [{'hash':c.hash,'rmse':c.rmse,'objective':c.objective,
                 'cpu_seconds':c.fit_cpu,'inference_ms':c.infer_ms,
                 'nodes':len(c.spec.ancestors(c.spec.output).nodes),
                 'retrain_stability':c.retrain_stability,
                 'novelty':min((prediction_distance(c.prediction,d.prediction,scale)
                                 for d in self.items if d is not c),default=1.),
                 'spec':c.spec.to_dict()}
                for c in self.items]


@dataclass
class MorphogenesisOutcome:
    model: GraphModel
    selected_spec: GraphSpec
    configuration: MorphogenesisConfig
    history: list[dict]
    archive: FunctionalArchive
    cache_stats: dict
    credit_stats: dict
    split_hash: str
    search_wall_seconds: float
    search_cpu_seconds: float
    refit_seconds: float
    evaluated: int
    stopped_reason: str
    scale: float

    def to_dict(self):
        return {'schema':'evoformer.morphogenesis.v2','graph':self.selected_spec.to_dict(),
                'graph_hash':self.selected_spec.fingerprint(),
                'config':asdict(self.configuration),
                'history':self.history,'archive':self.archive.summary(self.scale),
                'cache':self.cache_stats,'credit':self.credit_stats,'split_hash':self.split_hash,
                'search_wall_seconds':self.search_wall_seconds,
                'search_cpu_seconds':self.search_cpu_seconds,
                'refit_seconds':self.refit_seconds,
                'evaluated':self.evaluated,'stop':self.stopped_reason,
                'pareto_hashes':[x.hash for x in self.archive.pareto()],
                'local_search_enabled':self.configuration.local_search,
                'local_site_strategy':self.configuration.local_site_strategy,
                'local_trigger':self.configuration.local_trigger,
                'empty_site_fallback':self.configuration.empty_site_fallback,
                'selection_gate':self.configuration.selection_gate,
                'max_search_cpu_seconds':self.configuration.max_search_cpu_seconds,
                'limitations':['IID scalar regression only',
                               'Validation reused adaptively by evolutionary search',
                               'Soft time budget in-process; use hard_budget.morphogenetic_search_isolated for hard wall cap',
                               'Stability measured by subsampling retrains, not a formal generalization bound',
                               'Subgraph OOF cache is process-local; no cross-process persistence',
                               'No universal parameter warm-start or native multiclass DAG']}

    def save(self,path):
        with open(path,'w',encoding='utf8') as f:
            json.dump(self.to_dict(),f,indent=2,ensure_ascii=False)


def _unique_seed_spec(kind,rng):
    return GraphSpec((GraphNode('root0','base',kind=kind,params=_param(kind,rng)),),'root0')


def morphogenetic_search(X,y, *, config: MorphogenesisConfig|None=None,
                          initial: GraphSpec|None=None, on_complete=None,
                          refit: bool=True)->MorphogenesisOutcome:
    """Optionally stream completed candidates, without using external labels.

    on_complete(event, fitted_model) receives a read-only-by-convention
    model. Pass refit=False to keep the winner trained on the work split.
    """
    cfg=config or MorphogenesisConfig()
    g=cfg.growth
    X,y=np.asarray(X,float),np.asarray(y,float)
    if X.ndim!=2 or y.ndim!=1 or X.shape[0]!=len(y) or len(y)<80 or X.shape[1]<1:
        raise ValueError('Expected >=80 paired finite rows and at least one feature')
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite training data')
    core,diag_idx,val_idx,work_idx=_split(X,y,g)
    signature=hashlib.sha256(core.astype('<i8').tobytes()+diag_idx.astype('<i8').tobytes()+
                             val_idx.astype('<i8').tobytes()).hexdigest()
    scale=max(float(np.std(y[work_idx])),1e-9)
    rng=random.Random(g.random_state)
    leaf_cache=LeafFitCache(96) if cfg.cache else None
    oof_cache=ProvenanceOOFCache(max_entries=256,max_bytes=cfg.cache_max_bytes) if cfg.cache else None
    archive=FunctionalArchive(cfg.max_archive,cfg.min_functional_distance)
    credit_book=SiteCreditBook(diagnostic_weight=cfg.credit_diagnostic_weight,exploration=cfg.local_exploration)
    bandit=MutationBandit(('residual','branch','deepen','merge','feature','rewire',
                           'prune','replace','tune','optimizer','wrapper_tune','crossover','restart',
                           'splice_residual','parallel_graft'),
                          epsilon=cfg.exploration_probability)
    visited=set()
    history=[]
    controller=AdaptiveController() if cfg.adaptive_policy else None
    winner=None
    winning_model=None
    evaluations=0
    start=time.perf_counter(); cpu_start=time.process_time()
    reason='rounds_exhausted'
    common_seed=derive_seed(g.random_state,'morphogenesis-common')

    def fit_candidate(spec,action,parent_hash,round_no,*,target_node=None, diagnostic_used=False, diagnostic_strength=0.,
                 contextual_route=False, residual_hint=False, attempts=1):
        nonlocal evaluations,winner,winning_model
        comp=compile_graph(spec,n_folds=g.n_folds)
        if len(comp.inference)>g.max_nodes or comp.refit_estimate>g.max_estimated_fits:
            return None
        if comp.spec_hash in visited:return None
        visited.add(comp.spec_hash)
        if evaluations>=g.max_evaluations:return None
        decision=None
        if controller is not None and parent_hash:
            decision=controller.decide(cfg.max_search_cpu_seconds-(time.process_time()-cpu_start))
        t=time.perf_counter(); c=time.process_time()
        evaluations+=1
        try:
            with threadpool_limits(limits=1):
                model=GraphModel(spec,random_state=common_seed,n_folds=g.n_folds,
                                 fit_cache=leaf_cache,oof_cache=oof_cache).fit(
                                    X[work_idx],y[work_idx],row_ids=work_idx)
                pred=model.predict(X[val_idx])
                infer_t=time.perf_counter()
                for _ in range(3):model.predict(X[val_idx])
                infer_ms=(time.perf_counter()-infer_t)*1000/3
            rmse=float(np.sqrt(np.mean((pred-y[val_idx])**2)))
            if not np.isfinite(rmse):raise ValueError('Nonfinite validation RMSE')
            stability=None
            if cfg.stability_repeats:
                changes=[]
                # Paired to the SAME holdout X, no validation labels enter this
                # estimate. Each trial gets the same deterministic row subset
                # fraction; subsets are derived independently from its graph hash.
                rng_stab=np.random.default_rng(derive_seed(g.random_state,'stability',comp.spec_hash))
                subset_count=max(30,int(len(work_idx)*cfg.stability_fraction))
                for replicate in range(cfg.stability_repeats):
                    subset=np.sort(rng_stab.choice(work_idx,size=subset_count,replace=False))
                    with threadpool_limits(limits=1):
                        alternate=GraphModel(spec,random_state=common_seed,n_folds=g.n_folds).fit(
                            X[subset],y[subset],row_ids=subset)
                        alt_pred=alternate.predict(X[val_idx])
                    changes.append(float(np.sqrt(np.mean((pred-alt_pred)**2))/scale))
                stability=float(np.mean(changes))
                if not np.isfinite(stability):raise ValueError('Invalid retrain stability')
            wall=time.perf_counter()-t
            cpu=time.process_time()-c
            errors_sq=(pred-y[val_idx])**2
            count_tail=max(1,int(math.ceil(len(errors_sq)*cfg.tail_fraction)))
            tail_rmse=float(np.sqrt(np.mean(np.partition(errors_sq,-count_tail)[-count_tail:])))
            obj=(rmse/scale + cfg.tail_risk_weight*tail_rmse/scale
                 + cfg.objective_complexity*math.log1p(comp.refit_estimate)
                 +cfg.objective_latency*infer_ms
                 +cfg.stability_weight*(stability or 0.0))
            candidate=Candidate(spec,rmse,obj,wall,cpu,infer_ms,pred.copy(),action,parent_hash,round_no,stability)
            novelty=archive.novelty(pred,scale)
            accepted=archive.add(candidate,scale)
            gain=(next((e.objective for e in incumbents if e.hash==parent_hash),np.nan)
                  if parent_hash else np.nan)
            edit=None
            if (cfg.marginal_policy or controller is not None) and parent_hash:
                source=next(e for e in incumbents if e.hash==parent_hash)
                edit=marginal_credit(y[val_idx],source.prediction,pred,scale=scale,seconds=cpu)
            gate_info=None
            if decision is not None:
                guard=paired_gate(winner.prediction,pred,y[val_idx],strength=1.)
                if decision['gate']:
                    gate_info=guard
                if action!='seed':
                    controller.observe(cpu,edit,guard)
            elif winner is not None and cfg.selection_gate=='paired_se':
                gate_info=paired_gate(winner.prediction,pred,y[val_idx],
                                      strength=cfg.gate_strength)
            accepted_as_winner=(winner is None or
                (obj+g.minimum_improvement<winner.objective and
                 (gate_info is None or gate_info['accepted'])))
            if accepted_as_winner:
                winner=candidate
                if not refit: winning_model=model
            history.append({'round':round_no,'action':action,'status':'ok','hash':candidate.hash,
                            'parent_hash':parent_hash,'target_node':target_node,
                            'diagnostic_used':bool(diagnostic_used),
                            'contextual_route': bool(contextual_route),
                            'residual_hint': bool(residual_hint),
                            'proposal_attempts': attempts,
                            'diagnostic_strength':float(diagnostic_strength),
                            'rmse':rmse,'tail_rmse':tail_rmse,'objective':obj,
                            'marginal_gain':float(gain-obj) if np.isfinite(gain) else None,
                            'novelty':novelty,'archive_accepted':accepted,
                            'winner_accepted':accepted_as_winner,'gate':gate_info,
                            'wall_seconds':wall,'cpu_seconds':cpu,'infer_ms':infer_ms,
                            'retrain_stability':stability,'stability_repeats':cfg.stability_repeats,
                            'nodes':len(comp.inference),'estimated_fits':comp.refit_estimate,
                            'oof_cache_hits':oof_cache.hits if oof_cache else 0})
            if decision is not None:
                history[-1]['decision']=decision
                history[-1]['observed_guard']=guard
            if edit is not None:
                history[-1]["edit"]=edit
            return candidate,model
        except Exception as exc:
            history.append({'round':round_no,'action':action,'status':'failed',
                            'reason':f'{type(exc).__name__}: {exc}'[:220],
                            'hash':comp.spec_hash,'parent_hash':parent_hash,
                            'target_node':target_node})
            return None

    def evaluate(*args,**kwargs):
        pair=fit_candidate(*args,**kwargs)
        if pair is None:
            return None
        candidate,model=pair
        if on_complete is not None:
            on_complete(history[-1],model)
        return candidate

    incumbents=[]
    champion_probe_cache=None  # (graph fingerprint, node predictions, residual)
    first=initial or GraphSpec((GraphNode('root0','base',kind='ridge',params={'alpha':1.}),),'root0')
    base=evaluate(first,'initial','',0)
    if base is None:raise RuntimeError('Initial model failed')
    incumbents.append(base)
    if initial is None:
        for kind in cfg.base_seed_pool:
            if kind=='ridge':continue
            if evaluations>=g.max_evaluations or time.perf_counter()-start>g.max_search_seconds:break
            a=evaluate(_unique_seed_spec(kind,rng),'seed',base.hash,0)
            if a is not None:incumbents.append(a)
    for round_no in range(1,g.rounds+1):
        if evaluations>=g.max_evaluations:
            reason='evaluation_budget';break
        if time.perf_counter()-start>=g.max_search_seconds:
            reason='wall_budget';break
        if cfg.max_search_cpu_seconds is not None and time.process_time()-cpu_start>=cfg.max_search_cpu_seconds:
            reason='cpu_budget';break
        diagnostic={}
        local_scores={}
        guidance_strength=1.0 if cfg.diagnostic_calibration=='none' else 0.0
        if cfg.arm=='guided' and cfg.diagnostics_enabled and round_no%cfg.diagnostic_frequency==0:
            try:
                with threadpool_limits(limits=1):
                    cache_hit=(cfg.reuse_champion_diagnostics and champion_probe_cache is not None
                               and champion_probe_cache[0]==winner.hash)
                    if cache_hit:
                        _,diag_values,residual=champion_probe_cache
                    else:
                        probe=GraphModel(winner.spec,random_state=common_seed,n_folds=g.n_folds,
                                         fit_cache=leaf_cache,oof_cache=oof_cache).fit(
                                             X[core],y[core],row_ids=core)
                        diag_values=probe.predict_nodes(X[diag_idx])
                        residual=y[diag_idx]-diag_values[winner.spec.output]
                        if cfg.shuffle_diagnostic_residuals:
                            placebo = derive_seed(g.random_state, "placebo", round_no)
                            residual = np.random.default_rng(placebo).permutation(residual)
                        if cfg.reuse_champion_diagnostics:
                            champion_probe_cache=(winner.hash,diag_values,residual)
                    if cfg.reuse_champion_diagnostics:
                        history.append({'round':round_no,'action':'reuse_champion_diagnostics',
                                        'status':'diagnostic_cache','cache_hit':bool(cache_hit),
                                        'champion_hash':winner.hash})
                    if cfg.diagnostic_calibration=='permutation':
                        reliability=calibrated_residual_guidance(
                            X[diag_idx],residual,
                            seed=derive_seed(g.random_state,'calibration',round_no),
                            permutations=cfg.diagnostic_permutations,
                            alpha=cfg.diagnostic_alpha)
                        guidance_strength=reliability.strength
                        history.append({'round':round_no,'action':'calibrate_diagnostics',
                                        'status':'diagnostic_calibration',
                                        'champion_hash':winner.hash,
                                        'source':'diagnostic_holdout_only',
                                        **reliability.as_dict()})
                        diagnostic=reliability.raw if guidance_strength>0 else {}
                    else:
                        diagnostic=residual_diagnostics(X[diag_idx],residual)
                    if cfg.local_search:
                        if cfg.local_site_strategy=='conditional':
                            local_scores=conditional_marginal_sites(
                                diag_values,y[diag_idx],output_id=winner.spec.output,
                                random_state=derive_seed(g.random_state,'local-probe',round_no),
                                n_folds=cfg.marginal_probe_folds)
                        elif cfg.local_site_strategy in ('correlation','credit'):
                            local_scores=node_error_diagnostics(diag_values,y[diag_idx],
                                                                 output_id=winner.spec.output)
                        else:
                            local_scores={}
                        history.append({'round':round_no,'action':'diagnose_nodes',
                                        'status':'diagnostic',
                                        'champion_hash':winner.hash,
                                        'row_count':len(diag_idx),
                                        'source':'diagnostic_holdout_only',
                                        'strategy':cfg.local_site_strategy,
                                        'scores':local_scores.copy()})
            except Exception as exc:
                diagnostic={}
                guidance_strength=0.0
                history.append({'round':round_no,'action':'diagnostic_failure',
                                'status':'diagnostic_failure','error':repr(exc)[:200]})
        for _ in range(g.proposals_per_round):
            if evaluations>=g.max_evaluations:
                reason='evaluation_budget';break
            if time.perf_counter()-start>=g.max_search_seconds:
                reason='wall_budget';break
            if cfg.max_search_cpu_seconds is not None and time.process_time()-cpu_start>=cfg.max_search_cpu_seconds:
                reason='cpu_budget';break
            for _attempt in range(cfg.max_proposals_per_evaluation):
                # A rejected proposal must not lend its site or credit to the next one.
                trial = target_node = None
                action = ''
                contextual_route = use_residual = diagnostic_used = False
                if cfg.arm=='terrain' and cfg.use_terrain_restarts:
                    trial=random_graph(rng,g)
                    for _ in range(rng.randint(1,3)):
                        a=rng.choice(('branch','deepen','residual','merge','feature','tune','replace'))
                        try:trial,_=mutate(trial,rng,cfg=g,arm='random',action=a)
                        except (ValueError,TypeError):pass
                    action='terrain_restart'
                    parent=winner
                else:
                    if cfg.pareto_parent_sampling and archive.items and rng.random()<.65:
                        parent=rng.choice(archive.pareto())
                    else:
                        parent=(archive.choose_parent(rng,scale) if cfg.diversity and
                                archive.items and rng.random()<.65 else winner)
                    allowed=legal_growth_actions(parent.spec,g,len(archive.items))
                    allowed=tuple(x for x in allowed if x in bandit.actions)
                    if cfg.local_search and scalar_nodes(parent.spec):
                        if len(parent.spec.ancestors(parent.spec.output).nodes)+1<=g.max_nodes:
                            allowed+=('splice_residual',)
                        if len(parent.spec.ancestors(parent.spec.output).nodes)+2<=g.max_nodes:
                            allowed+=('parallel_graft',)
                    if not allowed:break
                    # Keep local exploration disabled when the feature is off,
                    # preserving the v2.0 search as a stable ablation.
                    local_actions=tuple(a for a in allowed if a in ('splice_residual','parallel_graft'))
                    local_allowed=(cfg.local_trigger=='always' or len(scalar_nodes(parent.spec))>=3)
                    choose_local=bool(local_actions) and local_allowed and cfg.local_search and rng.random()<cfg.local_probability
                    if choose_local:
                        action=(bandit.choose(rng,legal=local_actions) if cfg.arm=='guided' and cfg.use_mutation_bandit
                                and rng.random()>=cfg.exploration_probability else rng.choice(local_actions))
                    else:
                        ordinary=tuple(a for a in allowed if a not in ('splice_residual','parallel_graft'))
                        if not ordinary:continue
                        action=(bandit.choose(rng,legal=ordinary) if cfg.arm=='guided' and cfg.use_mutation_bandit
                                and rng.random()>=cfg.exploration_probability else rng.choice(ordinary))
                        if cfg.arm=='guided' and diagnostic and rng.random()<(cfg.contextual_override_probability*guidance_strength):
                            action=contextual_action(rng,diagnostic,ordinary)
                            contextual_route = diagnostic_used = True
                    try:
                        if action in ('splice_residual','parallel_graft'):
                            scores=(local_scores if parent.hash==winner.hash and cfg.arm=='guided'
                                    and cfg.local_site_strategy!='random' else None)
                            # A random-site ablation uses 100% exploratory selection;
                            # otherwise the same local operator grammar is retained.
                            site_exploration=(1.0 if cfg.local_site_strategy=='random'
                                              else cfg.local_exploration)
                            forced=None
                            if cfg.local_site_strategy=='credit':
                                forced=credit_book.choose(parent.spec,action,scalar_nodes(parent.spec),
                                                          scores or {},rng)
                            trial,target_node=propose_local_mutation(parent.spec,rng,action=action,
                                bases=g.bases,scores=scores,exploration=site_exploration,
                                empty_fallback=cfg.empty_site_fallback,forced_site=forced)
                        else:
                            # Reliability gates BOTH the contextual action and the
                            # residual-informed choice of base estimator.
                            use_residual=(cfg.arm=='guided' and bool(diagnostic))
                            if use_residual and cfg.diagnostic_calibration=='permutation':
                                use_residual=(rng.random()<guidance_strength)
                            diagnostic_used=diagnostic_used or use_residual
                            trial,_=mutate(parent.spec,rng,cfg=g,
                                       diagnostics=diagnostic if use_residual else None,
                                       arm='guided' if cfg.arm=='guided' else 'random',
                                       archive=[x.spec for x in archive.items],action=action)
                    except (ValueError,TypeError):continue
                if trial is not None and trial.fingerprint() not in visited:
                    try:
                        comp=compile_graph(trial,n_folds=g.n_folds)
                        if len(comp.inference)<=g.max_nodes and comp.refit_estimate<=g.max_estimated_fits:
                            break
                    except ValueError:pass
                trial=None
            if trial is None:continue
            prev_len=len(history)
            result=evaluate(trial,action,parent.hash,round_no,target_node=target_node,
                            diagnostic_used=diagnostic_used,diagnostic_strength=guidance_strength,
                            contextual_route=contextual_route, residual_hint=use_residual,
                            attempts=_attempt + 1)
            if result is not None:
                incumbents.append(result)
                if cfg.arm=='guided' and cfg.local_site_strategy=='credit' and target_node is not None:
                    credit_book.observe(parent.spec,target_node,action,parent.objective,result.objective)
                # Credit only improvement relative to parent; novelty can preserve
                # exploratory lineages but cannot increase the global incumbent.
                if cfg.arm=='guided' and cfg.use_mutation_bandit and action in bandit.actions:
                    gain=max(0.,parent.objective-result.objective)
                    reward=min(1.,math.tanh(5*gain))
                    normalized_reward=(reward/(1+math.log1p(result.fit_cpu))
                                       if cfg.normalize_bandit_reward_by_cpu else reward)
                    if cfg.marginal_policy or history[-1].get('decision',{}).get('credit'):
                        normalized_reward=history[-1]['edit']['reward']
                    bandit.update(action,normalized_reward,result.fit_cpu)
            elif cfg.arm=='guided' and cfg.use_mutation_bandit and action in bandit.actions:
                bandit.update(action,0.,0.)
        # Champion is never replaced by a worse model merely for novelty.
    search_wall=time.perf_counter()-start
    search_cpu=time.process_time()-cpu_start
    refit_start=time.perf_counter()
    final=winning_model
    refit_seconds=0.
    if refit:
        with threadpool_limits(limits=1):
            final=GraphModel(winner.spec,random_state=common_seed,n_folds=g.n_folds).fit(X,y)
        refit_seconds=time.perf_counter()-refit_start
    return MorphogenesisOutcome(final,winner.spec,cfg,history,archive,
        {'leaf':leaf_cache.stats() if leaf_cache else None,
         'oof':oof_cache.stats() if oof_cache else None},
        credit_book.report(),signature,search_wall,search_cpu,refit_seconds,evaluations,reason,scale)
