"""Evoformer AGG v0.9: budget-aware quality-diversity structural growth.

A deliberately small, inspectable research engine. Optimises scalar IID regression
only. Graph execution, recursive OOF and type rules remain owned by GraphModel.
This module does NOT implement magical gradient flow through classical trees or
cross-topology weight inheritance.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import random
import time
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from .graph import GraphSpec, GraphNode, GraphModel, estimated_graph_fits
from .growth import (GrowthConfig, _split, mutate, random_graph,
                     residual_diagnostics, _param)
from .runtime import derive_seed
from .fit_cache import LeafFitCache

# Each action is a grammar-level transition, not a fixed layer/branch template.
SEARCH_ACTIONS = ("residual", "branch", "deepen", "merge", "feature",
                  "rewire", "prune", "replace", "tune", "wrapper_tune",
                  "optimizer", "bag", "boost", "crossover", "restart")


@dataclass(frozen=True)
class Shape:
    nodes: int
    edges: int
    depth: int
    max_width: int
    branches: int
    merges: int
    shared: int
    wrappers: int
    base_families: int
    family_entropy: float
    estimated_fits: int

    @property
    def cell(self) -> tuple[int, int, int, int]:
        # Compact MAP-Elites grid. Bins are defined BEFORE training and use no labels.
        return (min(3, (self.depth - 1) // 2), min(3, self.branches),
                min(3, self.wrappers), min(2, self.base_families - 1))

    @property
    def vector(self) -> tuple[float, ...]:
        return (self.depth / 12.0, self.max_width / 12.0,
                self.branches / 8.0, self.merges / 8.0,
                self.wrappers / 10.0, self.base_families / 6.0,
                math.log1p(self.estimated_fits) / 7.0)


def describe(spec: GraphSpec, n_folds: int = 2) -> Shape:
    """Count effective/reachable DAG nodes, not unreferenced serialized nodes."""
    g = spec.ancestors(spec.output)
    depth = {}
    outgoing = defaultdict(int)
    hist = defaultdict(int)
    family_counts = defaultdict(int)
    ops = {"mean", "blend", "stack", "attention", "bag", "boost", "residual"}
    for node in g.nodes:
        level = 1 + max((depth[p] for p in node.parents), default=0)
        depth[node.id] = level
        hist[level] += 1
        for p in node.parents:
            outgoing[p] += 1
        if node.op in ("base", "residual"):
            family_counts[node.kind] += 1
    total = sum(family_counts.values())
    entropy = (-sum((v/total)*math.log(v/total) for v in family_counts.values())
               if total else 0.0)
    return Shape(nodes=len(g.nodes), edges=sum(len(n.parents) for n in g.nodes),
                 depth=max(depth.values()), max_width=max(hist.values()),
                 branches=sum(v >= 2 for v in outgoing.values()),
                 merges=sum(len(n.parents) >= 2 for n in g.nodes),
                 shared=sum(v >= 2 for v in outgoing.values()),
                 wrappers=sum(n.op in ops for n in g.nodes),
                 base_families=len(family_counts), family_entropy=float(entropy),
                 estimated_fits=estimated_graph_fits(g, n_folds))


def architecture_signature(spec: GraphSpec) -> str:
    """ID-independent serialized DAG signature, preserving ordered input wiring.

    Useful for avoiding topologically redundant proposals, NOT for sharing
    fitted weights: changes of IDs can change random seeds and outcomes.
    """
    graph = spec.ancestors(spec.output)
    loc = {n.id:i for i,n in enumerate(graph.nodes)}
    program=[{"op":n.op,"kind":n.kind,"params":n.params,
              "parents":[loc[p] for p in n.parents],"optimizer":n.optimizer,
              "input_mode":n.input_mode} for n in graph.nodes]
    return hashlib.sha256(json.dumps(program,sort_keys=True,
                          separators=(",",":"),ensure_ascii=False).encode()).hexdigest()


def novelty(shape: Shape, reference: list[Shape], k: int = 3) -> float:
    """Nearest-neighbour morphology distance; no labels/test data are used."""
    if not reference:
        return 1.0
    x = np.array(shape.vector, dtype=float)
    d = sorted(float(np.linalg.norm(x - np.array(other.vector))) for other in reference)
    return float(np.mean(d[:min(k, len(d))]))


@dataclass(frozen=True)
class Elite:
    spec: GraphSpec
    objective: float
    rmse: float
    seconds: float
    action: str
    parent_hash: str
    shape: Shape


class MapElites:
    """One objective-best graph in each a priori morphology cell."""
    def __init__(self):
        self.cells: dict[tuple[int, ...], Elite] = {}

    def add(self, candidate: Elite) -> bool:
        cell = candidate.shape.cell
        previous = self.cells.get(cell)
        if previous is None or candidate.objective < previous.objective:
            self.cells[cell] = candidate
            return True
        return False

    def sample(self, rng: random.Random) -> Elite:
        if not self.cells:
            raise ValueError("Cannot sample empty archive")
        # Favor underrepresented / not just global best: choose uniform over cells.
        return rng.choice(list(self.cells.values()))

    def rows(self) -> list[dict]:
        return [{"cell": list(cell), "objective":e.objective, "rmse":e.rmse,
                 "hash":e.spec.fingerprint(), "action":e.action,
                 "shape":asdict(e.shape), "graph":e.spec.to_dict()}
                for cell,e in sorted(self.cells.items())]


ACTION_GROUPS = {
    "grow": {"residual","branch","deepen","merge","feature","bag","boost"},
    "refine": {"tune","wrapper_tune","replace","optimizer"},
    "simplify": {"prune","rewire"},
    "explore": {"crossover","restart"},
}


class MutationBandit:
    """Budget-aware UCB1-style policy with nonzero random exploration.

    Reward includes validated parent-relative improvement and a *small* bonus
    for discovering a new morphology cell. Failed attempts receive zero reward.
    This is an adaptive heuristic; no regret or optimality guarantees claimed.
    """
    def __init__(self, actions=SEARCH_ACTIONS, *, epsilon=.20, exploration=.35):
        if not actions or len(set(actions))!=len(actions):
            raise ValueError("Actions must be distinct and nonempty")
        if not 0 <= epsilon <= 1 or exploration < 0:
            raise ValueError("Invalid bandit settings")
        self.actions = tuple(actions)
        self.epsilon = float(epsilon)
        self.exploration = float(exploration)
        self.count = {a: 0 for a in actions}
        self.total_reward = {a: 0.0 for a in actions}
        self.total_seconds = {a: 0.0 for a in actions}
        self.groups = {k:set(v) for k,v in ACTION_GROUPS.items()}
        extras=set(actions)-set().union(*self.groups.values())
        if extras:
            self.groups["custom"] = extras
        self.group_count = {k:0 for k in self.groups}
        self.group_reward = {k:0. for k in self.groups}

    def choose(self, rng: random.Random, *, legal=None) -> str:
        options = [a for a in self.actions if legal is None or a in legal]
        if not options:
            raise ValueError("No legal actions")
        family_options = {group:[a for a in options if a in members]
                          for group,members in self.groups.items()}
        families = [g for g,items in family_options.items() if items]
        unseen_families=[f for f in families if self.group_count[f]==0]
        if unseen_families:
            family = rng.choice(unseen_families)
        elif rng.random()<self.epsilon:
            family = rng.choice(families)
        else:
            n=sum(self.group_count.values())
            def family_score(f):
                return (self.group_reward[f]/self.group_count[f] +
                        self.exploration*math.sqrt(math.log1p(n)/self.group_count[f]))
            family=max(families,key=lambda f:(family_score(f),-families.index(f)))
        candidates=family_options[family]
        unseen=[a for a in candidates if self.count[a]==0]
        if unseen:
            return rng.choice(unseen)
        if rng.random()<self.epsilon:
            return rng.choice(candidates)
        n=sum(self.count[a] for a in candidates)
        return max(candidates,key=lambda a:(
            self.total_reward[a]/self.count[a] +
            self.exploration*math.sqrt(math.log1p(n)/self.count[a]),
            -self.actions.index(a)))

    def update(self, action: str, reward: float, seconds: float = 0.0):
        if action not in self.count or not (math.isfinite(reward) and 0 <= reward <= 1):
            raise ValueError("Bad bandit update")
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Bad duration")
        self.count[action] += 1
        self.total_reward[action] += reward
        self.total_seconds[action] += seconds
        group=next(g for g,items in self.groups.items() if action in items)
        self.group_count[group] += 1
        self.group_reward[group] += reward

    def report(self):
        return {a:{"trials":self.count[a], "mean_reward":round(self.total_reward[a]/self.count[a],6)
                   if self.count[a] else None,
                   "seconds":round(self.total_seconds[a],6)} for a in self.actions}


class OnlineCostModel:
    """Conservative, data-local log-time surrogate with a fixed ridge prior.

    Predicts only fit time (not unmeasured native peak memory). Training data
    contain actual fit durations, not RMSE; no external test labels involved.
    """
    def __init__(self, minimum_observations=8):
        self.rows: list[tuple[list[float],float]] = []
        self.minimum_observations = minimum_observations

    @staticmethod
    def features(shape: Shape):
        return [1.0, math.log1p(shape.estimated_fits),
                shape.nodes/8, shape.wrappers/6,
                shape.depth/8, shape.base_families/6]

    def add(self, shape: Shape, seconds: float):
        if math.isfinite(seconds) and seconds > 0:
            self.rows.append((self.features(shape),math.log(max(.001,seconds))))

    def estimate(self, shape: Shape) -> float | None:
        if len(self.rows) < self.minimum_observations:
            return None
        X = np.asarray([x for x,_ in self.rows],float)
        y = np.asarray([v for _,v in self.rows],float)
        # Regularize shape coefficients, keep intercept data-driven.
        Xc=X.copy()
        Xc[:,1:]-=np.mean(X[:,1:],axis=0)
        mu=np.mean(X[:,1:],axis=0)
        regularizer=np.diag([.1, 4., 4., 4., 4., 4.])
        coef=np.linalg.solve(Xc.T @ Xc+regularizer,Xc.T @ y)
        x=np.asarray(self.features(shape))
        x[1:]-=mu
        return float(np.clip(math.exp(np.clip(x @ coef,-8,9)),.001,3600.0))


def contextual_action(rng: random.Random, diagnostics: dict | None,
                      actions: tuple[str,...]) -> str:
    """Weak, interpretable preference from a disjoint diagnostic holdout.

    The residual signals are not treated as ground truth. Exploration remains.
    """
    signals = diagnostics or {}
    lin=float(signals.get("linear",0.))
    nonlin=float(signals.get("nonlinear",0.))
    cut=float(signals.get("partition",0.))
    preference={a:1. for a in actions}
    for action in ("residual","tune"):
        if action in preference:preference[action] += 1.5*lin
    for action in ("deepen","feature","replace"):
        if action in preference:preference[action] += 2.0*nonlin
    for action in ("branch","merge","rewire"):
        if action in preference:preference[action] += 2.0*cut
    return rng.choices(list(actions),weights=list(preference.values()),k=1)[0]


def legal_growth_actions(spec: GraphSpec, cfg: GrowthConfig,
                         archive_count: int = 1) -> tuple[str,...]:
    """Cheap grammar feasibility check before an action is sampled.

    This prevents obvious no-op mutations, but does not guarantee that a legal
    mutation passes the complete graph validator or resource estimator.
    """
    g=spec.ancestors(spec.output)
    nodes=g.nodes
    scalar=[n for n in nodes if n.output_type=='regression.scalar']
    eligible=[]
    has_base=any(n.op in ('base','residual') for n in nodes)
    for action in SEARCH_ACTIONS:
        ok=True
        if action in ('residual','deepen','bag','boost'):
            ok=len(nodes)<cfg.max_nodes and bool(scalar)
        elif action=='branch':ok=len(nodes)+2<=cfg.max_nodes and bool(scalar)
        elif action=='feature':ok=len(nodes)+3<=cfg.max_nodes
        elif action=='merge':ok=len(nodes)<cfg.max_nodes and len(scalar)>=2
        elif action in ('tune','replace'):ok=has_base
        elif action=='rewire':
            ok=any(n.op=='base' and any(p.output_type=='regression.scalar' for p in nodes[:i])
                   for i,n in enumerate(nodes) if i>0)
        elif action=='prune':
            out=next(n for n in nodes if n.id==g.output)
            ok=bool(out.parents) and out.output_type=='regression.scalar'
        elif action=='wrapper_tune':ok=any(n.op in ('stack','blend','attention') for n in nodes)
        elif action=='optimizer':ok=any(n.op in ('base','residual') and n.kind in ('ridge','mlp') for n in nodes)
        elif action=='crossover':ok=archive_count>=2
        if ok:eligible.append(action)
    return tuple(eligible)


@dataclass(frozen=True)
class IntelligentConfig:
    growth: GrowthConfig = field(default_factory=lambda: GrowthConfig(
        rounds=4, proposals_per_round=4, max_evaluations=10, max_nodes=7,
        max_estimated_fits=34, n_folds=2, max_search_seconds=30,
        max_candidate_seconds=8, max_final_seconds=15,
        bases=("ridge","tree","extra_tree","mlp","hist_boost")))
    mode: str = "adaptive"  # random_growth | residual_growth | adaptive
    mutations: tuple[str, ...] = SEARCH_ACTIONS
    diagnostic_every: int = 2
    elite_parent_probability: float = .55
    use_cost_surrogate: bool = True
    max_predicted_candidate_seconds: float = 6.0
    exploratory_probability: float = .25
    initial_population: tuple[str, ...] = ("ridge",)
    share_leaf_fits: bool = False
    common_candidate_seed: bool = False
    parent_sampling: str = "uniform"   # uniform | quality_diversity
    leaf_cache_entries: int = 96
    legal_mutations: bool = False

    def __post_init__(self):
        if self.mode not in ("adaptive", "random_growth", "residual_growth"):
            raise ValueError("Unknown mode")
        if not self.mutations or any(a not in SEARCH_ACTIONS for a in self.mutations):
            raise ValueError("Unsupported mutations")
        if not 1 <= self.diagnostic_every or not 0 <= self.elite_parent_probability <= 1:
            raise ValueError("Invalid scheduling")
        if not 0 <= self.exploratory_probability <= 1:
            raise ValueError("Invalid exploration probabilities")
        if self.max_predicted_candidate_seconds <= 0:
            raise ValueError("Predicted budget must be positive")
        if self.parent_sampling not in ("uniform","quality_diversity"):
            raise ValueError("Unsupported parent sampling")
        if not isinstance(self.leaf_cache_entries,int) or self.leaf_cache_entries<1:
            raise ValueError("Invalid cache capacity")
        if self.share_leaf_fits and not self.common_candidate_seed:
            raise ValueError("Shared leaf fits need a graph-independent candidate seed")
        if not self.initial_population or any(k not in self.growth.bases for k in self.initial_population):
            raise ValueError("Initial seeds must be supported by growth.bases")


@dataclass
class IntelligentOutcome:
    model: GraphModel
    selected_spec: GraphSpec
    config: IntelligentConfig
    history: list[dict]
    archive: MapElites
    bandit: MutationBandit
    split_hash: str
    search_seconds: float
    refit_seconds: float
    full_evaluations: int
    stop_reason: str
    best_objective: float
    fit_cache_stats: dict | None = None

    def to_dict(self):
        cfg = asdict(self.config)
        return {"schema":"evoformer.intelligent_growth.v1","config":cfg,
                "selected_graph":self.selected_spec.to_dict(),
                "selected_hash":self.selected_spec.fingerprint(),
                "split_hash":self.split_hash,"search_seconds":self.search_seconds,
                "refit_seconds":self.refit_seconds,"full_evaluations":self.full_evaluations,
                "stop_reason":self.stop_reason,"best_objective":self.best_objective,
                "fit_cache":self.fit_cache_stats,
                "history":self.history,"archive":self.archive.rows(),
                "bandit":self.bandit.report(),
                "limitations":["Scalar IID regression only", "Repeated adaptive use of selection holdout",
                               "No cross-topology weight inheritance", "Surrogate predicts fit time, not peak native memory",
                               "Hard timeout requires GrowthConfig.isolated=True",
                               "External test labels are not accepted by this function"]}

    def save(self, path):
        with open(path,"w",encoding="utf8") as fh:
            json.dump(self.to_dict(),fh,ensure_ascii=False,indent=2)


def intelligent_grow_graph(X, y, *, config: IntelligentConfig | None = None,
                           initial: GraphSpec | None = None) -> IntelligentOutcome:
    """Joint fitting/structural improvement on development data only.

    Scores candidates on a fixed, selection-only validation partition. A
    disjoint diagnostic partition can guide mutations. Output graph is finally
    refit on ALL supplied development rows, never on an external test set.
    """
    cfg = config or IntelligentConfig()
    g = cfg.growth
    if cfg.share_leaf_fits and g.isolated:
        raise ValueError("In-process leaf cache cannot be shared in isolated mode")
    X, y = np.asarray(X,float),np.asarray(y,float)
    if X.ndim!=2 or y.ndim!=1 or len(y)!=len(X) or len(y)<80 or X.shape[1]<1:
        raise ValueError("Expected >=80 paired observations, 2D X, 1D y")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("Nonfinite observations")
    core, diag_ix, val_ix, work = _split(X,y,g)
    digest=hashlib.sha256(core.astype('<i8').tobytes()+b'|'+diag_ix.astype('<i8').tobytes()+b'|'+val_ix.astype('<i8').tobytes()).hexdigest()
    scale=max(float(np.std(y[work])),1e-8)
    rng=random.Random(g.random_state)
    champion=initial or GraphSpec((GraphNode("root0","base",kind="ridge",params={"alpha":1.}),),"root0")
    archive=MapElites()
    bandit=MutationBandit(cfg.mutations,epsilon=cfg.exploratory_probability)
    cost=OnlineCostModel()
    fit_cache=(LeafFitCache(cfg.leaf_cache_entries) if cfg.share_leaf_fits else None)
    # Graph-independent random seed enables exact fitted-leaf reuse across
    # candidates *only* when each node, training matrix and labels also match.
    candidate_seed=(derive_seed(g.random_state,"candidate-common")
                    if cfg.common_candidate_seed else None)
    history=[]
    evaluated={}
    seen_structures=set()
    first=time.perf_counter()
    count=0
    failures=0
    current_best=None
    reason="rounds_exhausted"

    def objective(err, shape, seconds):
        return float(err/scale + g.selection_complexity*math.log1p(shape.estimated_fits)
                     +g.selection_time*seconds)

    def eval_candidate(spec, action, parent_hash, round_idx):
        nonlocal count, failures
        key=spec.fingerprint()
        semantic=architecture_signature(spec)
        if key in evaluated or semantic in seen_structures:
            return None
        shape=describe(spec,g.n_folds)
        if shape.nodes>g.max_nodes or shape.estimated_fits>g.max_estimated_fits:
            return None
        predicted=cost.estimate(shape) if cfg.use_cost_surrogate else None
        if predicted is not None and predicted>cfg.max_predicted_candidate_seconds:
            history.append({"round":round_idx,"action":action,"hash":key,
                            "status":"skip_predicted_cost","estimated_seconds":predicted,
                            "shape":asdict(shape)})
            return None
        start=time.perf_counter()
        count+=1
        try:
            if g.isolated:
                from .isolation import ResourceLimits, evaluate_isolated
                result=evaluate_isolated(spec,X[work],y[work],X[val_ix],y[val_ix],
                                         seed=candidate_seed if candidate_seed is not None else derive_seed(g.random_state,"candidate",key),
                                         n_folds=g.n_folds,
                                         limits=ResourceLimits(seconds=g.max_candidate_seconds,
                                                               rss_mib=g.max_rss_mib,start_method=g.start_method))
                if result.status!="ok":
                    raise RuntimeError(f"{result.status}: {result.error}")
                err=float(result.metrics["rmse"])
                elapsed=float(result.elapsed_seconds)
            else:
                with threadpool_limits(limits=1):
                    model=GraphModel(spec,random_state=candidate_seed if candidate_seed is not None else derive_seed(g.random_state,"candidate",key),
                                     n_folds=g.n_folds,fit_cache=fit_cache)
                    model.fit(X[work],y[work])
                    predictions=model.predict(X[val_ix])
                err=float(np.sqrt(np.mean((predictions-y[val_ix])**2)))
                elapsed=time.perf_counter()-start
            if not math.isfinite(err):
                raise ValueError("Nonfinite validation score")
            cost.add(shape, elapsed)
            value=objective(err,shape,elapsed)
            elite=Elite(spec,value,err,elapsed,action,parent_hash,shape)
            row={"round":round_idx,"hash":key,"parent_hash":parent_hash,
                 "action":action,"status":"ok","rmse":err,"objective":value,
                 "seconds":elapsed,"predicted_seconds":predicted,
                 "shape":asdict(shape),"cell":list(shape.cell)}
            evaluated[key]=elite
            seen_structures.add(semantic)
            history.append(row)
            return elite
        except Exception as exc:
            failures+=1
            history.append({"round":round_idx,"hash":key,"parent_hash":parent_hash,
                            "action":action,"status":"failed","reason":f"{type(exc).__name__}: {exc}"[:240],
                            "seconds":time.perf_counter()-start,"shape":asdict(shape)})
            return None

    baseline=eval_candidate(champion,"initial","",0)
    if baseline is None:
        raise RuntimeError("Initial graph failed")
    archive.add(baseline)
    current_best=baseline
    if initial is None:
        # Diverse roots are charged against the SAME evaluation budget.
        for kind in cfg.initial_population:
            if count>=g.max_evaluations or time.perf_counter()-first>=g.max_search_seconds:
                break
            if kind=="ridge":
                continue  # initial Ridge baseline already counted
            spec=GraphSpec((GraphNode("root0","base",kind=kind,
                                       params=_param(kind,rng)),),"root0")
            candidate=eval_candidate(spec,"seed",champion.fingerprint(),0)
            if candidate is None:continue
            archive.add(candidate)
            if candidate.objective+g.minimum_improvement<current_best.objective:
                current_best=candidate
    for round_idx in range(1,g.rounds+1):
        if count>=g.max_evaluations:
            reason="evaluation_budget";break
        if time.perf_counter()-first>=g.max_search_seconds:
            reason="wall_budget";break
        # Diagnostics are performed using disjoint core -> diagnostic holdout.
        diagnostics=None
        if cfg.mode in ("adaptive","residual_growth") and (round_idx-1)%cfg.diagnostic_every==0:
            try:
                with threadpool_limits(limits=1):
                    diagnostic_model=GraphModel(current_best.spec,
                        random_state=derive_seed(g.random_state,"diag",current_best.spec.fingerprint()),n_folds=g.n_folds)
                    diagnostic_model.fit(X[core],y[core])
                    resid=y[diag_ix]-diagnostic_model.predict(X[diag_ix])
                diagnostics=residual_diagnostics(X[diag_ix],resid)
            except Exception as exc:
                diagnostics={"failure":str(exc)[:180]}
        for _ in range(g.proposals_per_round):
            if count>=g.max_evaluations:
                reason="evaluation_budget";break
            if time.perf_counter()-first>=g.max_search_seconds:
                reason="wall_budget";break
            # No symmetry or predetermined branch count; different cells provide parents.
            if rng.random()<cfg.elite_parent_probability and archive.cells:
                if cfg.parent_sampling=="quality_diversity" and len(archive.cells)>1:
                    elites=list(archive.cells.values())
                    # Morphological distance and validation quality are balanced.
                    scores=np.asarray([e.objective for e in elites],float)
                    spread=max(float(np.std(scores)),.02)
                    scores=np.exp(-np.clip((scores-scores.min())/spread,0,10))
                    nov=np.asarray([novelty(e.shape,[z.shape for z in elites if z is not e])
                                    for e in elites],float)
                    nov=nov/(nov.max()+1e-12)
                    weights=scores*(.45+.55*nov)+.025
                    parent=rng.choices(elites,weights=weights,k=1)[0]
                else:
                    parent=archive.sample(rng)
            else:
                parent=current_best
            allowed=(tuple(a for a in cfg.mutations if a in legal_growth_actions(parent.spec,g,len(archive.cells)))
                     if cfg.legal_mutations else cfg.mutations)
            if not allowed:
                continue
            if cfg.mode=="adaptive":
                action=(contextual_action(rng,diagnostics,allowed)
                        if diagnostics and rng.random()<.30 else bandit.choose(rng,legal=allowed))
            elif cfg.mode=="residual_growth":
                action=contextual_action(rng,diagnostics,allowed)
            else:
                action=rng.choice(allowed)
            try:
                trial,_=mutate(parent.spec,rng,cfg=g,
                               diagnostics=diagnostics if cfg.mode!="random_growth" else None,
                               arm="guided" if cfg.mode!="random_growth" else "random",
                               archive=[e.spec for e in archive.cells.values()],action=action)
            except (ValueError,TypeError) as exc:
                if cfg.mode=="adaptive":
                    bandit.update(action,0.0,0.0)
                continue
            if trial.fingerprint()==parent.spec.fingerprint():
                if cfg.mode=="adaptive":
                    bandit.update(action,0.0,0.0)
                continue
            existing=(trial.fingerprint() in evaluated or
                      architecture_signature(trial) in seen_structures)
            if existing:
                if cfg.mode=="adaptive":bandit.update(action,0.0,0.0)
                continue
            candidate=eval_candidate(trial,action,parent.spec.fingerprint(),round_idx)
            if candidate is None:
                if cfg.mode=="adaptive":bandit.update(action,0.0,0.0)
                continue
            new_cell=candidate.shape.cell not in archive.cells
            accepted=archive.add(candidate)
            improvement=max(0.0,(parent.objective-candidate.objective))
            reward=min(1.0, math.tanh(5*improvement) + (.06 if new_cell else 0.0))
            reward/=max(1.0,math.log1p(candidate.seconds)*.5)
            if cfg.mode=="adaptive":bandit.update(action,reward,candidate.seconds)
            history[-1]["new_cell"]=bool(new_cell)
            history[-1]["archive_accepted"]=bool(accepted)
            history[-1]["relative_parent_gain"]=float(parent.objective-candidate.objective)
            history[-1]["novelty"]=novelty(candidate.shape,[e.shape for e in archive.cells.values()
                                                if e.spec.fingerprint()!=candidate.spec.fingerprint()])
            if candidate.objective+g.minimum_improvement < current_best.objective:
                current_best=candidate
        # Do not stop early on stagnation: diversity may need non-improving phases.
    search_seconds=time.perf_counter()-first
    start=time.perf_counter()
    from .isolation import ResourceLimits,fit_graph_isolated
    if g.isolated:
        # Refit against all supplied development rows, not external test labels.
        options=[current_best]+sorted((e for e in archive.cells.values()
                                       if e.spec.fingerprint()!=current_best.spec.fingerprint()),
                                      key=lambda e:e.objective)
        model=None
        for e in options:
            try:
                model,_=fit_graph_isolated(e.spec,X,y,
                    seed=derive_seed(g.random_state,"final",e.spec.fingerprint()),n_folds=g.n_folds,
                    limits=ResourceLimits(seconds=g.max_final_seconds,rss_mib=g.max_rss_mib,
                                          start_method=g.start_method))
                current_best=e
                break
            except (TimeoutError,MemoryError,RuntimeError):
                continue
        if model is None:
            raise RuntimeError("No validated graph can be refitted within resources")
    else:
        with threadpool_limits(limits=1):
            model=GraphModel(current_best.spec,
                    random_state=derive_seed(g.random_state,"final",current_best.spec.fingerprint()),
                    n_folds=g.n_folds).fit(X,y)
    refit_seconds=time.perf_counter()-start
    return IntelligentOutcome(model,current_best.spec,cfg,history,archive,bandit,
                              digest,search_seconds,refit_seconds,count,reason,current_best.objective,
                              fit_cache.stats() if fit_cache is not None else None)
