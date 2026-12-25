"""Type-safe local graph morphogenesis for scalar regression DAGs.

This module supplies operations absent from v2.0: insert a residual correction
*inside* an existing path, or graft a parallel expert onto an intermediate
node. It also analyzes per-node held-out errors to propose insertion sites.

The diagnostics may ONLY be computed on a dedicated diagnostic partition.
Candidate selection must use a separate validation partition; test labels are
never inputs to this module during search.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import random
import numpy as np

from .graph import GraphSpec, GraphNode
from .growth import _param, suggested_base


def scalar_nodes(spec: GraphSpec) -> tuple[str, ...]:
    return tuple(node.id for node in spec.ancestors(spec.output).nodes
                 if node.output_type == 'regression.scalar')


def _fresh_id(spec: GraphSpec, prefix: str) -> str:
    taken={node.id for node in spec.nodes}
    for i in range(1000):
        s=f'{prefix}_{i}'
        if s not in taken:
            return s
    raise ValueError('No free node IDs')


def _splice_after(spec: GraphSpec, target: str, added: tuple[GraphNode, ...], output: str) -> GraphSpec:
    """Insert nodes immediately AFTER target, then redirect old consumers.

    Rewires only edges which existed before the insertion, avoiding accidental
    cycles or references from the newly inserted correction back to itself.
    """
    old=spec.ancestors(spec.output)
    seen={n.id for n in old.nodes}
    if target not in seen or any(n.id in seen for n in added):
        raise ValueError('Insertion target missing or duplicate node ID')
    new_nodes=[]
    for node in old.nodes:
        if target in node.parents:  # all old consumers use the new subgraph output
            node=replace(node,parents=tuple(output if p==target else p for p in node.parents))
        new_nodes.append(node)
        if node.id==target:
            new_nodes.extend(added)
    new_output=output if old.output==target else old.output
    return GraphSpec(tuple(new_nodes),new_output).ancestors(new_output)


def insert_local_residual(spec: GraphSpec, target: str, kind: str, params: dict) -> GraphSpec:
    """Patch a scalar node with a residual corrective learner at that site."""
    if target not in scalar_nodes(spec):
        raise ValueError('Residual insertions need a reachable scalar target')
    ident=_fresh_id(spec,'correct')
    addition=GraphNode(ident,'residual',parents=(target,),kind=kind,params=params)
    return _splice_after(spec,target,(addition,),ident)


def insert_parallel_expert(spec: GraphSpec, target: str, kind: str, params: dict,
                           *, combiner: str='mean') -> GraphSpec:
    """Insert a fresh raw-X expert beside one intermediate prediction.

    The new expert and target are joined; descendants previously consuming the
    target now consume the combined prediction. It does not clone or refit a
    hidden superclass of GraphModel: compilation handles the dependency plan.
    """
    if target not in scalar_nodes(spec):
        raise ValueError('Parallel insertion needs a reachable scalar target')
    if combiner not in ('mean','stack','blend'):
        raise ValueError('Invalid local combiner')
    expert=_fresh_id(spec,'expert')
    join=_fresh_id(GraphSpec(spec.nodes+(GraphNode(expert,'base',kind=kind,params=params),),spec.output),'graft')
    addition=(GraphNode(expert,'base',kind=kind,params=params),
              GraphNode(join,combiner,parents=(target,expert)))
    return _splice_after(spec,target,addition,join)


def node_error_diagnostics(values: dict[str,np.ndarray], y: np.ndarray, *,
                           output_id: str) -> dict[str,float]:
    """Heuristic node-local failure scores on independent diagnostic rows.

    Combined score rewards shared systematic error and a distinct prediction
    surface. It is NOT a causal estimator of node importance and cannot be used
    as validation evidence for accepting a mutation.
    """
    y=np.asarray(y,float).reshape(-1)
    if output_id not in values or not np.isfinite(y).all():
        raise ValueError('Missing output predictions or invalid targets')
    target=np.asarray(values[output_id],float).reshape(-1)
    if len(target)!=len(y) or not np.isfinite(target).all():
        raise ValueError('Diagnostic output must align with y')
    residual=y-target
    scale=max(float(np.std(y)),1e-12)
    rstd=max(float(np.std(residual)),1e-12)
    scores={}
    for name, val in values.items():
        z=np.asarray(val,float)
        if z.ndim!=1 or z.shape!=y.shape or not np.isfinite(z).all():
            continue  # feature nodes are not scalar mutation sites
        node_error=y-z
        std=float(np.std(node_error))
        assoc=(float(abs(np.mean((node_error-node_error.mean())*(residual-residual.mean()))/(std*rstd)))
               if std>1e-10 else 0.)
        difference=min(2.,float(np.sqrt(np.mean((z-target)**2))/scale))
        scores[name]=float(.75*min(1.,assoc)+.25*difference)
    return scores


def select_local_site(spec: GraphSpec, scores: dict[str,float], rng: random.Random,
                      *, exploration: float=.20, empty_fallback: str='uniform') -> str:
    if not 0 <= exploration <= 1:
        raise ValueError('Exploration must be a probability')
    if empty_fallback not in ('uniform','legacy_first'):
        raise ValueError('Unknown empty-score fallback')
    choices=scalar_nodes(spec)
    if not choices:
        raise ValueError('No scalar sites')
    if rng.random()<exploration:
        return rng.choice(choices)
    # Previously, scores={} silently selected the first node on every
    # non-exploration call. That biased mutations from archive parents whose
    # diagnostics were computed on another architecture.
    if not any(n in scores for n in choices) and empty_fallback=='uniform':
        return rng.choice(choices)
    # Preserve the option of acting on the output node. Missing scores occur
    # when the parent was taken from the archive instead of current champion.
    candidates=[(float(scores.get(n,-1.)),n) for n in choices]
    return max(candidates,key=lambda item:(item[0],-choices.index(item[1])))[1]


def propose_local_mutation(spec: GraphSpec, rng: random.Random,
                           *, action: str, bases: tuple[str,...],
                           scores: dict[str,float]|None=None,
                           exploration:float=.20,
                           empty_fallback: str='uniform',
                           forced_site: str|None=None) -> tuple[GraphSpec,str]:
    """Return (new graph, chosen node) for a local structural mutation."""
    if action not in ('splice_residual','parallel_graft'):
        raise ValueError('Unsupported local mutation')
    if forced_site is not None and forced_site not in scalar_nodes(spec):
        raise ValueError('Forced site must be reachable and scalar')
    target=(forced_site if forced_site is not None else
            select_local_site(spec,scores or {},rng,exploration=exploration,
                              empty_fallback=empty_fallback))
    # The action remains stochastic even with node-local diagnostics; the
    # controller does not impose a deterministic, symmetric branch pattern.
    kind=rng.choice(tuple(bases))
    params=_param(kind,rng)
    if action=='splice_residual':
        return insert_local_residual(spec,target,kind,params),target
    return insert_parallel_expert(spec,target,kind,params,
                                  combiner=rng.choice(('mean','blend','stack'))),target
