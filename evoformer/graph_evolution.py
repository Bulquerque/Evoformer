"""Safe typed-DAG architecture mutations with shared fitted nodes.

The graph grammar is an *inference* DAG. Supervised parents use cross-fitted
outputs for downstream fit to avoid in-sample leakage. Mutation never alters
input data, labels, or already-fitted parameters.
"""
from __future__ import annotations

from dataclasses import replace
import numpy as np

from .graph import GraphNode, GraphSpec, FEATURE_METHODS

DEFAULT_BASES = ('ridge', 'tree', 'extra_tree', 'knn', 'hist_boost', 'pca_ridge', 'cluster_ridge')
DEFAULT_FEATURES = ('standard','pca','fourier','rbf','polynomial','cluster_distance')
DEFAULT_COMBINERS = ('mean', 'stack', 'attention')


def graph_seed(seed=42):
    """An intentionally shared ridge node feeding two independent pathways."""
    return GraphSpec((
        GraphNode('base0','base',kind='ridge'),
        GraphNode('feat0','feature',kind='standard'),
        GraphNode('base1','base',parents=('feat0',),kind='tree', params={'max_depth':3}),
        GraphNode('blend0','mean',parents=('base0','base1')),
    ), 'blend0')


def _new_id(nodes, prefix):
    existing = {n.id for n in nodes}
    i = 0
    while f'{prefix}{i}' in existing:
        i += 1
    return f'{prefix}{i}'


def mutate_graph(spec: GraphSpec, rng, *, max_nodes=12, bases=DEFAULT_BASES):
    """Mutation preserves acyclic topological order and typed parent connections.

    Operators: replace base family, mutate regression tree depth, add shared
    child branch, append feature + specialist, change aggregator, prune output.
    """
    if not isinstance(spec, GraphSpec):
        raise TypeError('mutate_graph requires GraphSpec')
    rng = np.random.default_rng(rng) if not isinstance(rng, np.random.Generator) else rng
    nodes = list(spec.nodes)
    by_id = {n.id:n for n in nodes}
    acts = ['replace', 'tune', 'operator']
    if any(n.op in ('base','feature') and n.parents for n in nodes):
        acts.append('switch_input')
    if len(nodes) + 2 <= max_nodes and len(nodes) < 40:
        acts += ['branch', 'specialist']
    out = by_id[spec.output]
    if out.op in DEFAULT_COMBINERS:
        acts += ['prune']
    action = rng.choice(acts)
    output = spec.output
    if action == 'replace':
        choices = [i for i,n in enumerate(nodes) if n.op=='base']
        if choices:
            i = int(rng.choice(choices))
            choices_kind = [x for x in bases if x != nodes[i].kind]
            if choices_kind:
                nodes[i] = replace(nodes[i],kind=str(rng.choice(choices_kind)), params={}, optimizer='auto')
    elif action == 'tune':
        choices = [i for i,n in enumerate(nodes) if n.op == 'base' and n.kind in ('ridge','tree','extra_tree','knn','pca_ridge')]
        if choices:
            i = int(rng.choice(choices))
            n=nodes[i]
            params = ({'alpha': float(rng.choice([.01,.1,1.,10.]))} if n.kind in ('ridge','pca_ridge') else
                      {'max_depth': int(rng.choice([2,3,4,6]))} if n.kind in ('tree','extra_tree') else
                      {'n_neighbors': int(rng.choice([2,3,5,7]))})
            nodes[i]=replace(n,params=params)
    elif action == 'operator':
        choices = [i for i,n in enumerate(nodes) if n.op in DEFAULT_COMBINERS]
        if choices:
            i = int(rng.choice(choices))
            nodes[i]=replace(nodes[i],op=str(rng.choice([x for x in DEFAULT_COMBINERS if x != nodes[i].op])), params={})
    elif action == 'switch_input':
        choices=[i for i,n in enumerate(nodes) if n.op in ('base','feature') and n.parents]
        if choices:
            i=int(rng.choice(choices))
            nodes[i]=replace(nodes[i],input_mode='parents_only' if nodes[i].input_mode=='concat' else 'concat')
    elif action == 'branch':
        # Reuse the same current output in a new wrapper; shared nodes stay single fitted instances.
        if out.output_type=='regression.scalar':
            newbase = _new_id(nodes, 'base')
            nodes.append(GraphNode(newbase,'base',kind=str(rng.choice(bases))))
            newop = _new_id(nodes,'merge')
            nodes.append(GraphNode(newop, str(rng.choice(DEFAULT_COMBINERS)),parents=(spec.output,newbase)))
            output=newop
    elif action == 'specialist':
        if out.output_type=='regression.scalar':
            fname=_new_id(nodes,'feature')
            nodes.append(GraphNode(fname,'feature',kind=str(rng.choice(DEFAULT_FEATURES))))
            bname=_new_id(nodes,'base')
            nodes.append(GraphNode(bname,'base',parents=(fname,),kind=str(rng.choice(bases))))
            # May need a third node: only allow when within budget.
            if len(nodes)+1 <= max_nodes:
                join=_new_id(nodes,'join')
                nodes.append(GraphNode(join,'mean',parents=(spec.output,bname)))
                output=join
            else:
                # Do not leave dangling nodes that cost training without influencing output.
                nodes=nodes[:-2]
    elif action == 'prune':
        output = str(rng.choice(out.parents))
        # Keep the graph as the reachable dependency subgraph only.
        return GraphSpec(tuple(nodes),output).ancestors(output)
    return GraphSpec(tuple(nodes),output)


def propose_graphs(n=24, *, seed=42, max_nodes=10, include_attention=True):
    """Deterministic, label-free frozen pool of structurally distinct DAGs."""
    if n < 1 or max_nodes < 4:
        raise ValueError('n>=1 and max_nodes>=4 required')
    rng = np.random.default_rng(seed)
    start=graph_seed(seed)
    bank={start.fingerprint():start}
    attempts=0
    while len(bank)<n and attempts<n*300:
        attempts+=1
        parent=list(bank.values())[int(rng.integers(len(bank)))]
        child=mutate_graph(parent,rng,max_nodes=max_nodes)
        if not include_attention and any(node.op=='attention' for node in child.nodes):
            continue
        bank[child.fingerprint()]=child
    if len(bank)<n:
        raise RuntimeError(f'Only {len(bank)} unique graph candidates found')
    return tuple(bank.values())[:n]
