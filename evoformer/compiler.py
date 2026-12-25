"""Typed inference/training plan for the existing Evoformer scalar-regression DAG.

This compiler does not pretend to support arbitrary tensor graphs: its types
match the actual GraphModel runtime. Training steps document exactly which
parents require out-of-fold predictions before supervised learning.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .graph import GraphSpec, estimated_graph_fits

_SUPERVISED = frozenset({'base', 'residual', 'stack', 'blend', 'attention', 'bag', 'boost'})
_OOF_INPUTS = frozenset({'base', 'residual', 'stack', 'blend', 'attention'})


@dataclass(frozen=True)
class TypedPort:
    name: str
    type: str
    shape: str


@dataclass(frozen=True)
class TrainingStep:
    node_id: str
    op: str
    output: TypedPort
    parents: tuple[str, ...]
    input_types: tuple[str, ...]
    supervised: bool
    out_of_fold_parents: tuple[str, ...]
    requires_targets: bool
    source_data: str = 'development_only'


@dataclass(frozen=True)
class CompiledGraph:
    inference: tuple[TrainingStep, ...]
    training: tuple[TrainingStep, ...]
    dependencies: dict[str, tuple[str, ...]]
    refit_estimate: int
    spec_hash: str
    output_node: str

    def descendants(self, changed: str) -> tuple[str, ...]:
        """Transitive invalidation for any modified node/subgraph."""
        if changed not in self.dependencies:
            raise KeyError(changed)
        affected = {changed}
        for step in self.inference:
            if any(p in affected for p in step.parents):
                affected.add(step.node_id)
        return tuple(step.node_id for step in self.inference if step.node_id in affected)

    def to_dict(self) -> dict[str, Any]:
        return {
            'schema': 'evoformer.compiled_graph.v2',
            'inference': [asdict(step) for step in self.inference],
            'training': [asdict(step) for step in self.training],
            'dependencies': {k: list(v) for k,v in self.dependencies.items()},
            'refit_estimate': self.refit_estimate,
            'spec_hash': self.spec_hash,
            'output_node': self.output_node,
        }


def compile_graph(spec: GraphSpec, *, n_folds: int = 2,
                  strict_reachable: bool = False,
                  require_scalar_output: bool = True) -> CompiledGraph:
    if not isinstance(spec, GraphSpec):
        raise TypeError('Expected a GraphSpec')
    if n_folds < 2:
        raise ValueError('At least two OOF folds required')
    ancestors = spec.ancestors(spec.output)
    if strict_reachable and len(ancestors.nodes) != len(spec.nodes):
        raise ValueError('Unreachable nodes must be removed before compilation')
    if require_scalar_output and next(n for n in ancestors.nodes if n.id == ancestors.output).output_type != 'regression.scalar':
        raise ValueError('Prediction head must output regression.scalar')
    registry = {n.id: n for n in ancestors.nodes}
    steps = []
    deps = {}
    for node in ancestors.nodes:
        inputs = tuple(registry[p].output_type for p in node.parents)
        if node.op in ('mean','stack','attention','blend','residual','bag','boost'):
            if any(t != 'regression.scalar' for t in inputs):
                raise ValueError('Combiner requires scalar parents')
        if node.op == 'feature' and any(t != 'features.matrix' for t in inputs):
            raise ValueError('Feature transform requires feature parents')
        supervised = node.op in _SUPERVISED
        oof = node.parents if node.op in _OOF_INPUTS else ()
        # A base with only raw X has no OOF dependency, even though it consumes y.
        port = TypedPort(node.id, node.output_type,
                         '(n, d)' if node.output_type == 'features.matrix' else '(n,)')
        steps.append(TrainingStep(node.id,node.op,port,node.parents,inputs,
                                  supervised,tuple(oof),supervised))
        deps[node.id] = tuple(node.parents)
    compiled = CompiledGraph(tuple(steps),tuple(steps),deps,
                             estimated_graph_fits(ancestors,n_folds),
                             ancestors.fingerprint(),ancestors.output)
    return compiled


def dead_code_elimination(spec: GraphSpec) -> GraphSpec:
    """The only universally-safe rewrite: remove unreachable nodes."""
    return spec.ancestors(spec.output)
