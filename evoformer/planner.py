"""Explainable fitted-program plan separate from prediction topology.

This is a *declarative* plan for understanding/inspection.  RuntimeNode is
still the training executor; it has not been replaced with an arbitrary DAG VM.
"""
from __future__ import annotations
from dataclasses import dataclass
from .catalog import BASE_CATALOG, WRAPPER_CATALOG
from .specs import Base, Spec


@dataclass(frozen=True)
class PlanStep:
    path: str
    node_type: str
    kind: str
    training: str
    inference: str
    optimizer: str | None
    requires_oof: bool
    output: str = "regression.scalar"

    def to_dict(self) -> dict:
        return vars(self).copy()


def training_plan(spec: Spec) -> tuple[PlanStep, ...]:
    """Tree walk; a wrapper's training plan may refit children multiple times."""
    rows: list[PlanStep] = []

    def rec(node: Spec, path: str):
        if isinstance(node, Base):
            meta = BASE_CATALOG[node.kind]
            rows.append(PlanStep(path, "base", node.kind, meta.train_mechanism,
                                 "predict_scalar", node.optimizer, False))
        else:
            meta = WRAPPER_CATALOG[node.kind]
            rows.append(PlanStep(path, "wrapper", node.kind, meta.fitting,
                                 meta.inference, None, meta.needs_oof))
            for i, child in enumerate(node.children):
                rec(child, f"{path}.{i}")

    rec(spec, "root")
    return tuple(rows)
