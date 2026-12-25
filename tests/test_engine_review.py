"""Regression tests for reachable graph execution and input validation."""

import numpy as np
import pytest

from evoformer import GraphModel, GraphNode, GraphSpec, MorphogenesisConfig
from evoformer.calibrated_guidance import calibrated_residual_guidance


def test_unreachable_nodes_are_not_fitted_or_predicted(monkeypatch):
    import evoformer.graph as graph

    original = graph.build_base

    def build_checked(base, *args, **kwargs):
        assert base.kind != "tree", "unreachable node was fitted"
        return original(base, *args, **kwargs)

    monkeypatch.setattr(graph, "build_base", build_checked)
    spec = GraphSpec((
        GraphNode("unused", "base", kind="tree"),
        GraphNode("output", "base", kind="ridge"),
    ), "output")
    X = np.arange(40, dtype=float).reshape(20, 2)
    model = GraphModel(spec).fit(X, X[:, 0])
    assert set(model.predict_nodes(X)) == {"output"}
    assert np.all(np.isfinite(model.predict(X)))


@pytest.mark.parametrize("field", [
    "objective_complexity", "objective_latency", "min_functional_distance",
])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_invalid_search_penalties_are_rejected(field, value):
    with pytest.raises(ValueError):
        MorphogenesisConfig(**{field: value})


def test_calibration_requires_a_feature_and_integer_permutation_count():
    with pytest.raises(ValueError, match="at least one feature"):
        calibrated_residual_guidance(np.empty((12, 0)), np.arange(12), seed=1)
    with pytest.raises(ValueError, match="permutations"):
        calibrated_residual_guidance(np.ones((12, 1)), np.arange(12),
                                     seed=1, permutations=True)
