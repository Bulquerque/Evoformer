import numpy as np
import pytest
from sklearn.datasets import make_regression
from evoformer import (BASE_CATALOG, WRAPPER_CATALOG, Base, Wrap,
                     catalog_summary, analyze_spec, recommend_spec, training_plan,
                     EvoformerModel, EvoformerRegressor, SearchConfig)


def test_catalog_counts_and_semantics():
    summary = catalog_summary()["counts"]
    assert summary == {"bases": 39, "elementary": 31, "opaque_composite": 8, "wrappers": 13}
    assert BASE_CATALOG["forest"].granularity == "opaque_composite"
    assert BASE_CATALOG["tree"].granularity == "elementary"
    assert WRAPPER_CATALOG["stack"].needs_oof is True
    assert WRAPPER_CATALOG["boost"].needs_oof is False


def test_nested_planning_and_preflight():
    spec = Wrap("stack", (
        Wrap("bag", (Base("extra_tree"),), {"n_estimators": 5}),
        Wrap("boost", (Base("ridge", optimizer="gradient_descent"),), {"n_estimators": 3}),
    ))
    report = analyze_spec(spec, n_samples=160, max_estimated_fits=5)
    assert report.oof_wrappers == 1
    assert "linear" in report.base_families and "tree" in report.base_families
    assert not report.ready
    assert report.estimated_base_fits > 5
    steps = training_plan(spec)
    assert [r.kind for r in steps] == ["stack", "bag", "extra_tree", "boost", "ridge"]
    assert steps[-1].optimizer == "gradient_descent"
    assert steps[0].requires_oof
    assert report.to_dict()["ready"] is False


def test_warnings_and_duplicates():
    dup = Wrap("average", (Base("ridge"), Base("ridge")))
    assert any("identical child" in w for w in analyze_spec(dup).warnings)
    expensive = Wrap("bag", (Base("forest"),))
    assert any("forest" in w for w in analyze_spec(expensive).warnings)


@pytest.mark.parametrize("n,budget,expected", [
    (12, "balanced", "average"), (120, "balanced", "blend"),
    (600, "balanced", "stack"), (600, "explore", "gate"),
    (600, "fast", "average")])
def test_safe_recipes(n, budget, expected):
    rec = recommend_spec(n, budget=budget)
    assert isinstance(rec, Wrap) and rec.kind == expected
    assert len(analyze_spec(rec).base_families) == 3


def test_small_regression_auto_recipe_fit():
    X, y = make_regression(n_samples=90, n_features=4, noise=0.5, random_state=14)
    spec = recommend_spec(len(y), budget="balanced", base_kinds=("ridge", "extra_tree"))
    model = EvoformerModel(spec, random_state=6).fit(X[:70], y[:70])
    assert np.isfinite(model.predict(X[70:])).all()
    assert model.analysis().ready


def test_resource_cap_skips_not_executed():
    X, y = make_regression(n_samples=74, n_features=3, random_state=10)
    cfg = SearchConfig(population_size=6, generations=2, max_depth=3, max_nodes=8,
                       base_kinds=("ridge", "tree", "extra_tree"),
                       wrapper_kinds=("average", "bag", "stack", "boost"),
                       max_estimated_fits=2, fit_cost_penalty=0.01, random_state=8)
    model = EvoformerRegressor(cfg).fit(X, y)
    report = model.report()["leaderboard"]
    assert any("Static cost cap exceeded" in (x["error"] or "") for x in report)
    assert all(x["estimated_fit_calls"] <= 2 for x in report if np.isfinite(x["score"]))
    assert model.analysis(max_estimated_fits=2).ready
    assert np.isfinite(model.predict(X[:5])).all()
