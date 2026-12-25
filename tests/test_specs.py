import pytest
from evoformer import Base, Wrap, from_dict, depth, node_count, pretty
from evoformer.specs import fingerprint


def test_round_trip_and_nested_counts():
    spec = Wrap("stack", (
        Wrap("boost", (Base("extra_tree", {"max_depth": 3}),), {"n_estimators": 2}),
        Wrap("average", (Base("ridge", {"alpha": 1.5}, "gradient_descent"), Base("neuron"))),
    ))
    assert from_dict(spec.to_dict()) == spec
    assert node_count(spec) == 6
    assert depth(spec) == 3
    assert "gradient_descent" in pretty(spec)
    assert fingerprint(spec) == fingerprint(from_dict(spec.to_dict()))


@pytest.mark.parametrize("bad", [
    lambda: Base("nonexistent"),
    lambda: Base("ridge", {"foo": 1}),
    lambda: Base("tree", optimizer="adam"),
    lambda: Wrap("bag", (Base("tree"), Base("ridge"))),
    lambda: Wrap("stack", (Base("tree"),), {}),
    lambda: Wrap("boost", (Base("ridge"),), {"n_estimators": -1}),
    lambda: Wrap("bag", (Base("tree"),), {"sample_fraction": 1.1}),
])

def test_invalid_rejected(bad):
    with pytest.raises((ValueError, TypeError)):
        bad()


def test_fit_count_accounts_for_nested_training():
    from evoformer import estimated_fits
    a = Wrap("stack", (Base("ridge"), Wrap("bag", (Base("tree"),), {"n_estimators": 3})), {"n_folds": 3})
    assert estimated_fits(a) == 1 + 4*(1 + 3)
