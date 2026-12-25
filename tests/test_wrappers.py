import numpy as np
import pytest
from evoformer import Base, Wrap, EvoformerModel
from evoformer.runtime import _oof

rng = np.random.default_rng(101)
X = rng.normal(size=(90, 5))
y = X[:,0]**2 + X[:,1] - X[:,2]*X[:,3] + rng.normal(size=90)*0.1


@pytest.mark.parametrize("kind", ["average", "blend", "stack", "gate", "bag", "boost", "residual", "chain"])
def test_all_wrappers_fit_predict(kind):
    children = (Base("ridge"),) if kind in ("bag", "boost") else (Base("ridge"), Base("extra_tree"))
    spec = Wrap(kind, children)
    m = EvoformerModel(spec, random_state=13).fit(X[:70], y[:70])
    p = m.predict(X[70:])
    assert p.shape == (20,)
    assert np.isfinite(p).all()
    np.testing.assert_array_equal(p, EvoformerModel(spec, random_state=13).fit(X[:70], y[:70]).predict(X[70:]))


def test_oof_is_not_in_sample_prediction():
    # A deep tree can memorize arbitrary labels in-sample, but not when
    # fitting separate folds and predicting the held-out rows.
    random_y = rng.normal(size=90)
    spec = Base("tree", {"max_depth": 50, "min_samples_leaf": 1})
    full = EvoformerModel(spec).fit(X, random_y).predict(X)
    out_of_fold = _oof(spec, X, random_y, 3, seed=40)
    assert np.mean((full-random_y)**2) < 1e-15
    assert np.mean((out_of_fold-random_y)**2) > 0.1


def test_nested_wrapper():
    spec = Wrap("stack", (
        Wrap("bag", (Base("extra_tree"),), {"n_estimators": 3}),
        Wrap("boost", (Base("ridge"),), {"n_estimators": 2}),
    ))
    pred = EvoformerModel(spec).fit(X, y).predict(X[:13])
    assert pred.shape == (13,)


def test_input_errors():
    with pytest.raises(ValueError, match="finite"):
        EvoformerModel(Base("ridge")).fit(np.full((30,2), np.nan), np.ones(30))
    with pytest.raises(ValueError, match="Call fit"):
        EvoformerModel(Base("ridge")).predict(X)


def test_bootstrap_duplicates_crossfit_as_groups():
    rng2 = np.random.default_rng(38)
    raw_x = rng2.normal(size=(36, 3))
    raw_y = rng2.normal(size=36)
    duplicated_x = np.repeat(raw_x, 2, axis=0)
    duplicated_y = np.repeat(raw_y, 2)
    groups = np.repeat(np.arange(36), 2)
    spec = Base("tree", {"max_depth": 40, "min_samples_leaf": 1})
    crossfit = _oof(spec, duplicated_x, duplicated_y, 3, seed=55, groups=groups)
    assert np.mean((crossfit-duplicated_y)**2) > 0.1


def test_bag_of_stack_does_not_crash():
    spec = Wrap("bag", (
        Wrap("stack", (Base("ridge"), Base("extra_tree"))),
    ), {"n_estimators": 3})
    preds = EvoformerModel(spec).fit(X, y).predict(X[:7])
    assert len(preds) == 7
