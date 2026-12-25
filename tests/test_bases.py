import numpy as np
import pytest
import importlib.util
from evoformer import Base, BASE_KINDS, EvoformerModel

rng = np.random.default_rng(4)
X = rng.normal(size=(72, 5))
y = 2*X[:, 0] - X[:, 1] + 0.3*rng.normal(size=72)


@pytest.mark.parametrize("kind", BASE_KINDS)
def test_every_base_fits(kind):
    optional = {'xgboost': 'xgboost', 'lightgbm': 'lightgbm',
                'catboost': 'catboost', 'torch_attention': 'torch',
                'torch_soft_tree': 'torch'}
    if kind in optional and importlib.util.find_spec(optional[kind]) is None:
        pytest.skip(f'Optional backend {optional[kind]} not installed')
    model = EvoformerModel(Base(kind, {"max_iter": 60} if kind in ("neuron", "mlp") else {}))
    model.fit(X[:55], y[:55])
    prediction = model.predict(X[55:])
    assert prediction.shape == (17,)
    assert np.isfinite(prediction).all()


@pytest.mark.parametrize("kind", ["linear", "ridge", "neuron", "mlp"])
def test_optimizer_gradient(kind):
    opt = "gradient_descent"
    model = EvoformerModel(Base(kind, {"max_iter": 60} if kind in ("neuron", "mlp") else {}, opt))
    assert np.isfinite(model.fit(X, y).predict(X)).all()


def test_repeatable_base_predictions():
    spec = Base("extra_forest", {"n_estimators": 12})
    left = EvoformerModel(spec, random_state=22).fit(X, y).predict(X)
    right = EvoformerModel(spec, random_state=22).fit(X, y).predict(X)
    np.testing.assert_array_equal(left, right)
