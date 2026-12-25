import numpy as np
import pytest
from sklearn.datasets import make_regression
from evoformer import Base, EvoformerModel

@pytest.mark.parametrize('name,kwargs',[
    ('gaussian_process',{}),('quantile',{}),('ransac',{}),
    ('omp',{'n_nonzero_coefs':2}),('torch_soft_tree',{'depth':2,'epochs':3}),('torch_attention',{'width':4,'heads':2,'epochs':2}),
])
def test_new_bases(name,kwargs):
    X,y=make_regression(n_samples=52,n_features=4,noise=3,random_state=17)
    if name.startswith('torch_'):
        pytest.importorskip('torch')
    a=EvoformerModel(Base(name, kwargs),random_state=7).fit(X,y)
    assert np.isfinite(a.predict(X[:7])).all()
    b=EvoformerModel(Base(name, kwargs),random_state=7).fit(X,y)
    np.testing.assert_allclose(a.predict(X[:7]),b.predict(X[:7]),atol=.0001,rtol=.0001)


def test_torch_attention_feature_cap():
    pytest.importorskip('torch')
    from evoformer.torch_models import TorchAttentionRegressor
    with pytest.raises(ValueError,match='64 features'):
        TorchAttentionRegressor(epochs=1).fit(np.ones((10,65)),np.ones(10))


def test_quantile_range():
    with pytest.raises(ValueError):
        Base('quantile', {'quantile':1.0})
