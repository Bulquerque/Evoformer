"""Regression tests for the new intermediate semantic modules."""
import json
import numpy as np
import pytest
from sklearn.datasets import make_friedman1
from evoformer import Base, Wrap, audit_manifest, spec_sha256, from_dict, estimated_fits, analyze_spec
from evoformer.runtime import RuntimeNode


@pytest.fixture(scope="module")
def data():
    return make_friedman1(n_samples=110, n_features=6, noise=0.8, random_state=101)


@pytest.mark.parametrize("kind", ["pca_ridge", "cluster_ridge", "gmm_ridge"])
def test_regression_bases_train_and_repeat(data,kind):
    X,y = data
    spec = Base(kind)
    a,b=RuntimeNode(spec,42).fit(X,y),RuntimeNode(spec,42).fit(X,y)
    yp=a.predict(X[:15])
    assert yp.shape==(15,) and np.isfinite(yp).all()
    np.testing.assert_allclose(yp,b.predict(X[:15]),rtol=1e-9,atol=1e-9)


@pytest.mark.parametrize("method",["pca", "fourier", "polynomial", "rbf", "cluster_distance", "attention", "standard"])
def test_bounded_feature_maps_in_wrapper(data,method):
    X,y=data
    spec=Wrap("features",(Base("ridge"),),{"method":method,"max_features":100})
    a,b=RuntimeNode(spec,9).fit(X,y),RuntimeNode(spec,9).fit(X,y)
    p=a.predict(X[:10]); assert p.shape==(10,)
    np.testing.assert_allclose(p,b.predict(X[:10]),atol=1e-9)
    assert a.feature_mapper_.out_dim_<=100


def test_feature_dimension_guard(data):
    X,y=data
    spec=Wrap("features",(Base("ridge"),),{"method":"polynomial","degree":3,"max_features":12})
    with pytest.raises(ValueError,match="Feature"):
        RuntimeNode(spec,5).fit(X,y)


@pytest.mark.parametrize("kind", ["cluster_gate", "select"])
def test_router_crossfits_and_composes(data,kind):
    X,y=data
    spec=Wrap(kind,(Base("ridge"),Wrap("features",(Base("tree"),),{"method":"pca"}),Base("fourier")),{"n_folds":3})
    a,b=RuntimeNode(spec,123).fit(X,y),RuntimeNode(spec,123).fit(X,y)
    p=a.predict(X[20:31]); assert len(p)==11 and np.isfinite(p).all()
    np.testing.assert_allclose(p,b.predict(X[20:31]),atol=1e-9)
    if kind=="cluster_gate":
        assert np.all(a.cluster_weights_>=0)
        np.testing.assert_allclose(a.cluster_weights_.sum(axis=1),1)
    else:
        assert 1<=len(a.selected_indices_)<=2
    assert estimated_fits(spec)>3


def test_nested_bootstrap_and_cluster_gate(data):
    X,y=data
    spec=Wrap("bag",(Wrap("cluster_gate",(Base("ridge"),Base("tree")),{"n_folds":3}),),{"n_estimators":2})
    a=RuntimeNode(spec,3).fit(X,y)
    assert np.isfinite(a.predict(X[:12])).all()


def test_expert_selector_keeps_single_strong_expert():
    rng=np.random.default_rng(4)
    X=rng.normal(size=(100,5)); y=5*X[:,0]+rng.normal(0,.05,size=100)
    spec=Wrap("select",(Base("ridge"),Base("mean")),{"max_experts":2,"min_improvement":.005})
    m=RuntimeNode(spec,3).fit(X,y)
    assert m.selected_indices_==(0,)


def test_manifest_is_stable_and_no_labels(data):
    X,y=data
    spec=Wrap("cluster_gate",(Base("pca_ridge"),Base("cluster_ridge")),{"n_folds":3})
    m=audit_manifest(spec,seed=17,n_samples=len(y))
    assert m["spec_sha256"]==spec_sha256(from_dict(m["spec"]))
    assert len(m["nodes"])==3
    assert m["design"]["ready"]
    assert "targets" not in m and "training_rows" not in m
    assert m["data_context"]["data_not_embedded"]


def test_invalid_params():
    with pytest.raises(ValueError):
        Wrap("features",(Base("ridge"),),{"method":"unrecognized"})
    with pytest.raises(ValueError):
        Wrap("cluster_gate",(Base("ridge"),Base("tree")),{"n_clusters":0})
    with pytest.raises(ValueError):
        Wrap("select",(Base("ridge"),Base("tree")),{"min_improvement":1.1})
