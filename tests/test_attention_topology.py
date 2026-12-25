import numpy as np
import pytest
from sklearn.datasets import make_friedman1
from sklearn.model_selection import train_test_split
from evoformer import (Base, Wrap, TopologySearchConfig, encode_topology,
                     propose_architectures, search_topologies, catalog_summary)
from evoformer.attention import AttentionRouter, RandomFeatureAttention
from evoformer.runtime import RuntimeNode
from evoformer.specs import fingerprint, estimated_fits


@pytest.fixture(scope='module')
def sample():
    return make_friedman1(n_samples=100, n_features=5, noise=0.1, random_state=31)


def test_attention_router_is_deterministic_and_simplex(sample):
    X,y = sample
    rng = np.random.default_rng(71)
    P = np.column_stack([y + rng.normal(0,0.1,len(y)),
                         y + rng.normal(0,1,len(y))])
    a = AttentionRouter(heads=3, width=4, seed=99).fit(X, P, y)
    b = AttentionRouter(heads=3, width=4, seed=99).fit(X, P, y)
    A,B = a.weights(X), b.weights(X)
    assert A.shape == (100,2)
    np.testing.assert_allclose(A.sum(axis=1), np.ones(100))
    np.testing.assert_allclose(A, B)
    assert np.all((A >= 0) & (A <= 1))
    assert np.mean(A[:,0]) > 0.5


def test_random_feature_attention_changes_with_inputs(sample):
    X,_ = sample
    f= RandomFeatureAttention(width=4,heads=2,random_state=42).fit(X)
    A=f.transform(X)
    assert A.shape == (len(X), 5+2*2*4)
    assert np.isfinite(A).all()
    assert np.std(A[:,5]) > 0
    np.testing.assert_allclose(A,f.transform(X))


@pytest.mark.parametrize('wrapper', ['attention','covblend'])
def test_new_wrappers_nested_and_reproducible(sample,wrapper):
    X,y=sample
    spec=Wrap(wrapper,(Base('ridge'),Wrap('average',(Base('tree'),Base('fourier')))),
              {'n_folds':3})
    a=RuntimeNode(spec,seed=73).fit(X,y)
    b=RuntimeNode(spec,seed=73).fit(X,y)
    p=a.predict(X[:15])
    assert p.shape==(15,) and np.isfinite(p).all()
    np.testing.assert_allclose(p,b.predict(X[:15]))
    assert estimated_fits(spec)>=3


def test_new_catalog():
    c=catalog_summary()['counts']
    assert (c['bases'],c['wrappers']) == (39,13)


def test_encoder_sees_structure_beyond_model_counts():
    a=Wrap('residual',(Base('ridge'),Base('tree')))
    b=Wrap('residual',(Base('tree'),Base('ridge')))
    assert not np.array_equal(encode_topology(a,n_samples=80,n_features=5),
                              encode_topology(b,n_samples=80,n_features=5))


def test_pool_is_frozen_reproducibly():
    cfg=TopologySearchConfig(pool_size=24,evaluations=8,warmup=3,random_state=4)
    a=propose_architectures(cfg)
    b=propose_architectures(cfg)
    assert len(a)==len(set(fingerprint(s) for s in a))==24
    assert tuple(map(fingerprint,a))==tuple(map(fingerprint,b))


def test_ablation_same_warmup_and_exact_budget(sample):
    X,y=sample
    cfg=TopologySearchConfig(pool_size=16,evaluations=7,warmup=4,random_state=123,
                             bases=('ridge','tree','polynomial','fourier'),
                             wrappers=('average','attention','covblend','residual'),
                             max_estimated_fits=18)
    bank=propose_architectures(cfg)
    r=search_topologies(X,y,arm='random',config=cfg,candidates=bank)
    s=search_topologies(X,y,arm='surrogate',config=cfg,candidates=bank)
    assert r.n_evaluated==s.n_evaluated==7
    assert [h['index'] for h in r.history[:4]]==[h['index'] for h in s.history[:4]]
    assert r.model.predict(X[:4]).shape==(4,)
    assert s.model.predict(X[:4]).shape==(4,)
    assert r.seconds_predictor==0 and s.seconds_predictor>0
