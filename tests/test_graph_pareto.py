"""Graph contracts, OOF label leakage, mutations and Pareto selection."""
import numpy as np
import pytest
from sklearn.datasets import make_regression
from evoformer import (
    Base, GraphNode, GraphSpec, GraphModel, GradientGate,
    graph_seed, mutate_graph, propose_graphs,
    ParetoConfig, search_pareto, pareto_indices,
)


def test_graph_types_and_serialization():
    spec = graph_seed()
    assert GraphSpec.from_dict(spec.to_dict()).fingerprint() == spec.fingerprint()
    assert spec.output == 'blend0'
    with pytest.raises(ValueError):
        GraphSpec((GraphNode('a','base',parents=('b',),kind='ridge'),), 'a')
    with pytest.raises(ValueError):
        GraphSpec((GraphNode('a','base',kind='ridge'),
                   GraphNode('b','feature',parents=('a',),kind='pca')), 'b')
    with pytest.raises(ValueError):
        GraphSpec((GraphNode('a','base',kind='ridge'),
                   GraphNode('a','base',kind='ridge')), 'a')
    with pytest.raises(ValueError):
        GraphNode('a','feature',kind='invalid')


def test_graph_shared_nodes_deterministic_and_nonleaky_training():
    X,y=make_regression(n_samples=65,n_features=4,noise=8,random_state=8)
    spec=GraphSpec((
        GraphNode('a','base',kind='ridge'),
        GraphNode('b','base',kind='tree',params={'max_depth':3}),
        GraphNode('m','mean',parents=('a','b')),
        GraphNode('attn','attention',parents=('a','m'),params={'max_iter':15}),
    ),'attn')
    a=GraphModel(spec,random_state=9,n_folds=2).fit(X,y)
    b=GraphModel(spec,random_state=9,n_folds=2).fit(X,y)
    assert np.allclose(a.predict(X[:8]),b.predict(X[:8]))
    assert len(a._fitted_) == 3  # a,b,attn; mean is algebraic and doesn't re-fit
    assert a.fit_summary_['oof_parents'] >= 2
    assert len(a._fitted_['attn'].weights(X[:5]).shape) == 2


def test_graph_feature_output_transform_only():
    X,y=make_regression(n_samples=40,n_features=4,random_state=5)
    spec=GraphSpec((GraphNode('fe','feature',kind='pca',params={'n_components':2}),), 'fe')
    model=GraphModel(spec).fit(X,y)
    assert model.transform(X[:4]).shape[0] == 4
    with pytest.raises(ValueError,match='transform'):
        model.predict(X[:4])


def test_graph_grouped_oof():
    X,y=make_regression(n_samples=72,n_features=3,random_state=4)
    groups=np.repeat(np.arange(18),4)
    spec=GraphSpec((GraphNode('a','base',kind='ridge'),GraphNode('b','base',kind='tree'),
                    GraphNode('s','stack',parents=('a','b'))),'s')
    model=GraphModel(spec,n_folds=3).fit(X,y,groups=groups)
    assert model.predict(X[:3]).shape==(3,)


def test_graph_mutation_preserves_types_and_identity():
    a=propose_graphs(n=18,seed=4,max_nodes=9)
    b=propose_graphs(n=18,seed=4,max_nodes=9)
    assert [x.fingerprint() for x in a] == [x.fingerprint() for x in b]
    assert len(set(x.fingerprint() for x in a)) == 18
    assert all(len(g.nodes)<=9 for g in a)
    z=mutate_graph(graph_seed(),np.random.default_rng(12),max_nodes=9)
    assert GraphSpec.from_dict(z.to_dict()).fingerprint()==z.fingerprint()


def test_pareto_pruning():
    r=[{'rmse':1.,'seconds':5.,'python_peak_mib':2.},
       {'rmse':1.3,'seconds':2.,'python_peak_mib':2.},
       {'rmse':2.,'seconds':6.,'python_peak_mib':4.}]
    assert pareto_indices(r)==[0,1]


def test_pareto_search_same_pool_no_test_leakage():
    X,y=make_regression(n_samples=88,n_features=5,noise=9,random_state=9)
    candidates=(Base('ridge',{'alpha':0.1}),Base('ridge',{'alpha':10}),
                Base('tree',{'max_depth':2}),Base('extra_tree',{'max_depth':3}),
                Base('knn',{'n_neighbors':5}),Base('mean'), Base('lasso',{'alpha':.1}),
                Base('huber'))
    cfg=ParetoConfig(evaluations=7,warmup=4,random_state=7,max_surrogate_fraction=.8)
    a=search_pareto(X,y,arm='random',config=cfg,candidates=candidates)
    b=search_pareto(X,y,arm='surrogate',config=cfg,candidates=candidates)
    assert len(a.history)==len(b.history)==7
    assert [h['fingerprint'] for h in a.history[:cfg.warmup]] == [h['fingerprint'] for h in b.history[:cfg.warmup]]
    assert a.model.predict(X[:3]).shape==(3,)
    assert b.model.predict(X[:3]).shape==(3,)
    assert a.frontier and b.frontier
    assert all('rmse' in r for r in a.frontier)
    assert b.predictor_seconds >= 0
    assert b.to_dict()['memory_note'].startswith('python_peak_mib')


def test_graph_as_pareto_candidate():
    X,y=make_regression(n_samples=80,n_features=4,random_state=1)
    graphs=propose_graphs(n=7,seed=1,max_nodes=7)
    cfg=ParetoConfig(evaluations=4,warmup=2,n_folds=2,random_state=1)
    o=search_pareto(X,y,arm='random',config=cfg,candidates=graphs)
    assert o.model.predict(X[:2]).shape==(2,)


def test_graph_parents_only_replaces_raw_features():
    X,y=make_regression(n_samples=50,n_features=8,random_state=42)
    spec=GraphSpec((GraphNode('f','feature',kind='pca',params={'n_components':3,'passthrough':False}),
                    GraphNode('m','base',parents=('f',),kind='ridge',input_mode='parents_only')),'m')
    model=GraphModel(spec,n_folds=2).fit(X,y)
    assert model._fitted_['m'].n_features_in_ == 3
    assert model.predict(X[:6]).shape==(6,)
    with pytest.raises(ValueError):
        GraphNode('bad','base',kind='ridge',input_mode='parents_only')
