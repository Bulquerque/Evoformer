"""AGG invariants: valid growth, deterministic decisions, isolation of test data."""
from dataclasses import replace
import json
import random

import numpy as np
import pytest
from sklearn.datasets import make_friedman1
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from evoformer import GraphModel, GraphNode, GraphSpec, estimated_graph_fits
from evoformer.growth import (GrowthConfig, grow_graph, mutate,
                            random_graph, residual_diagnostics, suggested_base,
                            _split)


def cheap_cfg(seed=7, **kwargs):
    cfg=GrowthConfig(rounds=2, proposals_per_round=5, max_evaluations=5,
                     max_nodes=6, max_estimated_fits=40, n_folds=2,
                     bases=('ridge','tree','extra_tree'),
                     pilot_fraction=.65,finalists_per_round=2,
                     max_search_seconds=30,random_state=seed)
    return replace(cfg,**kwargs)


def test_residual_graph_fit_is_leakage_aware():
    X,y=make_friedman1(n_samples=140,n_features=6,noise=0.7,random_state=5)
    spec=GraphSpec((GraphNode('r','base',kind='ridge'),
                    GraphNode('correct','residual',parents=('r',),kind='tree',
                              params={'max_depth':4,'min_samples_leaf':5})), 'correct')
    a=GraphModel(spec,n_folds=2,random_state=9).fit(X[:105],y[:105])
    b=GraphModel(spec,n_folds=2,random_state=9).fit(X[:105],y[:105])
    assert estimated_graph_fits(spec,2)>=4
    assert a.fit_summary_['oof_parents']>=1
    assert np.allclose(a.predict(X[105:]),b.predict(X[105:]))
    assert np.isfinite(a.predict(X[105:])).all()
    assert GraphSpec.from_dict(spec.to_dict()).fingerprint()==spec.fingerprint()


def test_residual_requires_one_scalar_parent():
    with pytest.raises(ValueError): GraphNode('bad','residual',kind='tree')
    with pytest.raises(ValueError): GraphNode('bad','residual',parents=('a','b'),kind='tree')
    with pytest.raises(ValueError): GraphSpec((GraphNode('a','feature',kind='standard'),
                                             GraphNode('b','residual',parents=('a',),kind='tree')),'b')


def test_mutation_all_operators_create_valid_acyclic_dag():
    rng=random.Random(17)
    root=GraphSpec((GraphNode('a','base',kind='ridge'),GraphNode('b','base',kind='tree'),
                    GraphNode('c','stack',parents=('a','b'))),'c')
    cfg=cheap_cfg(max_nodes=10,max_estimated_fits=200)
    for action in ('tune','replace','residual','branch','deepen','merge','feature',
                   'rewire','prune','wrapper_tune','restart','crossover',
                   'bag','boost','optimizer'):
        new,which=mutate(root,rng,cfg=cfg,action=action,archive=(root,))
        assert which==action
        assert 1<=len(new.nodes)<=cfg.max_nodes
        assert len(new.ancestors(new.output).nodes)==len(new.nodes)
        assert next(n for n in new.nodes if n.id==new.output).output_type=='regression.scalar'
        assert GraphSpec.from_dict(new.to_dict())==new


def test_residual_diagnostics_are_finite_and_seeded():
    rng=np.random.default_rng(11)
    X=rng.normal(size=(90,5)); r=3*X[:,2]+.2*rng.normal(size=90)
    diag=residual_diagnostics(X,r)
    assert diag['linear']>.9
    assert diag['dominant_feature']==2
    assert suggested_base(diag,random.Random(8),('ridge','tree'))==suggested_base(diag,random.Random(8),('ridge','tree'))
    with pytest.raises(ValueError):residual_diagnostics(X,np.full(30,1))


def test_splits_are_distinct_and_deterministic():
    X=np.ones((110,3));y=np.arange(110)
    a=_split(X,y,cheap_cfg(seed=11));b=_split(X,y,cheap_cfg(seed=11))
    assert all(np.array_equal(p,q) for p,q in zip(a,b))
    core,diag,val,work=a
    assert not set(core)&set(diag)
    assert not set(val)&set(work)
    assert set(work)==(set(core)|set(diag))
    assert set(val)|set(work)==set(range(110))


def test_three_arms_train_reproduce_and_serialize():
    X,y=make_friedman1(n_samples=125,n_features=6,noise=1,random_state=7)
    for arm in ('guided','random','terrain'):
        cfg=cheap_cfg(seed=3,rounds=2,max_evaluations=4)
        a=grow_graph(X,y,arm=arm,config=cfg)
        b=grow_graph(X,y,arm=arm,config=cfg)
        assert a.selected_spec.fingerprint()==b.selected_spec.fingerprint()
        assert np.allclose(a.model.predict(X[:9]),b.model.predict(X[:9]))
        assert a.full_evaluations<=cfg.max_evaluations
        assert all(r.get('tier') in ('pilot','full') for r in a.history)
        d=a.to_dict()
        assert d['type']=='evoformer.agg.v1'
        assert json.loads(json.dumps(d))['selected_hash']==a.selected_spec.fingerprint()
        assert a.split_hash==b.split_hash


def test_growth_does_not_consume_external_test():
    X,y=make_friedman1(n_samples=230,n_features=6,noise=1,random_state=19)
    tr,te=train_test_split(np.arange(230),test_size=.2,random_state=17)
    cfg=cheap_cfg(seed=19,max_evaluations=4)
    a=grow_graph(X[tr],y[tr],config=cfg)
    pred1=a.model.predict(X[te]); ytest=y[te].copy()
    # Test labels cannot affect selection; only data supplied to grow_graph is used.
    ytest += 100000
    b=grow_graph(X[tr],y[tr],config=cfg)
    assert a.selected_spec.fingerprint()==b.selected_spec.fingerprint()
    assert np.allclose(pred1,b.model.predict(X[te]))
    assert np.sqrt(mean_squared_error(y[te],pred1))<50


def test_budget_and_invalid_inputs():
    X,y=make_friedman1(n_samples=115,n_features=6,random_state=0)
    cfg=cheap_cfg(max_estimated_fits=1,rounds=2)
    z=grow_graph(X,y,config=cfg)
    assert all(r['estimated_fits']<=1 for r in z.history if r['status']=='ok')
    with pytest.raises(ValueError):grow_graph(X[:50],y[:50])
    with pytest.raises(ValueError):grow_graph(X,np.array([float('nan')]*len(y)))
    with pytest.raises(ValueError):grow_graph(X,y,arm='invalid')
    with pytest.raises(ValueError):GrowthConfig(n_folds=1)
    with pytest.raises(ValueError):GrowthConfig(max_search_seconds=0)


def test_terrain_generator_variety():
    cfg=cheap_cfg(seed=22)
    graphs=[random_graph(random.Random(i),cfg) for i in range(20)]
    assert len({g.fingerprint() for g in graphs})>=12
    assert all(len(g.nodes)<=cfg.max_nodes for g in graphs)


def test_nested_bag_boost_blend_and_oof_of_duplicates():
    X,y=make_friedman1(n_samples=98,n_features=6,noise=1.,random_state=11)
    graph=GraphSpec((GraphNode('base','base',kind='ridge'),
                     GraphNode('bag0','bag',parents=('base',),params={'n_estimators':2,'sample_fraction':.7}),
                     GraphNode('boost0','boost',parents=('bag0',),params={'n_estimators':2,'learning_rate':.5}),
                     GraphNode('other','base',kind='tree',params={'max_depth':3}),
                     GraphNode('blend0','blend',parents=('boost0','other'),params={'alpha':1.})), 'blend0')
    assert estimated_graph_fits(graph,2)>8
    model=GraphModel(graph,n_folds=2,random_state=4).fit(X[:70],y[:70])
    pred=model.predict(X[70:])
    assert np.isfinite(pred).all()
    assert model.fit_summary_['oof_parents']>=2
    assert len(model._fitted_['bag0'])==2
    assert len(model._fitted_['boost0'][0])==2
    weights,intercept=model._fitted_['blend0']
    assert (weights>=0).all() and np.isfinite(intercept)


def test_wrappers_validate_bad_configs():
    with pytest.raises(ValueError):GraphNode('b','bag',parents=('a',),params={'n_estimators':9})
    with pytest.raises(ValueError):GraphNode('b','boost',parents=('a',),params={'learning_rate':3})
    with pytest.raises(ValueError):GraphNode('b','bag',parents=('a','b'))
    with pytest.raises(ValueError):GraphNode('b','blend',parents=('a',))
