"""v2.1 regression tests for graph-local growth and isolated diagnostics."""
from dataclasses import replace
import random

import numpy as np
import pytest
from sklearn.datasets import make_friedman1

from evoformer import (GraphNode, GraphSpec, GraphModel, GrowthConfig,
                     compile_graph, MorphogenesisConfig, morphogenetic_search,
                     insert_local_residual, insert_parallel_expert,
                     node_error_diagnostics, select_local_site,
                     propose_local_mutation)


def seed_graph():
    return GraphSpec((
        GraphNode('a','base',kind='ridge'),
        GraphNode('b','base',kind='tree',params={'max_depth':2},parents=('a',)),
        GraphNode('c','base',kind='ridge',parents=('b',)),
    ),'c')


def toy():
    rng=np.random.default_rng(25)
    X=rng.normal(size=(122,5));y=X[:,0]+np.sin(X[:,2]*2.1)+rng.normal(size=122)*.2
    return X,y


def test_predict_nodes_does_not_retrain_and_returns_copies():
    X,y=toy()
    g=seed_graph()
    model=GraphModel(g,random_state=9,n_folds=2).fit(X[:90],y[:90])
    values=model.predict_nodes(X[90:])
    assert set(values)=={'a','b','c'}
    np.testing.assert_allclose(values['c'],model.predict(X[90:]))
    values['c'][0]=10000
    assert not np.isclose(model.predict(X[90:])[0],10000)
    with pytest.raises(ValueError):GraphModel(g).predict_nodes(X[:4])


def test_splice_intermediate_and_fanout_validity():
    g=GraphSpec((GraphNode('root','base',kind='ridge'),
                 GraphNode('a','base',kind='tree',parents=('root',)),
                 GraphNode('b','base',kind='ridge',parents=('root',)),
                 GraphNode('join','mean',parents=('a','b'))),'join')
    changed=insert_local_residual(g,'root','tree',{'max_depth':2})
    assert next(n for n in changed.nodes if n.id=='a').parents==('correct_0',)
    assert next(n for n in changed.nodes if n.id=='b').parents==('correct_0',)
    assert next(n for n in changed.nodes if n.id=='correct_0').parents==('root',)
    plan=compile_graph(changed,n_folds=2)
    assert plan.output_node=='join'
    assert len(plan.training)==5
    assert set(plan.descendants('root'))=={'root','correct_0','a','b','join'}


def test_splice_output_updates_head():
    g=GraphSpec((GraphNode('a','base',kind='ridge'),),'a')
    result=insert_local_residual(g,'a','tree',{'max_depth':2})
    assert result.output=='correct_0'
    result2=insert_parallel_expert(g,'a','tree',{'max_depth':2})
    assert result2.output=='graft_0'
    assert tuple(n.id for n in result2.nodes)==('a','expert_0','graft_0')


@pytest.mark.parametrize('combiner',['mean','blend','stack'])
def test_parallel_subgraph_trains(combiner):
    X,y=toy()
    g=insert_parallel_expert(GraphSpec((GraphNode('a','base',kind='ridge'),),'a'),
                             'a','tree',{'max_depth':2},combiner=combiner)
    model=GraphModel(g,n_folds=2,random_state=3).fit(X[:90],y[:90])
    pred=model.predict(X[90:])
    assert np.isfinite(pred).all() and pred.shape==(32,)


def test_spliced_residual_trains_and_stays_valid():
    X,y=toy()
    g=insert_local_residual(GraphSpec((GraphNode('a','base',kind='ridge'),),'a'),
                             'a','tree',{'max_depth':2})
    m=GraphModel(g,n_folds=2,random_state=11).fit(X[:90],y[:90])
    assert np.isfinite(m.predict(X[90:])).all()
    assert m.fit_summary_['oof_parents']>=1


def test_diagnostic_scores_are_not_model_selection_scores():
    rng=np.random.default_rng(2)
    y=np.linspace(-1,1,30)
    # Predictor p is aligned with y; q is a constant nuisance, both scalar.
    pred={'p':y.copy(),'q':np.zeros_like(y),'matrix':np.c_[y,y]}
    z=node_error_diagnostics(pred,y,output_id='p')
    assert 'matrix' not in z
    assert all(np.isfinite(v) for v in z.values())
    assert select_local_site(seed_graph(),{'b':3,'a':1},random.Random(1),exploration=0)=='b'
    with pytest.raises(ValueError):node_error_diagnostics(pred,y[:3],output_id='p')


def test_reject_non_scalar_or_missing_node():
    g=GraphSpec((GraphNode('transform','feature',kind='standard'),
                 GraphNode('root','base',parents=('transform',),kind='ridge')),'root')
    with pytest.raises(ValueError):insert_local_residual(g,'transform','ridge',{})
    with pytest.raises(ValueError):insert_parallel_expert(g,'unknown','ridge',{})
    with pytest.raises(ValueError):insert_parallel_expert(g,'root','ridge',{},combiner='unknown')
    with pytest.raises(ValueError):select_local_site(g,{},random.Random(4),exploration=5)


def test_procedural_local_mutations_topologically_valid():
    X,y=toy()
    base=GraphSpec((GraphNode('a','base',kind='ridge'),),'a')
    for i in range(120):
        rng=random.Random(i)
        g=base
        for k in range(1+ (i%3)):
            action=rng.choice(('splice_residual','parallel_graft'))
            g,_=propose_local_mutation(g,rng,action=action,
                                      bases=('ridge','tree'),exploration=.3)
            assert len(g.nodes)<=7
            plan=compile_graph(g,n_folds=2)
            assert len(plan.training)==len(g.nodes)
            assert g.ancestors(g.output).fingerprint()==g.fingerprint()


def _search_cfg(seed=14,arm='guided',local=True,cache=True):
    growth=GrowthConfig(rounds=3,proposals_per_round=3,max_evaluations=6,
        max_nodes=5,max_estimated_fits=55,n_folds=2,
        max_search_seconds=20,random_state=seed,
        bases=('ridge','tree','extra_tree'))
    return MorphogenesisConfig(growth=growth,arm=arm,cache=cache,
        base_seed_pool=('ridge','tree'),local_search=local,
        local_probability=1., local_exploration=.25)


@pytest.mark.parametrize('arm',['guided','random'])
def test_local_search_runs_and_records_targets(arm):
    X,y=toy()
    a=morphogenetic_search(X[:105],y[:105],config=_search_cfg(arm=arm))
    assert np.isfinite(a.model.predict(X[105:])).all()
    assert a.evaluated<=a.configuration.growth.max_evaluations
    d=a.to_dict()
    assert d['local_search_enabled']
    successes=[r for r in a.history if r['status']=='ok']
    assert all('target_node' in r for r in successes)
    assert any(r['action'] in ('splice_residual','parallel_graft') for r in successes)


def test_invalid_local_probabilities_rejected():
    with pytest.raises(ValueError):MorphogenesisConfig(local_probability=1.3)
    with pytest.raises(ValueError):MorphogenesisConfig(local_exploration=-.1)
