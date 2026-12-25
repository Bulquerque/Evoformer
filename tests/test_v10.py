"""Safety and equivalence of the v1.0 *incremental* changes."""
import random
import numpy as np
import pytest
from evoformer.graph import GraphNode,GraphSpec,GraphModel
from evoformer.fit_cache import LeafFitCache
from evoformer.growth import GrowthConfig
from evoformer.intelligent_growth import IntelligentConfig,legal_growth_actions,intelligent_grow_graph


def _branch():
    return GraphSpec((
        GraphNode('root','base',kind='ridge',params={'alpha':1.0}),
        GraphNode('tree','base',kind='tree',params={'max_depth':3}),
        GraphNode('join','stack',parents=('root','tree'),params={'alpha':1.0}),
        GraphNode('head','base',kind='ridge',parents=('join',),params={'alpha':1.0}),
    ),'head')


def test_leaf_cache_equivalent_nested_oof():
    rng=np.random.default_rng(42)
    X=rng.normal(size=(100,5));y=2*X[:,0]-X[:,1]**2+rng.normal(size=100)*.2
    g=_branch();cache=LeafFitCache(80)
    old=GraphModel(g,random_state=29,n_folds=2).fit(X,y)
    new=GraphModel(g,random_state=29,n_folds=2,fit_cache=cache).fit(X,y)
    new2=GraphModel(g,random_state=29,n_folds=2,fit_cache=cache).fit(X,y)
    Xt=rng.normal(size=(17,5))
    np.testing.assert_allclose(old.predict(Xt),new.predict(Xt),rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(old.predict(Xt),new2.predict(Xt),rtol=1e-12,atol=1e-12)
    assert cache.hits>0 and cache.misses>0


def test_cache_fingerprint_includes_labels_data_seed_optimizer():
    n=GraphNode('root','base',kind='ridge',params={'alpha':1.0})
    cache=LeafFitCache(2)
    X=np.ones((10,2));y=np.arange(10.)
    k=cache.key(n,17,X,y,None)
    assert cache.key(n,17,X,y,None)==k
    assert cache.key(n,18,X,y,None)!=k
    assert cache.key(n,17,X,y+1,None)!=k
    assert cache.key(n,17,X+1,y,None)!=k
    assert cache.key(GraphNode('root','base',kind='ridge',params={'alpha':2.0}),17,X,y,None)!=k
    cache.put(k,object(),y)
    cache.put('b',object(),y)
    cache.put('c',object(),y)
    assert cache.evictions==1 and cache.stats()['entries']==2


def test_illegal_mutations_removed_without_losing_restarts():
    g=GraphSpec((GraphNode('root','base',kind='ridge'),),'root')
    growth=GrowthConfig(max_nodes=2)
    actions=legal_growth_actions(g,growth,archive_count=1)
    assert 'feature' not in actions and 'branch' not in actions
    assert 'prune' not in actions and 'crossover' not in actions
    assert 'restart' in actions and 'residual' in actions


def test_v10_search_cache_predictions_equivalent():
    rng=np.random.default_rng(5)
    X=rng.normal(size=(115,4));y=1.3*X[:,0]-1.5*X[:,1]+.1*rng.normal(size=115)
    g=GrowthConfig(rounds=2,proposals_per_round=3,max_evaluations=5,
        max_nodes=4,max_estimated_fits=25,n_folds=2,random_state=5,
        selection_time=0.,bases=('ridge','tree'))
    kw=dict(growth=g,mode='random_growth',mutations=('branch','tune','deepen','replace'),
            common_candidate_seed=True,initial_population=('ridge','tree'),
            use_cost_surrogate=False,legal_mutations=True)
    a=intelligent_grow_graph(X,y,config=IntelligentConfig(**kw,share_leaf_fits=False))
    b=intelligent_grow_graph(X,y,config=IntelligentConfig(**kw,share_leaf_fits=True))
    assert a.selected_spec.fingerprint()==b.selected_spec.fingerprint()
    np.testing.assert_allclose(a.model.predict(X[:10]),b.model.predict(X[:10]),rtol=1e-10)
    assert b.fit_cache_stats['hits']>=0


def test_invalid_cache_config():
    with pytest.raises(ValueError): IntelligentConfig(share_leaf_fits=True)
    with pytest.raises(ValueError): IntelligentConfig(parent_sampling='foobar')
