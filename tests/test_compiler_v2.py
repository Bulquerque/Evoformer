"""GraphIR/OOF compiler and invariant tests for Evoformer 2.0."""
import random
import numpy as np
import pytest
from sklearn.datasets import make_friedman1

from evoformer import (GraphNode,GraphSpec,GraphModel,compile_graph,
                     dead_code_elimination,GrowthConfig,ProvenanceOOFCache)
from evoformer.growth import mutate,random_graph


def _dag(kind='stack'):
    return GraphSpec((GraphNode('a','base',kind='ridge'),
                      GraphNode('b','base',kind='tree',params={'max_depth':3}),
                      GraphNode('mix',kind,parents=('a','b'))),'mix')


def test_compiler_ports_and_out_of_fold_contract():
    graph=_dag()
    plan=compile_graph(graph,n_folds=2)
    assert plan.output_node=='mix'
    assert plan.training[-1].out_of_fold_parents==('a','b')
    assert plan.training[-1].output.type=='regression.scalar'
    assert plan.training[0].out_of_fold_parents==()
    assert plan.training[0].requires_targets
    assert plan.refit_estimate>=5
    assert plan.descendants('a')==('a','mix')
    assert plan.to_dict()['schema']=='evoformer.compiled_graph.v2'


def test_dead_code_elimination_only_safe_rewrite():
    graph=GraphSpec((GraphNode('r','base',kind='ridge'),
                     GraphNode('orphan','base',kind='tree')),'r')
    with pytest.raises(ValueError):compile_graph(graph,strict_reachable=True)
    clean=dead_code_elimination(graph)
    assert len(clean.nodes)==1
    assert len(compile_graph(clean).training)==1


def test_feature_only_graph_output_not_a_prediction():
    spec=GraphSpec((GraphNode('x','feature',kind='standard'),),'x')
    with pytest.raises(ValueError):compile_graph(spec)
    assert compile_graph(spec,require_scalar_output=False).training[0].output.type=='features.matrix'


def test_cycles_are_rejected_before_execution():
    with pytest.raises(ValueError):GraphSpec((GraphNode('a','base',parents=('b',),kind='ridge'),
                                              GraphNode('b','base',parents=('a',),kind='ridge')),'a')


def test_thousand_random_valid_programs():
    cfg=GrowthConfig(max_nodes=10,max_estimated_fits=120,rounds=1,max_evaluations=2,
                     bases=('ridge','tree','extra_tree'))
    ops=('branch','deepen','merge','residual','tune','replace','rewire','prune','feature','bag','boost')
    count=0
    for seed in range(1000):
        rng=random.Random(seed)
        graph=random_graph(rng,cfg)
        for _ in range(seed%5):
            try:graph,_=mutate(graph,rng,cfg=cfg,action=rng.choice(ops))
            except (ValueError,TypeError):pass
        plan=compile_graph(graph)
        assert plan.output_node==graph.output
        assert len(plan.inference)<=cfg.max_nodes
        assert plan.spec_hash==graph.ancestors(graph.output).fingerprint()
        count+=1
    assert count==1000


def test_cache_oof_across_nested_graphs_equivalence():
    X,y=make_friedman1(n_samples=120,n_features=6,noise=.5,random_state=12)
    a=_dag('stack')
    b=_dag('blend')
    cache=ProvenanceOOFCache(max_entries=50,max_bytes=2**20)
    m1=GraphModel(a,random_state=77,n_folds=2,oof_cache=cache).fit(X,y)
    p1=m1.predict(X[:8])
    m2=GraphModel(b,random_state=77,n_folds=2,oof_cache=cache).fit(X,y)
    m3=GraphModel(b,random_state=77,n_folds=2).fit(X,y)
    np.testing.assert_allclose(m2.predict(X[90:]),m3.predict(X[90:]),rtol=1e-12,atol=1e-12)
    assert cache.hits>=2
    assert cache.stats()['proofs_generated']>=2
    assert all(proof.train_val_disjoint and proof.group_disjoint for proof in cache.proofs)
    assert np.isfinite(p1).all()


def test_invalidate_cache_for_labels_features_seeds_and_params():
    X,y=make_friedman1(n_samples=75,n_features=5,random_state=3)
    shared=ProvenanceOOFCache(max_entries=100)
    a=_dag()
    b=GraphSpec((GraphNode('a','base',kind='ridge',params={'alpha':7.}),
                 GraphNode('b','base',kind='tree',params={'max_depth':3}),
                 GraphNode('mix','stack',parents=('a','b'))),'mix')
    GraphModel(a,random_state=2,n_folds=2,oof_cache=shared).fit(X,y)
    first=shared.stats()['entries']
    GraphModel(a,random_state=2,n_folds=2,oof_cache=shared).fit(X,y+.1)
    assert shared.stats()['entries']>first
    second=shared.stats()['entries']
    GraphModel(b,random_state=2,n_folds=2,oof_cache=shared).fit(X,y)
    assert shared.stats()['entries']>second
    third=shared.stats()['entries']
    GraphModel(a,random_state=3,n_folds=2,oof_cache=shared).fit(X,y)
    assert shared.stats()['entries']>third


def test_cached_oof_copy_and_small_lru_budget():
    X,y=make_friedman1(n_samples=75,n_features=5,random_state=8)
    cache=ProvenanceOOFCache(max_entries=1,max_bytes=1024)
    GraphModel(_dag(),random_state=12,n_folds=2,oof_cache=cache).fit(X,y)
    assert cache.stats()['entries']<=1
    assert cache.stats()['bytes']<=1024
    assert cache.stats()['evictions']>=1


def test_grouped_duplicates_never_split_across_folds():
    rng=np.random.default_rng(3)
    X=rng.normal(size=(96,4));y=X[:,0]+rng.normal(size=96)
    row_ids=np.repeat(np.arange(48),2)
    X[1::2]=X[::2];y[1::2]=y[::2]
    graph=_dag()
    cache=ProvenanceOOFCache()
    model=GraphModel(graph,random_state=8,n_folds=3,oof_cache=cache).fit(X,y,row_ids=row_ids)
    assert len(model.predict(X[:10]))==10
    assert cache.proofs
    assert all(p.group_disjoint and p.train_val_disjoint for p in cache.proofs)


def test_cache_rejects_unsafe_split_proof():
    X=np.ones((12,2));y=np.arange(12)
    groups=np.repeat(np.arange(6),2);row_ids=groups.copy()
    cache=ProvenanceOOFCache()
    splits=[(np.arange(7),np.arange(7,12)),(np.arange(6,12),np.arange(6))]
    with pytest.raises(ValueError):
        cache.proof(subgraph=_dag(),seed=3,n_folds=2,X=X,y=y,groups=groups,row_ids=row_ids,splits=splits)
