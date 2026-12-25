import json
import random

import numpy as np
import pytest
from sklearn.datasets import make_friedman1
from sklearn.model_selection import train_test_split

from evoformer import GraphNode, GraphSpec, GrowthConfig, IntelligentConfig
from evoformer.intelligent_growth import (
    describe, novelty, architecture_signature, Elite, MapElites, MutationBandit, OnlineCostModel,
    intelligent_grow_graph,
)


def _reg(n=140, seed=12):
    rng=np.random.default_rng(seed)
    X=rng.normal(size=(n,5))
    y=2*X[:,0]-X[:,1]+rng.normal(0,.15,size=n)
    return X,y


def _spec():
    return GraphSpec((
        GraphNode('one','base',kind='ridge',params={'alpha':1}),
        GraphNode('two','base',kind='tree',params={'max_depth':2}),
        GraphNode('join','stack',parents=('one','two')),
        GraphNode('next','base',kind='ridge',parents=('join',),params={'alpha':1}),
    ),'next')


def _c(g,o=1.):
    return Elite(g,o,o,.1,'test','',describe(g))


def test_shape_reuse_depth_and_family():
    s=describe(_spec())
    assert s.nodes==4 and s.edges==3 and s.depth==3
    assert s.branches==0 and s.merges==1 and s.wrappers==1
    assert s.base_families==2 and s.estimated_fits>0


def test_shape_only_reachable_nodes():
    s=GraphSpec((GraphNode('a','base',kind='ridge'),
                 GraphNode('ignored','base',kind='tree')),'a')
    assert describe(s).nodes==1


def test_archive_diversity_and_cell_replacement():
    one=GraphSpec((GraphNode('a','base',kind='ridge'),),'a')
    two=_spec()
    q=MapElites()
    assert q.add(_c(one,1.))
    assert not q.add(_c(one,2.))
    assert q.add(_c(one,.5))
    assert q.add(_c(two,1.5))
    assert len(q.cells)==2
    assert len(q.rows())==2


def test_novelty_self_and_other():
    s1=describe(GraphSpec((GraphNode('a','base',kind='ridge'),),'a'))
    s2=describe(_spec())
    assert novelty(s1,[])==1.
    assert novelty(s1,[s1])==0.
    assert novelty(s2,[s1])>0


def test_bandit_learns_without_banning_exploration():
    b=MutationBandit(('good','bad'),epsilon=0,exploration=0)
    rng=random.Random(3)
    for _ in range(12):
        b.update('good',1.0,.1)
        b.update('bad',0.0,.1)
    assert all(b.choose(rng)=='good' for _ in range(30))
    assert b.report()['good']['trials']==12


def test_bandit_unseen_always_eligible():
    b=MutationBandit(('a','b'),epsilon=0,exploration=.35)
    rng=random.Random(42)
    first=b.choose(rng)
    b.update(first,0.5,0.)
    assert b.choose(rng)!=first


def test_cost_model_finite_and_delayed():
    m=OnlineCostModel(minimum_observations=6)
    shape=describe(_spec())
    assert m.estimate(shape) is None
    for s in (.03,.04,.05,.04,.06,.03):
        m.add(shape,s)
    assert 0<m.estimate(shape)<2
    assert m.estimate(shape)==m.estimate(shape)


def test_invalid_settings():
    with pytest.raises(ValueError):
        IntelligentConfig(mode='novelty_only')
    with pytest.raises(ValueError):
        MutationBandit(('x','x'))


@pytest.mark.parametrize('mode',['adaptive','random_growth','residual_growth'])
def test_fit_predict_and_audit(mode):
    X,y=_reg(125)
    cfg=IntelligentConfig(
        growth=GrowthConfig(rounds=2,proposals_per_round=3,max_evaluations=5,
                            max_nodes=5,max_estimated_fits=18,n_folds=2,
                            max_search_seconds=10, random_state=21,
                            bases=('ridge','tree','extra_tree')),
        mode=mode, mutations=('replace','branch','tune','residual','prune'),
        use_cost_surrogate=False,
    )
    out=intelligent_grow_graph(X[:105],y[:105],config=cfg)
    pred=out.model.predict(X[105:])
    assert pred.shape==(20,) and np.isfinite(pred).all()
    d=out.to_dict()
    assert d['schema']=='evoformer.intelligent_growth.v1'
    assert d['selected_hash']==out.selected_spec.fingerprint()
    assert d['full_evaluations']<=cfg.growth.max_evaluations
    assert len(d['archive'])>=1 and len(d['history'])>=1
    assert len(d['split_hash'])==64
    assert 'external' not in ' '.join(d.keys())
    json.dumps(d)


def test_identical_seed_reproducible_initial_state_and_datasets():
    X,y=_reg(130)
    c=IntelligentConfig(growth=GrowthConfig(rounds=1,proposals_per_round=2,
       max_evaluations=2,max_nodes=3,max_estimated_fits=12,n_folds=2,
       random_state=9,bases=('ridge','tree')),
       mode='random_growth',mutations=('tune',),use_cost_surrogate=False)
    a=intelligent_grow_graph(X,y,config=c)
    b=intelligent_grow_graph(X,y,config=c)
    assert a.split_hash==b.split_hash
    assert a.selected_spec.fingerprint()==b.selected_spec.fingerprint()
    assert np.allclose(a.model.predict(X[:3]),b.model.predict(X[:3]))


def test_heldout_labels_cannot_enter_development_search():
    X,y=_reg(130)
    cfg=IntelligentConfig(growth=GrowthConfig(rounds=1,proposals_per_round=2,max_evaluations=2,
            max_nodes=3,max_estimated_fits=12,n_folds=2,random_state=8,bases=('ridge','tree')),
            mode='random_growth',mutations=('tune',),use_cost_surrogate=False)
    a=intelligent_grow_graph(X[:100],y[:100],config=cfg)
    bad_y=y.copy();bad_y[100:]=10000
    b=intelligent_grow_graph(X[:100],bad_y[:100],config=cfg)
    assert a.selected_spec.fingerprint()==b.selected_spec.fingerprint()
    assert a.split_hash==b.split_hash


def test_signature_ignores_labels_but_not_wiring():
    a=_spec()
    b=GraphSpec((GraphNode('x','base',kind='ridge',params={'alpha':1}),
                 GraphNode('y','base',kind='tree',params={'max_depth':2}),
                 GraphNode('z','stack',parents=('x','y')),
                 GraphNode('w','base',kind='ridge',parents=('z',),params={'alpha':1})), 'w')
    assert architecture_signature(a)==architecture_signature(b)
    assert a.fingerprint()!=b.fingerprint()

def test_group_bandit_favors_successful_action_family():
    b=MutationBandit(('residual','tune','prune','restart'),epsilon=0,exploration=0)
    for _ in range(20):
        b.update('residual',1.,.1)
        b.update('tune',0.,.1)
        b.update('prune',0.,.1)
        b.update('restart',0.,.1)
    assert b.choose(random.Random(42))=='residual'


def test_diverse_roots_charged_to_same_evaluation_budget():
    X,y=_reg(115)
    g=GrowthConfig(rounds=1,proposals_per_round=2,max_evaluations=3,
       max_nodes=3,max_estimated_fits=12,n_folds=2,
       random_state=10,bases=('ridge','tree','extra_tree'))
    c=IntelligentConfig(growth=g,initial_population=('ridge','tree','extra_tree'),
         mode='random_growth',mutations=('tune',),use_cost_surrogate=False)
    out=intelligent_grow_graph(X,y,config=c)
    assert out.full_evaluations==3
    assert [h['action'] for h in out.history if h['status']=='ok'] == ['initial','seed','seed']


def test_contextual_action_prefers_partition_when_signal_high():
    from evoformer.intelligent_growth import contextual_action
    acts=('branch','tune','feature')
    rng=random.Random(7)
    selected=[contextual_action(rng,{'partition':8.,'linear':0,'nonlinear':0},acts) for _ in range(400)]
    assert selected.count('branch')>300
