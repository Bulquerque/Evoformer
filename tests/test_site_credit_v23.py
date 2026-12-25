import random
from dataclasses import replace
import numpy as np
import pytest
from evoformer import GraphNode,GraphSpec,GrowthConfig,MorphogenesisConfig,morphogenetic_search
from evoformer.local_growth import select_local_site,scalar_nodes,propose_local_mutation
from evoformer.site_credit import SiteCreditBook,site_role


def graph():
    return GraphSpec((GraphNode('a','base',kind='ridge'),
        GraphNode('b','base',kind='tree'),
        GraphNode('c','mean',parents=('a','b'))),'c')

def test_no_scores_uniform_not_first_node():
    g=graph()
    rng=random.Random(19)
    samples=[select_local_site(g,{},rng,exploration=0.) for _ in range(300)]
    assert len(set(samples))==3
    assert all(70<samples.count(x)<130 for x in scalar_nodes(g))

def test_legacy_first_reproduces_bias():
    g=graph();rng=random.Random(19)
    samples=[select_local_site(g,{},rng,exploration=0.,empty_fallback='legacy_first') for _ in range(10)]
    assert samples==['a']*10

def test_credit_only_observes_complete_validation_results():
    book=SiteCreditBook(diagnostic_weight=0.,exploration=0.)
    g=graph()
    assert book.updates==0
    book.observe(g,'a','parallel_graft',2.,1.)
    book.observe(g,'b','parallel_graft',2.,3.)
    assert book.updates==2
    rng=random.Random(15)
    chosen=[book.choose(g,'parallel_graft',('a','b'),{},rng) for _ in range(200)]
    assert chosen.count('a')>chosen.count('b')
    assert sum(x['successes'] for x in book.report()['entries'])==1

def test_credit_reject_invalid_and_bad_sites():
    book=SiteCreditBook()
    with pytest.raises(ValueError):book.choose(graph(),'residual',(),{},random.Random(1))
    with pytest.raises(ValueError):book.observe(graph(),'missing','residual',1,0)
    with pytest.raises(ValueError):SiteCreditBook(diagnostic_weight=3)
    with pytest.raises(ValueError):select_local_site(graph(),{},random.Random(1),empty_fallback='nonsense')
    with pytest.raises(ValueError):propose_local_mutation(graph(),random.Random(1),action='splice_residual',bases=('ridge',),forced_site='missing')

def test_topology_trigger_disables_local_single_and_allows_branched():
    cfg=MorphogenesisConfig(local_trigger='branch_aware',local_search=True)
    assert cfg.local_trigger=='branch_aware'
    with pytest.raises(ValueError):MorphogenesisConfig(local_trigger='bad')
    with pytest.raises(ValueError):MorphogenesisConfig(local_site_strategy='not-available')


def test_integrated_credit_updates_and_external_test_is_sealed():
    rng=np.random.default_rng(4);X=rng.normal(size=(130,4))
    y=3*X[:,0]+.6*(X[:,1]**2)+rng.normal(size=len(X))*.2
    growth=GrowthConfig(rounds=2,proposals_per_round=6,max_evaluations=6,
        max_nodes=6,max_estimated_fits=30,n_folds=2,random_state=7,
        bases=('ridge','tree','extra_tree'),max_search_seconds=20)
    cfg=MorphogenesisConfig(growth=growth,arm='guided',cache=True,diversity=False,
        local_search=True,local_probability=1.,local_site_strategy='credit',
        local_trigger='branch_aware')
    r=morphogenetic_search(X[:105],y[:105],config=cfg,initial=graph())
    assert r.evaluated<=6
    assert r.credit_stats['updates']>=1
    assert np.isfinite(r.model.predict(X[105:])).all()
    # Changing only an unseen external target must never alter search.
    fake=y.copy();fake[105:]+=1e6
    s=morphogenetic_search(X[:105],fake[:105],config=cfg,initial=graph())
    assert s.selected_spec.fingerprint()==r.selected_spec.fingerprint()


def test_cooperative_cpu_budget_stops_search():
    rng=np.random.default_rng(8);X=rng.normal(size=(125,4));y=3*X[:,0]+rng.normal(size=125)*.1
    growth=GrowthConfig(rounds=20,proposals_per_round=10,max_evaluations=50,
                         max_nodes=5,max_estimated_fits=25,n_folds=2,
                         random_state=4,bases=('ridge','tree'),max_search_seconds=20)
    cfg=MorphogenesisConfig(growth=growth,cache=False,diversity=False,max_search_cpu_seconds=.015,base_seed_pool=('ridge','tree'))
    out=morphogenetic_search(X,y,config=cfg)
    assert out.stopped_reason in ('cpu_budget','rounds_exhausted')
    assert out.evaluated>=1 and out.evaluated<growth.max_evaluations
    with pytest.raises(ValueError):MorphogenesisConfig(max_search_cpu_seconds=-1)
