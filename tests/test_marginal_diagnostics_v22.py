import numpy as np
import pytest
from evoformer import conditional_marginal_sites, GraphSpec, GraphNode, GraphModel
from evoformer.morphogenesis import MorphogenesisConfig, morphogenetic_search
from evoformer.growth import GrowthConfig


def test_conditional_scores_residual_predictor_vs_irrelevant():
    rng=np.random.default_rng(100)
    good=rng.normal(size=140)
    bad=rng.normal(size=140)
    noise=rng.normal(0,.2,size=140)
    y=2*good+noise
    values={'out':np.zeros(140),'informative':good,'irrelevant':bad}
    scores=conditional_marginal_sites(values,y,output_id='out',random_state=15)
    assert scores['informative']>.8
    assert scores['informative']>scores['irrelevant']+.5
    assert all(0<=s<=1 for s in scores.values())


def test_output_calibration_can_receive_positive_score():
    x=np.linspace(-2,2,140)
    y=x*x+np.sin(3*x)*.04
    scores=conditional_marginal_sites({'root':x,'out':x},y,output_id='out')
    assert scores['out']>.4


def test_diagnostic_finiteness_and_input_contract():
    x=np.arange(30.)
    with pytest.raises(ValueError):
        conditional_marginal_sites({'other':x},x,output_id='missing')
    with pytest.raises(ValueError):
        conditional_marginal_sites({'out':x*float('nan')},x,output_id='out')
    scores=conditional_marginal_sites({'out':x,'features':np.ones((30,2))},x,output_id='out')
    assert 'features' not in scores
    with pytest.raises(ValueError):
        MorphogenesisConfig(local_site_strategy='garbage')


def test_local_strategy_works_with_compiled_multi_node_graph():
    rng=np.random.default_rng(12)
    X=rng.normal(size=(120,5))
    y=2*X[:,0]-X[:,1]**2+rng.normal(0,.3,size=120)
    initial=GraphSpec((GraphNode('linear','base',kind='ridge'),
                       GraphNode('tree','base',kind='tree',params={'max_depth':3}),
                       GraphNode('out','mean',parents=('linear','tree'))),'out')
    g=GrowthConfig(rounds=2,proposals_per_round=3,max_evaluations=5,
                   max_nodes=7,max_estimated_fits=75,n_folds=2,
                   max_search_seconds=30,random_state=4,
                   bases=('ridge','tree','extra_tree'))
    for strategy in ('correlation','conditional','random'):
        cfg=MorphogenesisConfig(growth=g,arm='guided',local_search=True,
                local_site_strategy=strategy,local_probability=.8,
                local_exploration=0,base_seed_pool=('ridge','tree'))
        out=morphogenetic_search(X,y,initial=initial,config=cfg)
        assert len(out.model.predict(X[:5]))==5
        assert out.evaluated<=5
        assert out.to_dict()['local_site_strategy']==strategy
        diag=[r for r in out.history if r.get('action')=='diagnose_nodes']
        assert diag and diag[0]['strategy']==strategy
        if strategy=='random':
            assert diag[0]['scores']=={}
        if strategy=='conditional':
            assert all(0<=v<=1 for v in diag[0]['scores'].values())


def test_paired_gate_requires_predictive_gain_and_handles_invalid():
    from evoformer.morphogenesis import paired_gate
    y=np.linspace(-1,1,40)
    old=y+1.0
    new=y+0.2
    score=paired_gate(old,new,y,strength=1)
    assert score['accepted'] and score['paired_mse_gain']>.5
    assert not paired_gate(new,old,y,strength=1)['accepted']
    with pytest.raises(ValueError):paired_gate(old,new[:8],y)
    with pytest.raises(ValueError):MorphogenesisConfig(selection_gate='madeup')


def test_gate_search_is_executable_and_logged():
    rng=np.random.default_rng(8)
    X=rng.normal(size=(120,4));y=3*X[:,0]+.4*rng.normal(size=len(X))
    cfg=MorphogenesisConfig(growth=GrowthConfig(rounds=1,proposals_per_round=3,
             max_evaluations=4,max_nodes=5,max_estimated_fits=25,n_folds=2,
             max_search_seconds=15,random_state=4,bases=('ridge','tree','extra_tree')),
             selection_gate='paired_se',gate_strength=.75,
             base_seed_pool=('ridge','tree'),local_search=False)
    out=morphogenetic_search(X,y,config=cfg)
    assert any(row.get('gate') is not None for row in out.history if row['status']=='ok')
    assert len(out.model.predict(X[:4]))==4
