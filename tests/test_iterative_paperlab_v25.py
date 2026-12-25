import numpy as np
import pytest
from evoformer import GrowthConfig, MorphogenesisConfig, morphogenetic_search
from examples.iterative_paperlab_v25 import VARIANTS,BUNDLES,SINGLES,merge_strict,metrics,summarized
import pandas as pd


def _config(**kw):
    return MorphogenesisConfig(growth=GrowthConfig(rounds=1,proposals_per_round=2,max_evaluations=4,max_nodes=5,
     max_estimated_fits=25,n_folds=2,random_state=12,bases=('ridge','tree','extra_tree')),
     base_seed_pool=('ridge','tree'),**kw)


def test_tail_cvar_can_be_switched_off_and_changes_objective_only_when_on():
    rng=np.random.default_rng(41)
    X=rng.normal(size=(110,4));y=X[:,0]+rng.normal(size=110)
    a=morphogenetic_search(X,y,config=_config())
    b=morphogenetic_search(X,y,config=_config(tail_risk_weight=.4))
    first_a=next(x for x in a.history if x['status']=='ok')
    first_b=next(x for x in b.history if x['status']=='ok')
    assert first_a['rmse']==pytest.approx(first_b['rmse'])
    assert first_b['tail_rmse']>=first_b['rmse']
    assert first_b['objective']-first_a['objective']==pytest.approx(.4*first_b['tail_rmse']/b.scale, abs=1e-3)

@pytest.mark.parametrize('kw',[{'tail_fraction':0},{'tail_fraction':1.01},{'tail_risk_weight':-1},{'tail_risk_weight':float('nan')}])
def test_invalid_cvar_configuration(kw):
    with pytest.raises(ValueError):_config(**kw)


def test_ablation_registry_has_non_conflicting_packages():
    assert len(SINGLES)>=10 and len(BUNDLES)>=3
    assert all(k in VARIANTS for k in BUNDLES)
    for name,(a,b) in BUNDLES.items():assert VARIANTS[name]==merge_strict(SINGLES[a],SINGLES[b])


def test_merge_rejects_parameter_conflicts():
    with pytest.raises(ValueError):merge_strict({'local_search':True},{'local_search':False})


def test_screening_gate_grouped_by_task_not_seeds():
    rows=[]
    for task in ('one','two','three','four'):
      for seed in (7,17):
       rows.extend([dict(task=task,seed=seed,variant='baseline',rmse=1.,cpu=1.),
                    dict(task=task,seed=seed,variant='candidate',rmse=.98,cpu=1.1)])
    got=summarized(pd.DataFrame(rows),'candidate')
    assert got['accept'] and got['n_tasks']==4 and got['n_pairs']==8


def test_tail_rmse_is_at_least_overall_rmse():
    a,b=metrics([1,2,3,4,5],[1,2,3,4,7])
    assert b>=a>=0

@pytest.mark.parametrize('kwargs',[{'use_mutation_bandit':False},
                                   {'pareto_parent_sampling':True}])
def test_new_search_controls_remain_valid_reproducible(kwargs):
    rng=np.random.default_rng(10)
    X=rng.normal(size=(103,3));y=.7*X[:,0]+rng.normal(size=103)
    a=morphogenetic_search(X,y,config=_config(**kwargs))
    b=morphogenetic_search(X,y,config=_config(**kwargs))
    assert a.selected_spec.fingerprint()==b.selected_spec.fingerprint()
    assert a.evaluated<=4 and b.evaluated<=4
    assert np.all(np.isfinite(a.model.predict(X[:15])))
