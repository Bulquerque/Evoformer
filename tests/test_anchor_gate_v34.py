import numpy as np
import pytest
from evoformer import fit_guarded_evo, GrowthConfig,reproducible_morphogenesis_config

def _cfg():
    g=GrowthConfig(rounds=2,proposals_per_round=3,max_evaluations=6,max_nodes=5,
      max_estimated_fits=50,n_folds=2,max_search_seconds=20.,
      bases=('ridge','tree','extra_tree'),random_state=34)
    return reproducible_morphogenesis_config(growth=g,permutations=19,
       base_seed_pool=('ridge','tree','extra_tree'))

@pytest.mark.parametrize('policy',['best_gate','guarded_evo'])
def test_gate_records_counts_and_finite_predictions(policy):
    r=np.random.default_rng(314)
    X=r.normal(size=(136,5));y=2*X[:,0]+r.normal(size=136)*.3
    res=fit_guarded_evo(X,y,config=_cfg(),policy=policy)
    assert res.fit_rows+res.gate_rows==136
    assert res.gate_rows>0
    assert res.selected in ('Evoformer','RandomForest80','XGBoost80')
    assert set(res.gate_scores)=={'Evoformer','RandomForest80','XGBoost80'}
    assert np.isfinite(res.predict(X[:5])).all()

@pytest.mark.parametrize('bad', ['bad', '', None])
def test_reject_unknown_policy(bad):
    X=np.ones((120,2));y=np.zeros(120)
    with pytest.raises(ValueError):fit_guarded_evo(X,y,config=_cfg(),policy=bad)
