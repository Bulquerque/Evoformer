from dataclasses import replace
import pytest
from evoformer import GrowthConfig, MorphogenesisConfig, lean_morphogenesis_config

def test_lean_preset_is_explicit_and_diagnostics_off():
    growth=GrowthConfig(max_evaluations=6,max_nodes=8,bases=('ridge','tree','extra_tree'))
    cfg=lean_morphogenesis_config(growth=growth, max_nodes=3)
    assert cfg.arm=='random' and not cfg.use_mutation_bandit
    assert not cfg.diagnostics_enabled and cfg.growth.max_nodes==3
    assert growth.max_nodes==8  # immutable original preserved

def test_diagnostics_can_be_disabled_without_changing_guided_arm():
    cfg=MorphogenesisConfig(diagnostics_enabled=False,arm='guided')
    assert cfg.arm=='guided' and cfg.diagnostics_enabled is False

@pytest.mark.parametrize('n', [-2,1,41])
def test_lean_rejects_invalid_graph_caps(n):
    with pytest.raises(ValueError): lean_morphogenesis_config(max_nodes=n)

def test_lean_rejects_conflicting_switches():
    with pytest.raises(ValueError): lean_morphogenesis_config(use_mutation_bandit=True)

def test_reproducible_preset_has_no_timing_based_reward():
    from evoformer import reproducible_morphogenesis_config
    cfg=reproducible_morphogenesis_config()
    assert cfg.objective_latency==0.0
    assert cfg.normalize_bandit_reward_by_cpu is False
    assert cfg.reuse_champion_diagnostics is False
    assert cfg.diagnostic_calibration=='permutation'

def test_reproducible_search_repeatability_small_case():
    import numpy as np
    from evoformer import morphogenetic_search,reproducible_morphogenesis_config
    rng=np.random.default_rng(2707)
    X=rng.normal(size=(110,5));y=.5*X[:,0]-.8*X[:,1]+rng.normal(size=110)*.2
    g=GrowthConfig(rounds=8,proposals_per_round=4,max_evaluations=12,
                   max_nodes=5,max_search_seconds=15.,
                   bases=('ridge','tree','extra_tree'),random_state=71)
    specs=[];preds=[]
    for _ in range(2):
        outcome=morphogenetic_search(X,y,config=reproducible_morphogenesis_config(growth=g,permutations=19))
        specs.append(outcome.selected_spec.fingerprint())
        preds.append(outcome.model.predict(X[:10]))
    assert specs[0]==specs[1]
    np.testing.assert_array_equal(preds[0],preds[1])

def test_literal_null_task_name_survives_csv_import(tmp_path):
    """pandas' default NA parsing would silently erase the 'null' task."""
    import pandas as pd
    p=tmp_path/'benchmark.csv'
    pd.DataFrame([{'task':'null','rmse':.5}, {'task':'linear','rmse':.7}]).to_csv(p,index=False)
    t=pd.read_csv(p,keep_default_na=False)
    assert t.task.tolist()==['null','linear']
