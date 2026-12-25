"""Unit / integration tests for opt-in calibration; no claims of statistical power."""
from dataclasses import replace
import numpy as np
import pytest
from evoformer.calibrated_guidance import calibrated_residual_guidance
from evoformer import MorphogenesisConfig, GrowthConfig, morphogenetic_search


def test_permutation_determinism_and_null_gate():
    rng=np.random.default_rng(1234)
    X=rng.normal(size=(64,18)); residual=rng.normal(size=64)
    a=calibrated_residual_guidance(X,residual,seed=17)
    b=calibrated_residual_guidance(X,residual,seed=17)
    assert a==b and 0<=a.strength<=1
    assert a.permutations==63
    assert a.diagnostic_rows==len(X)
    assert all(0<=p<=1 for p in a.permutation_tail.values())


def test_positive_linear_signal_has_guidance():
    rng=np.random.default_rng(42)
    X=rng.normal(size=(120,8)); residual=3*X[:,3]+rng.normal(size=120)*.20
    a=calibrated_residual_guidance(X,residual,seed=33)
    assert a.strength>0
    assert a.raw['dominant_feature']==3


def test_invalid_calibration_config():
    for opt in (dict(diagnostic_calibration='nope'),
                dict(diagnostic_alpha=0),dict(diagnostic_permutations=3)):
        with pytest.raises(ValueError): MorphogenesisConfig(**opt)


def test_guidance_runs_without_test_labels_and_records_every_round():
    rng=np.random.default_rng(18)
    X=rng.normal(size=(110,5)); y=1.6*X[:,0]+.3*rng.normal(size=110)
    g=GrowthConfig(rounds=2,proposals_per_round=3,max_evaluations=5,
                   max_nodes=4,max_estimated_fits=20,n_folds=2,
                   max_search_seconds=15.,bases=('ridge','tree','extra_tree'),
                   random_state=17)
    conf=MorphogenesisConfig(growth=g,diagnostic_calibration='permutation',
         contextual_override_probability=.7)
    result=morphogenetic_search(X,y,config=conf)
    assert len(result.model.predict(X[:5]))==5
    assert any(x['status']=='diagnostic_calibration' for x in result.history)
    assert all(0<=x.get('diagnostic_strength',0)<=1
               for x in result.history if x['status']=='ok')
    assert result.evaluated<=g.max_evaluations


def test_preset_only_changes_opt_in_policy():
    from evoformer import calibrated_morphogenesis_config
    original=MorphogenesisConfig()
    new=calibrated_morphogenesis_config()
    assert original.diagnostic_calibration=='none'
    assert new.diagnostic_calibration=='permutation'
    assert new.contextual_override_probability==.7
    with pytest.raises(ValueError):
        calibrated_morphogenesis_config(diagnostic_calibration='none')
