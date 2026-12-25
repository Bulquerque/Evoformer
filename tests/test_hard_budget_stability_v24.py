"""New v2.4 acceptance tests for true resampling stability and deadlines."""
import json
import numpy as np
import pytest

from evoformer import GrowthConfig, MorphogenesisConfig, morphogenetic_search
from evoformer.hard_budget import morphogenetic_search_isolated,SearchBudgetExceeded
from evoformer.isolation import ResourceLimits


def samples():
    rng=np.random.default_rng(456)
    X=rng.normal(size=(116,5))
    y=1.5*X[:,0]+.8*np.cos(X[:,1]*2)+rng.normal(0,.15,size=116)
    return X,y


def minimal_config(*,stability_repeats=0,stability_weight=0.,override=0):
    growth=GrowthConfig(rounds=2,proposals_per_round=2,
        max_evaluations=4,max_nodes=4,max_estimated_fits=16,n_folds=2,
        random_state=12,bases=('ridge','tree','extra_tree'),max_search_seconds=20,
        selection_complexity=0., selection_time=0.)
    return MorphogenesisConfig(growth=growth,arm='random',cache=True,
        diversity=False,base_seed_pool=('ridge','tree'),
        contextual_override_probability=override,
        stability_repeats=stability_repeats,stability_weight=stability_weight)


def test_retraining_stability_is_actual_and_auditable():
    X,y=samples()
    c=minimal_config(stability_repeats=2,stability_weight=.2)
    result=morphogenetic_search(X,y,config=c)
    rows=[v for v in result.history if v['status']=='ok']
    assert rows and all(np.isfinite(v['retrain_stability']) for v in rows)
    assert all(v['retrain_stability']>=0 for v in rows)
    assert all(v['stability_repeats']==2 for v in rows)
    assert all(np.isfinite(result.model.predict(X[:8])))
    raw=result.to_dict(); assert raw['config']['stability_repeats']==2
    assert raw['archive'] and all(x['retrain_stability'] is not None for x in raw['archive'])
    json.dumps(raw)


def test_no_penalty_keeps_stability_evaluation_diagnostic():
    X,y=samples()
    a=morphogenetic_search(X,y,config=minimal_config(stability_repeats=0))
    b=morphogenetic_search(X,y,config=minimal_config(stability_repeats=1))
    assert a.selected_spec.fingerprint()==b.selected_spec.fingerprint()
    assert np.allclose(a.model.predict(X[:12]),b.model.predict(X[:12]),atol=1e-10)
    assert any(x.get('retrain_stability') is not None for x in b.history)


def test_stability_configuration_rejects_invalid():
    with pytest.raises(ValueError):minimal_config(stability_repeats=0,stability_weight=.1)
    with pytest.raises(ValueError):minimal_config(stability_repeats=-1)
    with pytest.raises(ValueError):minimal_config(override=1.5)


def test_hard_wall_timeout_kills_worker():
    X,y=samples()
    with pytest.raises(SearchBudgetExceeded) as exc:
        morphogenetic_search_isolated(X,y,config=minimal_config(),
            limits=ResourceLimits(seconds=.015,rss_mib=1536,poll_seconds=.005))
    assert exc.value.status=='timeout'


def test_process_isolated_search_returns_model_and_report():
    X,y=samples()
    result,report=morphogenetic_search_isolated(X,y,config=minimal_config(),
        limits=ResourceLimits(seconds=25,rss_mib=1536,poll_seconds=.02))
    assert result.evaluated <= 4
    assert report.status=='ok' and report.wall_seconds>0
    assert np.isfinite(result.model.predict(X[-7:])).all()
    assert report.sampled_peak_rss_mib>0


def test_hard_cpu_timeout_is_checked_within_worker_runtime():
    X,y=samples()
    with pytest.raises(SearchBudgetExceeded) as exc:
        morphogenetic_search_isolated(X,y,config=minimal_config(),
          limits=ResourceLimits(seconds=25,rss_mib=1536,poll_seconds=.005),
          max_cpu_seconds=.001)
    assert exc.value.status=='cpu_limit'


def test_stability_penalty_changes_objective_by_measured_amount():
    X,y=samples()
    a=morphogenetic_search(X,y,config=minimal_config(stability_repeats=1,stability_weight=0))
    b=morphogenetic_search(X,y,config=minimal_config(stability_repeats=1,stability_weight=.4))
    initial_a=next(x for x in a.history if x.get('action')=='initial')
    initial_b=next(x for x in b.history if x.get('action')=='initial')
    objective_difference=(initial_b['objective']-initial_a['objective'])
    inference_penalty_difference=(initial_b['infer_ms']-initial_a['infer_ms'])*a.configuration.objective_latency
    assert np.isclose(objective_difference-inference_penalty_difference,
                      .4*initial_b['retrain_stability'],atol=1e-7)
    assert np.isclose(initial_a['retrain_stability'],initial_b['retrain_stability'])


def test_isolated_rss_cap_is_enforced_best_effort():
    X,y=samples()
    with pytest.raises(SearchBudgetExceeded) as exc:
        morphogenetic_search_isolated(X,y,config=minimal_config(),
           limits=ResourceLimits(seconds=20,rss_mib=25,poll_seconds=.005))
    assert exc.value.status=='memory_limit'
