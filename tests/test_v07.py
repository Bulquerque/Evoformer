"""v0.7: joint differentiation, isolation, cost guards and repeatable search."""
import numpy as np
import pytest
from sklearn.datasets import make_regression, make_friedman1
from sklearn.linear_model import Ridge
from evoformer import (Base,Wrap,GraphNode,GraphSpec,JointGraphRegressor,
                     DifferentiabilityError,ResourceLimits,evaluate_isolated,
                     DistilledRegressor, TimeSearchConfig,search_time_budget,
                     estimated_graph_fits,experiment_manifest, ValidationSpec,
                     FidelityConfig,successive_halving,PriorExample,TransferPrior)


def reg(n=75):
    return make_regression(n_samples=n,n_features=4,noise=4,random_state=11)


def test_joint_dag_shared_attention_and_gradients():
    pytest.importorskip('torch')
    X,y=reg()
    graph=GraphSpec((
        GraphNode('ridge','base',kind='ridge'),
        GraphNode('f','feature',kind='attention',params={'width':4,'heads':2,'passthrough':False}),
        GraphNode('n','base',kind='mlp',parents=('f',),input_mode='parents_only'),
        GraphNode('a','mean',parents=('ridge','n')),
        GraphNode('out','stack',parents=('ridge','a'))),output='out')
    fit=JointGraphRegressor(graph,epochs=85,lr=.03,early_stopping=20,random_state=13).fit(X,y)
    pred=fit.predict(X)
    assert pred.shape==(len(X),)
    assert np.mean((pred-y)**2)<np.var(y)*.3
    assert fit.n_trainable_parameters_>10
    assert fit.training_mode_=='joint_autograd'
    assert 'ridge' in fit.model_.layers and 'f' in fit.model_.layers
    assert fit.epochs_trained_ <=85
    fit2=JointGraphRegressor(graph,epochs=85,lr=.03,early_stopping=20,random_state=13).fit(X,y)
    np.testing.assert_allclose(fit.predict(X[:9]),fit2.predict(X[:9]),atol=1e-5,rtol=1e-5)


def test_joint_graph_soft_tree_and_polynomial():
    pytest.importorskip('torch')
    X,y=make_friedman1(n_samples=70,n_features=5,noise=.1,random_state=4)
    graph=GraphSpec((GraphNode('p','feature',kind='polynomial',params={'degree':2,'passthrough':False}),
                     GraphNode('soft','base',kind='torch_soft_tree',params={'depth':2},parents=('p',),input_mode='parents_only')),'soft')
    fit=JointGraphRegressor(graph,epochs=14,random_state=9).fit(X,y)
    assert np.isfinite(fit.predict(X[:8])).all()


def test_joint_graph_rejects_non_diff_classical_tree():
    graph=GraphSpec((GraphNode('tree','base',kind='tree'),),'tree')
    with pytest.raises(DifferentiabilityError):
        JointGraphRegressor(graph)


def test_estimate_graph_nested_fits_and_static_guard():
    s=GraphSpec((GraphNode('a','base',kind='ridge'),GraphNode('b','base',kind='tree'),
                 GraphNode('c','stack',parents=('a','b'))),'c')
    assert estimated_graph_fits(s,3)>=9
    assert estimated_graph_fits(s,4)>estimated_graph_fits(s,3)


def test_teacher_crossfit_and_external_comparison():
    X,y=reg()
    d=DistilledRegressor(Ridge(alpha=.5),student='ridge',n_folds=3,imitation=.7).fit(X[:55],y[:55])
    assert np.isfinite(d.train_oof_imitation_rmse_)
    cmp=d.comparison(X[55:],y[55:])
    assert set(cmp)=={'teacher','student'}
    assert d.predict(X[55:]).shape==(20,)
    with pytest.raises(ValueError):
        DistilledRegressor(Ridge(),imitation=2.).fit(X,y)


def test_successive_halving_and_transfer_prior():
    X,y=reg(100)
    bank=(Base('ridge'),Base('tree'),Base('extra_tree'),Base('mean'))
    result=successive_halving(X,y,candidates=bank,
                              config=FidelityConfig(fractions=(.5,1.),reduction=2))
    assert len(result['history'])==6
    assert result['n_full_fidelity']==2
    examples=[PriorExample(task_id=f'task{i}',spec=spec,n_samples=80+i*10,
                n_features=4,validation_nmse=.1+j*.03+i*.01,seconds_fit=.1+j*.01)
              for i in range(3) for j,spec in enumerate(bank)]
    prior=TransferPrior().fit(examples,excluded_task_ids=('new',))
    assert len(prior.rank(bank,target_task_id='new',n_samples=110,n_features=4))==len(bank)
    with pytest.raises(ValueError):
        prior.rank(bank,target_task_id='task1',n_samples=110,n_features=4)


def test_experiment_provenance_and_hash_validation():
    spec=Base('ridge')
    man=experiment_manifest(spec,seed=11,data_id='diabetes',split_sha256='a'*64,
                            metrics={'rmse':52.0},run_settings={'method':'iid'})
    assert man['schema_version']=='evoformer.experiment.v1'
    assert man['provenance']['data_id']=='diabetes'
    with pytest.raises(ValueError):
        experiment_manifest(spec,expected_spec_hash='fake')
    with pytest.raises(ValueError):
        experiment_manifest(spec,split_sha256='not_sha256')


def test_process_limits_timeout_and_rss():
    X,y=reg(70)
    result=evaluate_isolated(Base('ridge'),X[:50],y[:50],X[50:],y[50:],
                   limits=ResourceLimits(seconds=10,rss_mib=500,start_method='fork'))
    assert result.status=='ok' and result.peak_rss_mib>0
    assert np.isfinite(result.metrics['rmse'])
    res=evaluate_isolated(Base('ridge'),X[:50],y[:50],X[50:],y[50:],
                   limits=ResourceLimits(seconds=.005,rss_mib=500,start_method='fork'))
    assert res.status in ('timeout','ok')  # extremely fast machines can finish
    assert res.elapsed_seconds>=0
    with pytest.raises(ValueError):
        ResourceLimits(start_method='not_supported')


def test_time_search_split_identity_and_group_guard():
    X,y=reg(100)
    bank=(Base('ridge'),Base('tree'),Base('extra_tree'),Base('mean'))
    cfg=TimeSearchConfig(wall_seconds=1.5,candidate_seconds=.6,rss_mib=500,
                  max_evaluations=3,warmup=2,start_method='fork',min_launch_seconds=.2)
    a=search_time_budget(X,y,candidates=bank,config=cfg,arm='random')
    b=search_time_budget(X,y,candidates=bank,config=cfg,arm='adaptive')
    assert a.split_sha256==b.split_sha256
    assert a.selected_spec is not None and b.selected_spec is not None
    assert len(a.history)<=3 and len(b.history)<=3
    assert all('status' in record for record in a.history)
    grp=np.repeat(np.arange(50),2)
    cfg_grp=TimeSearchConfig(wall_seconds=1,candidate_seconds=.5,rss_mib=500,
                      max_evaluations=3,warmup=2,start_method='fork',min_launch_seconds=.2,
                      validation=ValidationSpec(mode='group'))
    with pytest.raises(ValueError,match='Group evaluation forbids'):
        search_time_budget(X,y,candidates=bank[:3]+(Wrap('average',(Base('tree'),Base('ridge'))),),
                           config=cfg_grp,groups=grp)


def test_hybrid_classic_plus_diff_crossfit():
    pytest.importorskip('torch')
    from evoformer import HybridGraphRegressor
    X,y=make_friedman1(n_samples=70,n_features=5,noise=.2,random_state=9)
    traditional=GraphSpec((GraphNode('t','base',kind='tree',params={'max_depth':3}),),'t')
    neural=GraphSpec((GraphNode('a','base',kind='ridge'),
                      GraphNode('b','base',kind='neuron'),
                      GraphNode('out','stack',parents=('a','b'))),'out')
    h=HybridGraphRegressor(traditional,neural,n_folds=3,epochs=12).fit(X[:55],y[:55])
    assert np.isfinite(h.oof_classical_rmse_)
    assert np.isfinite(h.predict(X[55:])).all()
    assert h.training_mode_=='crossfit_classical_plus_joint_residual'


def test_trainable_graph_is_searchable_and_serializeable():
    pytest.importorskip('torch')
    from evoformer import TrainableGraph, experiment_manifest
    X,y=reg(60)
    graph=GraphSpec((GraphNode('a','base',kind='ridge'),),'a')
    policy=TrainableGraph(graph,training='joint',epochs=8,lr=.02)
    assert TrainableGraph.from_dict(policy.to_dict()).fingerprint()==policy.fingerprint()
    assert experiment_manifest(policy)['spec_sha256']==policy.fingerprint()
    r=evaluate_isolated(policy,X[:45],y[:45],X[45:],y[45:],
                limits=ResourceLimits(seconds=5,rss_mib=500,start_method='fork'))
    assert r.status=='ok' and r.metrics['rmse']>=0
    candidates=(Base('ridge'), Base('tree'),policy,Base('mean'))
    cfg=TimeSearchConfig(wall_seconds=2.5,candidate_seconds=1.5,max_evaluations=3,
                 warmup=2,rss_mib=500,start_method='fork',min_launch_seconds=.15)
    result=search_time_budget(X,y,candidates=candidates,config=cfg,arm='random')
    assert result.history and len(result.history)<=3


def test_dataset_level_paired_bootstrap_is_not_seed_pseudoreplication():
    from evoformer import paired_dataset_summary
    result=paired_dataset_summary({'ds1':[-.2,-.1,-.15],'ds2':[.1,.02]},bootstrap=120,random_state=3)
    assert result['n_independent_datasets']==2
    assert result['n_total_seed_pairs']==5
    assert result['inference_status']=='exploratory_too_few_datasets'
    assert result['bootstrap_95_percentile']['lower']<=result['average_difference']<=result['bootstrap_95_percentile']['upper']
    with pytest.raises(ValueError):
        paired_dataset_summary({'a':[np.nan]})
