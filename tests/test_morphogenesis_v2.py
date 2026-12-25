import random
from dataclasses import replace
import json
import numpy as np
import pytest
from evoformer import GrowthConfig,GraphNode,GraphSpec,MorphogenesisConfig,morphogenetic_search
from evoformer.morphogenesis import Candidate,FunctionalArchive,prediction_distance


def _cfg(*,arm='guided',cache=True,seed=5):
    growth=GrowthConfig(rounds=2,proposals_per_round=4,max_evaluations=6,
                        max_nodes=5,max_estimated_fits=30,n_folds=2,
                        max_search_seconds=18,random_state=seed,
                        bases=('ridge','tree','extra_tree'))
    return MorphogenesisConfig(growth=growth,arm=arm,cache=cache,
                               base_seed_pool=('ridge','tree'))


def _data():
    rng=np.random.default_rng(5)
    X=rng.uniform(-2,2,(150,5))
    y=2*X[:,0]+np.sin(4*X[:,1])+rng.normal(size=150)*.12
    return X,y


def test_distance_symmetry_and_zero():
    a=np.array([1.,3.,-2.]);b=np.array([2.,2.,-1.])
    assert prediction_distance(a,a,2)==0
    assert prediction_distance(a,b,2)==prediction_distance(b,a,2)
    with pytest.raises(ValueError):prediction_distance(a,b[:2],2)


def _candidate(pred,obj,seconds=1.,name='a'):
    graph=GraphSpec((GraphNode(name,'base',kind='ridge'),),name)
    return Candidate(graph,1.,obj,seconds,seconds,2.,np.array(pred,float))


def test_functional_archive_rejects_redundancy_and_retains_complementary():
    archive=FunctionalArchive(max_size=2,threshold=.02)
    assert archive.add(_candidate([0,1,2],1.0),scale=1)
    assert not archive.add(_candidate([0,1,2],2.0,name='b'),scale=1)
    assert archive.add(_candidate([0,1,2],.4,name='c'),scale=1)
    assert archive.replacements==1
    assert archive.add(_candidate([2,0,1],.7,name='d'),scale=1)
    assert len(archive.items)==2
    assert archive.novelty(np.array([0,1,2]),1)==0
    assert archive.pareto()


@pytest.mark.parametrize('arm',['guided','random','terrain'])
def test_morphogenesis_executes_three_arms(arm):
    X,y=_data()
    out=morphogenetic_search(X[:116],y[:116],config=_cfg(arm=arm))
    assert out.evaluated<=6
    assert out.selected_spec.output in {n.id for n in out.selected_spec.nodes}
    assert np.isfinite(out.model.predict(X[116:])).all()
    assert len(out.archive.items)>=1
    assert len(out.split_hash)==64
    assert 'graph_hash' in out.to_dict()
    json.dumps(out.to_dict())


def test_morphogenesis_cache_off_same_selected_prediction():
    X,y=_data()
    cfg=_cfg(arm='random',cache=True,seed=17)
    a=morphogenetic_search(X[:120],y[:120],config=cfg)
    b=morphogenetic_search(X[:120],y[:120],config=replace(cfg,cache=False))
    assert a.selected_spec.fingerprint()==b.selected_spec.fingerprint()
    np.testing.assert_allclose(a.model.predict(X[120:]),b.model.predict(X[120:]),rtol=1e-10)
    assert a.cache_stats['oof'] is not None
    assert b.cache_stats['oof'] is None


def test_external_test_labels_cannot_affect_search():
    X,y=_data()
    cfg=_cfg(arm='random',cache=True,seed=23)
    one=morphogenetic_search(X[:120],y[:120],config=cfg)
    fake=y.copy(); fake[120:]+=10000.
    two=morphogenetic_search(X[:120],fake[:120],config=cfg)
    assert one.selected_spec.fingerprint()==two.selected_spec.fingerprint()
    np.testing.assert_allclose(one.model.predict(X[120:]),two.model.predict(X[120:]))


def test_reject_invalid_configuration():
    with pytest.raises(ValueError):MorphogenesisConfig(arm='foo')
    with pytest.raises(ValueError):MorphogenesisConfig(max_archive=0)
    with pytest.raises(ValueError):MorphogenesisConfig(cache_max_bytes=5)


def test_archive_multiple_near_elites_replaced_consistently():
    # Threshold-nearness is not transitive: -0.06 and +0.06 are distinct,
    # but a new, better zero prediction is near both. Both must be removed.
    archive=FunctionalArchive(max_size=5,threshold=.10)
    assert archive.add(_candidate([-0.06,-0.06],1.0,name='a'),scale=1.)
    assert archive.add(_candidate([0.06,0.06],1.0,name='b'),scale=1.)
    assert len(archive.items)==2
    assert archive.add(_candidate([0.,0.],.5,name='c'),scale=1.)
    assert len(archive.items)==1
    assert archive.items[0].objective==.5
    assert archive.replacements==2
