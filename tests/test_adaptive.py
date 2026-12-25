import numpy as np
import pytest
from evoformer import adaptive_morphogenesis_config, morphogenetic_search,GrowthConfig
from evoformer.controller import AdaptiveController
from sklearn.datasets import make_friedman1


@pytest.mark.parametrize('noise,spread,expected',[
    (False,False,(False,False)),(True,False,(False,True)),
    (False,True,(True,False)),(True,True,(True,True))])
def test_four_states(noise,spread,expected):
    c=AdaptiveController()
    for cost in [.05,.05,.05,.2 if spread else .05]:
        assert c.decide(5.)['warmup']
        c.observe(cost,{'discounted':.01},{'paired_mse_gain':.1,'standard_error':.2 if noise else .01})
    d=c.decide(5.)
    assert (d['credit'],d['gate'])==expected
    assert c.decide(.1)['gate'] and c.decide(.1)['credit']


def test_no_positive_signal_and_forgetting():
    c=AdaptiveController()
    for i in range(13):
        c.observe(.03,{'discounted':float(i==0)},{'paired_mse_gain':.2,'standard_error':.01})
    assert len(c.window)==12
    assert not c.decide(0.)['credit']


def test_controller_rejects_conflicts():
    for bad in [0.,float('nan'),-1.,None]:
        with pytest.raises(ValueError):
            adaptive_morphogenesis_config(seconds=bad)
    with pytest.raises(ValueError):
        adaptive_morphogenesis_config(seconds=2.,marginal_policy=True)


def test_trace_decisions_and_no_refit():
    from adaptive.analyze import check_policy
    x,y=make_friedman1(500,random_state=22)
    cfg=adaptive_morphogenesis_config(seconds=10.,growth=GrowthConfig(
        max_evaluations=20,rounds=20,bases=('ridge','tree','extra_tree')))
    history=[]
    result=morphogenetic_search(x,y,config=cfg,refit=False,
        on_complete=lambda event,model:history.append(event))
    assert result.refit_seconds==0 and len(history)==20
    check_policy(history)
    history[-1]['decision']['credit']=not history[-1]['decision']['credit']
    with pytest.raises(ValueError):
        check_policy(history)


def test_published_panel():
    from adaptive.analyze import audit,ROOT
    a,e=audit(ROOT/'raw')
    b,z=audit(ROOT/'short_raw',['original','adaptativa'],(6.,))
    assert len(a)==324 and len(b)==36
    assert a[a.budget==12].groupby('arm').test.sum().eq(528169).all()
    assert set(e.state)=={'original','filtro','credito','conjunta'}
    assert z.elapsed.max()<=6
