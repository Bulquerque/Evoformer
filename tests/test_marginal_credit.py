import numpy as np
import pytest
from evoformer.marginal import marginal_credit
from evoformer import GrowthConfig,morphogenetic_search,reproducible_morphogenesis_config
from scale.run import Checkpoints, dataset, split


def test_exact_reduction_and_sign():
    y=np.array([2.,4.,5.])
    p=np.zeros(3)
    c=np.array([2.,2.,3.])
    r=marginal_credit(y,p,c,scale=1,seconds=1)
    gains=(y-p)**2-(y-c)**2
    assert r['gain']==pytest.approx(gains.mean())
    assert r['se']==pytest.approx(gains.std(ddof=1)/np.sqrt(3))
    assert marginal_credit(y,c,p,scale=1,seconds=1)['reward']==0


def test_units_and_price():
    def value(u,t):
        return marginal_credit([u,u],[0.,0.],[u,u],scale=u,seconds=t)['reward']
    assert value(1,1)==pytest.approx(value(100,1))
    assert value(1,1)>value(1,5)
    assert value(1,0)==value(1,.005)


@pytest.mark.parametrize('bad',[-1,np.nan,np.inf])
def test_invalid_cost(bad):
    with pytest.raises(ValueError):
        marginal_credit([1,2],[1,2],[1,2],scale=1,seconds=bad)


def test_budget_excludes_late_winner(monkeypatch):
    ticks=iter([0.,.7,1.0001,3.1])
    monkeypatch.setattr('scale.run.process_time',lambda:next(ticks))
    m=Checkpoints()
    for k in range(3):
        m.record({'winner_accepted':True},k)
    assert m.models=={1.:(0,1),3.:(1,2)}


def test_rand_external_separation():
    x,y,g=dataset('RAND')
    for f in range(5):
        tr,te=split(x,y,g,f)
        assert not set(g[tr]).intersection(g[te])


def test_graph_feedback():
    x,y,_=dataset('Fair')
    cfg=reproducible_morphogenesis_config(growth=GrowthConfig(max_evaluations=12,rounds=12,
        bases=('ridge','tree','extra_tree')),marginal_policy=True,selection_gate='paired_se',gate_strength=1.)
    seen=[]
    r=morphogenetic_search(x[:300],y[:300],config=cfg,refit=False,
        on_complete=lambda event,m:seen.append((event,m)))
    assert len(seen)==12 and r.refit_seconds==0
    assert all('edit' in e for e,_ in seen[1:])
    assert r.model is [m for e,m in seen if e['winner_accepted']][-1]
    assert all(e['gate']['accepted'] for e,_ in seen[1:] if e['winner_accepted'])


def test_public_preset_and_ablation():
    from evoformer import marginal_morphogenesis_config
    cfg=marginal_morphogenesis_config()
    assert cfg.marginal_policy and cfg.selection_gate=='paired_se' and cfg.gate_strength==1.
    assert not marginal_morphogenesis_config(credit=False).marginal_policy
    assert marginal_morphogenesis_config(gate=False).selection_gate=='none'


def test_published_checkpoints():
    from scale.analyze import HERE,audit,REAL,SIM,ARMS
    d,e=audit(HERE/'raw',REAL+SIM,ARMS)
    q,_=audit(HERE/'repeat',REAL,['original','marginal'])
    assert len(d)==400 and len(q)==80
    assert len(e)==2158
    assert ((e.reward>=0)&(e.reward<=1)).all()
    assert (e.accepted<=e.gate).all()
