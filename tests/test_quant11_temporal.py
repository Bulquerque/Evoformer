import numpy as np
from evoformer.finance import build_panel,partition,clip_weights,ASSETS,TRAIN_END,OPT_END
from evoformer.growth import GrowthConfig,_split
from pathlib import Path

def test_grouped_split_does_not_mix_months():
    x=np.zeros((11*40,2));y=np.zeros(len(x))
    cfg=GrowthConfig(split_strategy='chronological',time_group_size=11,embargo_groups=1)
    core,diag,val,work=_split(x,y,cfg)
    assert len(core)%11==len(diag)%11==len(val)%11==0
    assert core.max()<diag.min()<diag.max()<val.min()
    assert (diag.min()-core.max())>11 and (val.min()-diag.max())>11

def test_weight_projection_bounded():
    for _ in range(8):
        p=np.random.default_rng(_).uniform(0,3,11)
        w=clip_weights(p,.35)
        assert np.isclose(w.sum(),1) and w.max()<=.35000001 and w.min()>=0

def test_temporal_target_maturity_if_prices_present():
    f=Path(__file__).resolve().parents[1]/'data/quant11_prices.csv'
    if not f.exists():return
    panel=build_panel(f)
    for stage in ('train','optimizer','train_opt','test'):
        r,p=partition(panel,stage)
        assert len(r)==len(p)*len(ASSETS)
    _,train=partition(panel,'train')
    _,fin=partition(panel,'train_opt')
    _,test=partition(panel,'test')
    assert all(panel.end_dates[train]<=TRAIN_END)
    assert all(panel.end_dates[fin]<=OPT_END)
    assert all(panel.start_dates[test]>=OPT_END)
    assert np.isfinite(panel.X).all() and np.isfinite(panel.Y).all()
