import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from evoformer import GrowthConfig, reproducible_morphogenesis_config

ROOT = Path(__file__).resolve().parents[1]/'validation'/'results'


def test_placebo_opt_in():
    assert not reproducible_morphogenesis_config().shuffle_diagnostic_residuals
    assert reproducible_morphogenesis_config(shuffle_diagnostic_residuals=True).shuffle_diagnostic_residuals


def test_paired_scores():
    d=pd.read_csv(ROOT/'folds.csv')
    assert len(d)==1710 and not d.duplicated(['task','arm','fold']).any()
    assert (d.groupby(['task','fold']).arm.nunique()==19).all()
    assert d.evaluated.sum()==10800
    assert d.warnings.eq('[]').all()
    x=d.groupby(['task','arm'])[['sse','n']].sum()
    y=pd.read_csv(ROOT/'scores.csv').set_index(['task','arm']).sort_index()
    np.testing.assert_allclose((x.sse/x.n)**.5,y.rmse)


def test_extra_panels():
    d=pd.read_csv(ROOT/'stress.csv')
    assert len(d)==1395 and not d.duplicated(['panel','task','arm','fold']).any()
    assert (d[d.arm=='grid'].best.between(0,15)).all()
    assert (d.groupby(['panel','task','arm']).size()==5).all()


def test_known_direction():
    w=pd.read_csv(ROOT/'main.csv').pivot(index='task',columns='arm',values='rmse')
    assert w.shape==(9,20)
    for c in pd.read_csv(ROOT/'contrasts.csv').itertuples():
        r=w[c.arm]/w[c.base]
        assert c.effect==pytest.approx(100*(np.exp(np.log(r).mean())-1))
        assert c.wins==(r<1).sum()
        assert 0<=c.p<=c.holm<=1
