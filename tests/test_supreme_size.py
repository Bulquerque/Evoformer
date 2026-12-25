"""Supreme safety tests: optional RF mutation and graph capacity experiments."""
import numpy as np
import pytest
from pathlib import Path
from evoformer.graph import GraphSpec
from evoformer.bases import build_base
from evoformer.specs import Base
from evoformer.growth import GrowthConfig, _param, suggested_base
from evoformer.finance import build_panel, partition, TRAIN_END, OPT_END, N_ASSETS
from examples.quant11_size_sensitivity import graph_size_spec, FORCED, FROZEN_POLICY
import random


def test_rf_mutation_is_typed_and_bounded():
    rng=random.Random(7)
    for _ in range(12):
        args=_param('forest',rng)
        assert 1<=args['n_estimators']<=160
        assert args['min_samples_leaf']>=5
        estimator=build_base(Base('forest',args),123,200)
        assert estimator.n_jobs==1
    x=suggested_base({'partition':.9},rng,('ridge','forest'))
    assert x in ('ridge','forest')


def test_forced_graphs_are_real_distinct_sizes():
    for n in FORCED:
        s=graph_size_spec(n)
        assert isinstance(s,GraphSpec)
        assert len(s.nodes)==n
        assert len(s.ancestors(s.output).nodes)==n


@pytest.mark.skipif(not Path("data/quant11_prices.csv").exists(), reason="Private Quant11 prices intentionally excluded from public research package")
def test_quant11_temporal_partitions_have_matured_train_labels():
    p=build_panel('data/quant11_prices.csv')
    train,train_period=partition(p,'train')
    optimizer,optimizer_period=partition(p,'optimizer')
    combo,combo_period=partition(p,'train_opt')
    test,test_period=partition(p,'test')
    assert max(p.end_dates[train_period])<=TRAIN_END
    assert min(p.start_dates[optimizer_period])>=TRAIN_END
    assert max(p.end_dates[optimizer_period])<=OPT_END
    assert min(p.start_dates[test_period])>=OPT_END
    assert set(train).isdisjoint(test)
    assert set(combo).isdisjoint(test)
    assert len(train)%N_ASSETS==len(test)%N_ASSETS==0
    assert FROZEN_POLICY==(.035,.85,.35)
