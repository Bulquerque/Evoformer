import numpy as np
from sklearn.datasets import make_friedman1
from evoformer import Base, Wrap, EvoformerRegressor, SearchConfig, EvoformerModel
from evoformer.evolution import mutate
from evoformer.specs import node_count, depth, fingerprint


def test_mutations_obey_budget():
    rng = np.random.default_rng(24)
    spec = Wrap("average", (Base("ridge"), Base("tree")))
    for _ in range(80):
        spec = mutate(spec, rng, 3, 8, ("ridge", "tree", "extra_tree"),
                      ("average", "bag", "boost", "chain"))
        assert node_count(spec) <= 8
        assert depth(spec) <= 3


def test_evolution_fit_and_reproducibility():
    X, y = make_friedman1(n_samples=95, noise=0.3, random_state=7)
    cfg = SearchConfig(population_size=5, generations=2, random_state=31,
                       max_depth=2, max_nodes=5,
                       base_kinds=("ridge", "tree", "extra_tree", "sgd"),
                       wrapper_kinds=("average", "boost", "bag"))
    first = EvoformerRegressor(cfg).fit(X, y)
    second = EvoformerRegressor(cfg).fit(X, y)
    assert fingerprint(first.best_spec_) == fingerprint(second.best_spec_)
    np.testing.assert_array_equal(first.predict(X[:10]), second.predict(X[:10]))
    assert first.report()["evaluated"] >= cfg.population_size
    assert len(first.history_) == cfg.generations
    assert np.isfinite(first.predict(X)).all()
