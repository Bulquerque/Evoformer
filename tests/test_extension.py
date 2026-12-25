import numpy as np
import pytest

pytest.importorskip("statsmodels")

from evoformer.extension import DATASETS, load_dataset


@pytest.mark.parametrize("name", DATASETS)
def test_packaged_regression_data(name):
    x, y, info = load_dataset(name)
    assert x.ndim == 2 and y.ndim == 1 and len(x) == len(y)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert info["target"].lower() not in [c.lower() for c in info["features"]]
    assert len(info["sha256"]) == 64
