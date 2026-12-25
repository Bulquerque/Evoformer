import numpy as np
import pytest
from evoformer import reproducible_morphogenesis_config
from evoformer.calibrated_guidance import calibrated_residual_guidance
from evoformer.study import summarize, ARMS, fit_arm


def test_discrete_resolution():
    with pytest.warns(UserWarning, match="cannot activate"):
        reproducible_morphogenesis_config(permutations=19)
    x = np.arange(100.)[:, None]
    r = x[:, 0]
    assert calibrated_residual_guidance(x, r, seed=7, permutations=19, alpha=.15).strength == 0
    assert calibrated_residual_guidance(x, r, seed=7, permutations=63, alpha=.15).strength > 0


def test_tied_median_is_neutral():
    x = np.ones((120, 3))
    x[:5, 1] = 0
    y = np.arange(len(x))
    with np.errstate(divide="raise", invalid="raise"):
        result = calibrated_residual_guidance(x, y, seed=71, permutations=63)
    assert result.permutation_tail["partition"] == 1


def test_constant_column_preserves_contrast():
    x = np.arange(50.)[:, None]
    y = x[:, 0]
    def tails(data):
        return calibrated_residual_guidance(data, y, seed=1, permutations=63).permutation_tail
    assert tails(x) == tails(np.column_stack((x, np.ones(len(x)))))


@pytest.mark.parametrize("error", ["missing", "duplicate", "nan"])
def test_pairing(error):
    rows = [dict(task="null", seed=1, arm=a, rmse=1.) for a in ARMS]
    assert summarize(rows)["by_task"]["null"]["ridge"] == 1.
    if error == "missing":
        rows.pop()
    elif error == "duplicate":
        rows.append(rows[0])
    else:
        rows[0]["rmse"] = np.nan
    with pytest.raises(ValueError):
        summarize(rows)


def test_trace_flags():
    x = np.random.default_rng(3).normal(size=(120, 4))
    _, trace = fit_arm(x, x[:, 1], 5, "unguided", 8)
    for event in trace["history"]:
        if event["status"] == "ok":
            assert event["proposal_attempts"] >= 1
            assert not event["contextual_route"] and not event["residual_hint"]
