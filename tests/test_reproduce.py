from pathlib import Path
import pytest
from evoformer.reproduce import compare
from evoformer.audit_study import audit


def test_extended_evidence():
    assert audit(Path(__file__).resolve().parents[1]/"results"/"extension")["fits"] == 45


@pytest.mark.parametrize("bad", ["nan,g", "1,x", "1.2,g", "1,g\na,1,x,1,g"])
def test_replay_rejects_corruption(tmp_path, bad):
    header = "task,seed,arm,rmse,graph\na,1,x,"
    a, b = tmp_path/"actual.csv", tmp_path/"expected.csv"
    b.write_text(header + "1,g")
    a.write_text(header + bad)
    with pytest.raises(ValueError):
        compare(a, b)
