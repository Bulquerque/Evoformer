from pathlib import Path
import numpy as np
from evoformer.composition import structures, contrasts
from evoformer.audit_study import audit, historical

ROOT = Path(__file__).resolve().parents[1] / "results"


def test_architecture_controls():
    specs = structures()
    assert specs["parallel"].nodes[0] == specs["shared"].nodes[0]
    assert specs["augmented"].nodes[-1] == specs["shared"].nodes[-1]
    assert specs["augmented"].nodes[1].parents == specs["shared"].nodes[1].parents
    assert specs["augmented"].nodes[1].op != specs["shared"].nodes[1].op
    vals = contrasts(ROOT/"composition.csv")
    np.testing.assert_allclose(np.exp(np.log(vals).mean()), .976618, atol=1e-6)


def test_paired_evidence():
    assert audit(ROOT/"control19")["positive"] == 0
    assert audit(ROOT/"pilot")["positive"] == 17
    historical(ROOT/"v34")
