import numpy as np
import pytest
from evoformer.shift_safety_v34 import ShiftSafetyOutcome

class Dummy:
    def __init__(self,value):self.value=value
    def predict(self,X):return np.full(len(X),self.value)

class StubBase:
    selected='XGBoost80'
    def predict(self,X):return np.full(len(X),4.)


def test_detect_shift_and_fallback_without_target_data():
    n=100
    safe=ShiftSafetyOutcome(StubBase(),np.zeros(3),np.ones(3),n,Dummy(0.))
    X=np.tile([3.,0.,0.],(80,1))
    pred,stat=safe.predict_batch_safely(X)
    assert stat['shifted'] and stat['used']=='Evoformer_fallback' and np.all(pred==0.)


def test_iid_batch_stays_on_selected_model():
    safe=ShiftSafetyOutcome(StubBase(),np.zeros(3),np.ones(3),500,Dummy(0.))
    rng=np.random.default_rng(3407)
    X=rng.normal(size=(300,3)); pred,stat=safe.predict_batch_safely(X)
    assert not stat['shifted'] and stat['used']=='XGBoost80' and np.all(pred==4.)


def test_reject_singletons_as_transductive_batch():
    safe=ShiftSafetyOutcome(StubBase(),np.zeros(3),np.ones(3),500,Dummy(0.))
    with pytest.raises(ValueError):safe.predict_batch_safely(np.zeros((1,3)))
