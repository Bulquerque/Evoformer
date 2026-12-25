import numpy as np
import pytest
from sklearn.datasets import make_classification
from evoformer import Base, Wrap
from evoformer.classification import EvoformerClassifier, ClassificationGate, CLS_BASES, CLS_WRAPPERS

@pytest.mark.parametrize('kind',['mean','ridge','tree','extra_tree','forest','extra_forest','knn','hist_boost','sgd','adaboost'])
def test_classifier_bases(kind):
    X,y=make_classification(n_samples=70,n_features=6,n_informative=4,random_state=42)
    m=EvoformerClassifier(Base(kind),random_state=3).fit(X,y)
    P=m.predict_proba(X[:8])
    assert P.shape==(8,2)
    np.testing.assert_allclose(P.sum(axis=1),1.)

@pytest.mark.parametrize('wrapper',['average','stack','gate','attention','blend','select','cluster_gate','chain','features','bag'])
def test_classifier_wrappers(wrapper):
    X,y=make_classification(n_samples=65,n_features=6,n_informative=4,random_state=42)
    left,right=Base('ridge'),Base('tree',{'max_depth':3})
    children=(left,) if wrapper in ('bag','features') else (left,right)
    params=({'n_estimators':2} if wrapper=='bag' else
            {'n_clusters':2} if wrapper=='cluster_gate' else
            {'method':'pca','n_components':3} if wrapper=='features' else {})
    spec=Wrap(wrapper,children,params)
    model=EvoformerClassifier(spec,random_state=7,n_folds=2).fit(X,y)
    P=model.predict_proba(X[:5])
    assert P.shape==(5,2)
    assert np.isfinite(P).all()
    np.testing.assert_allclose(P.sum(axis=1),1.,atol=1e-8)


def test_classifier_rejects_unsupported_wrapper():
    with pytest.raises(ValueError,match='Unsupported'):
        EvoformerClassifier(Wrap('boost',(Base('tree'),)))


def test_classifier_multiclass_attention():
    X,y=make_classification(n_samples=90,n_features=7,n_informative=5,n_classes=3,n_clusters_per_class=1,random_state=3)
    spec=Wrap('attention',(Base('ridge'),Base('tree',{'max_depth':3})))
    clf=EvoformerClassifier(spec,random_state=3,n_folds=3).fit(X,y)
    P=clf.predict_proba(X[:6])
    assert P.shape==(6,3)
    np.testing.assert_allclose(P.sum(axis=1),1.)
