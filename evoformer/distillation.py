"""Cross-fitted teacher distillation to smaller CPU models.

OOF teacher predictions prevent a student from learning teacher in-sample
memorization. Holdout for student selection/evaluation must be external.
"""
from __future__ import annotations

from copy import deepcopy
import time
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold


class DistilledRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, teacher, student='ridge', imitation=.75, n_folds=3, random_state=42):
        self.teacher=teacher
        self.student=student
        self.imitation=imitation
        self.n_folds=n_folds
        self.random_state=random_state

    def _student(self):
        if self.student=='ridge':
            return make_pipeline(StandardScaler(),Ridge(alpha=1.))
        if self.student=='mlp':
            return make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(12,),
                                     alpha=.01,max_iter=200,random_state=self.random_state))
        raise ValueError('Student must be ridge or mlp')

    def fit(self,X,y):
        X,y=np.asarray(X,float),np.asarray(y,float)
        if X.ndim!=2 or y.shape!=(len(X),) or len(X)<18 or not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError('Expected >=18 rows of finite tabular data')
        if not 2 <= self.n_folds <= len(X)//6 or not 0 <= self.imitation <= 1:
            raise ValueError('Invalid cross-fitting / blending controls')
        if not hasattr(self.teacher,'fit') or not hasattr(self.teacher,'predict'):
            raise TypeError('Teacher must support fit/predict')
        self._student()  # fail fast
        self.n_features_in_=X.shape[1]
        splitter=KFold(n_splits=self.n_folds,shuffle=True,random_state=self.random_state)
        oof=np.empty(len(X),float)
        for tr,va in splitter.split(X):
            m=deepcopy(self.teacher).fit(X[tr],y[tr])
            pred=np.asarray(m.predict(X[va]),float)
            if pred.shape!=(len(va),) or not np.isfinite(pred).all():
                raise ValueError('Invalid out-of-fold teacher predictions')
            oof[va]=pred
        self.student_=self._student().fit(X,self.imitation*oof+(1-self.imitation)*y)
        self.teacher_=deepcopy(self.teacher).fit(X,y)
        self.train_oof_imitation_rmse_=float(np.sqrt(np.mean((self.student_.predict(X)-oof)**2)))
        self.fitted_=True
        return self

    def predict(self,X):
        if not getattr(self,'fitted_',False):
            raise ValueError('Distiller must be fitted')
        X=np.asarray(X,float)
        if X.ndim!=2 or X.shape[1]!=self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError('Incompatible features')
        return self.student_.predict(X)

    def comparison(self,X,y,*,repetitions=3):
        if not getattr(self,'fitted_',False):
            raise ValueError('Fit first')
        X,y=np.asarray(X,float),np.asarray(y,float)
        if repetitions < 1 or X.ndim!=2 or y.shape!=(len(X),):
            raise ValueError('Invalid holdout or repetitions')
        results={}
        for name,model in [('teacher',self.teacher_),('student',self.student_)]:
            st=time.perf_counter()
            for _ in range(repetitions):
                pred=model.predict(X)
            results[name]={'rmse':float(np.sqrt(np.mean((pred-y)**2))),
                           'latency_seconds':(time.perf_counter()-st)/repetitions}
        return results
