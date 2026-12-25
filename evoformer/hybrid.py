"""Two-stage hybrid Evoformer with label-safe OOF classical -> joint-autograd bridge.

Classical learners are never differentiated. A differentiable subgraph learns
residual corrections from out-of-fold classical predictions and original X.
This is *block-wise training*, not end-to-end gradients through sklearn trees.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold, GroupKFold
from .graph import GraphSpec, GraphModel
from .differentiable import JointGraphRegressor
from .runtime import derive_seed


class HybridGraphRegressor:
    def __init__(self, classical:GraphSpec, differentiable:GraphSpec, *,
                 n_folds=3, epochs=65, lr=.025, random_state=42):
        if not isinstance(classical,GraphSpec) or not isinstance(differentiable,GraphSpec):
            raise TypeError('Both stages must be GraphSpec')
        if n_folds < 2 or epochs < 1 or lr <= 0:
            raise ValueError('Invalid hybrid training controls')
        classical_output=next(n for n in classical.nodes if n.id==classical.output)
        if classical_output.output_type != 'regression.scalar':
            raise ValueError('Classical output must be a scalar regression prediction')
        self.classical=classical
        self.differentiable=differentiable
        self.n_folds=n_folds
        self.epochs=epochs
        self.lr=lr
        self.random_state=random_state

    def fit(self,X,y,*,groups=None):
        X,y=np.asarray(X,float),np.asarray(y,float)
        if X.ndim!=2 or y.shape!=(len(X),) or len(y)<30 or not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError('Hybrid needs >=30 finite aligned training rows')
        if groups is None:
            splits=KFold(n_splits=self.n_folds,shuffle=True,random_state=self.random_state).split(X)
        else:
            groups=np.asarray(groups)
            if groups.shape!=(len(X),) or len(np.unique(groups)) < self.n_folds:
                raise ValueError('Invalid groups')
            splits=GroupKFold(n_splits=self.n_folds).split(X,y,groups)
        oof=np.empty(len(y),float)
        for i,(tr,va) in enumerate(splits):
            m=GraphModel(self.classical,random_state=derive_seed(self.random_state,'hybrid-oof',i),
                         n_folds=2).fit(X[tr],y[tr],groups=None if groups is None else groups[tr])
            oof[va]=m.predict(X[va])
        self.classical_=GraphModel(self.classical,random_state=derive_seed(self.random_state,'hybrid-final'),
                                 n_folds=2).fit(X,y,groups=groups)
        neural_input=np.column_stack((X,oof))
        self.joint_=JointGraphRegressor(self.differentiable,epochs=self.epochs,
                     lr=self.lr,random_state=derive_seed(self.random_state,'hybrid-joint')).fit(neural_input,y-oof)
        self.n_features_in_=X.shape[1]
        self.oof_classical_rmse_=float(np.sqrt(np.mean((oof-y)**2)))
        self.training_mode_='crossfit_classical_plus_joint_residual'
        self.fitted_=True
        return self

    def predict(self,X):
        if not getattr(self,'fitted_',False):
            raise ValueError('Fit hybrid before predict')
        X=np.asarray(X,float)
        if X.ndim!=2 or X.shape[1]!=self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError('Incompatible X')
        base=self.classical_.predict(X)
        return base+self.joint_.predict(np.column_stack((X,base)))


__all__=['HybridGraphRegressor']
