"""Classification task adapter for the same Base/Wrap grammar.

Supported tree wrappers: average, blend, stack, attention/gate, bag,
features, select, cluster_gate, chain. Nested OOF wrappers use stratified
cross-fitting; bootstrap bagging is restricted to leaf bases to avoid
cross-fold duplicate-row leakage. Boost/residual/covblend are not implemented
for classification and fail explicitly rather than silently changing semantics.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              AdaBoostClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier

from .modules import FeatureMapper
from .runtime import derive_seed
from .specs import Base, Wrap


CLS_BASES = ('mean', 'linear', 'ridge', 'sgd', 'tree', 'extra_tree', 'forest',
             'extra_forest', 'gradient_boost', 'hist_boost', 'knn', 'mlp',
             'neuron', 'adaboost')
CLS_WRAPPERS = ('average', 'blend', 'stack', 'gate', 'attention', 'bag',
                'features', 'select', 'cluster_gate', 'chain')


def _cls_base(spec, seed, n):
    kind,p=spec.kind,spec.params
    if kind not in CLS_BASES:
        raise ValueError(f'Base {kind!r} not supported for classification')
    if kind=='mean': return DummyClassifier(strategy='prior')
    if kind in ('linear','ridge'):
        return make_pipeline(StandardScaler(),LogisticRegression(
            C=1./max(float(p.get('alpha',1.)),1e-9),max_iter=1000,random_state=seed))
    if kind=='sgd':
        return make_pipeline(StandardScaler(),SGDClassifier(loss='log_loss',alpha=p.get('alpha',.0001),
                                max_iter=p.get('max_iter',1500),random_state=seed))
    if kind=='tree': return DecisionTreeClassifier(max_depth=p.get('max_depth',5),
                         min_samples_leaf=p.get('min_samples_leaf',2),random_state=seed)
    if kind=='extra_tree': return ExtraTreeClassifier(max_depth=p.get('max_depth',5),
                         min_samples_leaf=p.get('min_samples_leaf',2),random_state=seed)
    if kind=='forest': return RandomForestClassifier(n_estimators=p.get('n_estimators',32),
                         max_depth=p.get('max_depth',7),min_samples_leaf=p.get('min_samples_leaf',2),
                         n_jobs=1,random_state=seed)
    if kind=='extra_forest': return ExtraTreesClassifier(n_estimators=p.get('n_estimators',32),
                         max_depth=p.get('max_depth',7),min_samples_leaf=p.get('min_samples_leaf',2),
                         n_jobs=1,random_state=seed)
    if kind=='gradient_boost':return GradientBoostingClassifier(n_estimators=p.get('n_estimators',45),
                         learning_rate=p.get('learning_rate',.08),max_depth=p.get('max_depth',2),random_state=seed)
    if kind=='hist_boost':return HistGradientBoostingClassifier(max_iter=p.get('max_iter',50),
                         learning_rate=p.get('learning_rate',.08),max_leaf_nodes=p.get('max_leaf_nodes',15),random_state=seed)
    if kind=='knn': return KNeighborsClassifier(n_neighbors=min(int(p.get('n_neighbors',5)),n),
                                                     weights=p.get('weights','uniform'))
    if kind=='adaboost': return AdaBoostClassifier(n_estimators=p.get('n_estimators',30),
                                       learning_rate=p.get('learning_rate',.15),random_state=seed)
    if kind in ('mlp','neuron'):
        h=(1,) if kind=='neuron' else p.get('hidden_layer_sizes',(16,8))
        return make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=h,
              alpha=p.get('alpha',.001),max_iter=p.get('max_iter',250),random_state=seed))
    raise AssertionError('unreachable')


def _normalize(proba):
    p=np.asarray(proba,float)
    if p.ndim !=2 or not np.isfinite(p).all():
        raise ValueError('Invalid probabilities')
    p=np.clip(p,1e-12,1.)
    return p/p.sum(axis=1,keepdims=True)


class ClassificationGate:
    """Trainable softmax expert attention, optimized by cross-entropy gradient."""
    def __init__(self,alpha=.1,temperature=1.,max_iter=100):
        self.alpha,self.temperature,self.max_iter=alpha,temperature,max_iter

    def fit(self,X,probs,y_idx):
        X,probs=np.asarray(X,float),np.asarray(probs,float)
        y_idx=np.asarray(y_idx,int)
        if probs.ndim!=3 or probs.shape[0]!=len(X) or probs.shape[1]<2:
            raise ValueError('Need >=2 categorical experts')
        if self.alpha<=0 or self.temperature<=0:
            raise ValueError('Invalid gate parameters')
        self.scaler_=StandardScaler().fit(X)
        z=np.column_stack([np.ones(len(X)),np.clip(self.scaler_.transform(X),-6,6)])
        n,k,c=probs.shape
        py=probs[np.arange(n),:,y_idx]
        def objective(flat):
            W=flat.reshape(z.shape[1],k)
            w=softmax((z@W)/self.temperature,axis=1)
            s=np.clip((w*py).sum(axis=1),1e-12,1)
            loss=-np.mean(np.log(s))+self.alpha*(W[1:]**2).sum()
            deriv=-(w*(py-s[:,None])/s[:,None])/n/self.temperature
            grad=z.T@deriv
            grad[1:]+=2*self.alpha*W[1:]
            return float(loss),grad.ravel()
        result=minimize(objective,np.zeros(z.shape[1]*k),jac=True,method='L-BFGS-B',options={'maxiter':self.max_iter})
        self.coef_=result.x.reshape(z.shape[1],k)
        self.n_experts_=k
        return self

    def weights(self,X):
        z=np.column_stack([np.ones(len(X)),np.clip(self.scaler_.transform(X),-6,6)])
        return softmax((z@self.coef_)/self.temperature,axis=1)

    def predict_proba(self,X,probs):
        return _normalize((self.weights(X)[:,:,None]*probs).sum(axis=1))


class EvoformerClassifier:
    """Multiclass fit/predict using the same typed Base / Wrap grammar.

    Only supported classification operators may occur in the tree. Probabilities
    are aligned to the root's learned `classes_` (all folds require every class).
    """
    def __init__(self,spec,random_state=42,n_folds=3):
        if not isinstance(spec,(Base,Wrap)):
            raise TypeError('Classifier spec must be Base or Wrap')
        if n_folds < 2:
            raise ValueError('n_folds must be >=2')
        self.spec,self.random_state,self.n_folds=spec,int(random_state),int(n_folds)
        self._check(spec)

    def _check(self,spec):
        if isinstance(spec,Base):
            if spec.kind not in CLS_BASES:
                raise ValueError(f'Unsupported classifier base: {spec.kind}')
        else:
            if spec.kind not in CLS_WRAPPERS:
                raise ValueError(f'Unsupported classifier wrapper: {spec.kind}')
            if spec.kind=='bag' and not isinstance(spec.children[0],Base):
                raise ValueError('Classification bagging supports leaf base only: prevents bootstrap OOF duplicate leakage')
            for child in spec.children:
                self._check(child)

    def _seed(self, *parts):
        return derive_seed(self.random_state,'classification',*parts)

    def _child(self,spec,tag):
        return EvoformerClassifier(spec,random_state=self._seed(tag),n_folds=self.n_folds)

    def _oof(self,children,X,y):
        counts=np.bincount(np.searchsorted(self.classes_,y),minlength=len(self.classes_))
        if counts.min()<self.n_folds:
            raise ValueError('Each class must have >=n_folds rows for classification OOF')
        splitter=StratifiedKFold(n_splits=self.n_folds,shuffle=True,random_state=self._seed('fold'))
        oof=np.zeros((len(X),len(children),len(self.classes_)))
        for k,(tr,va) in enumerate(splitter.split(X,y)):
            for j,child in enumerate(children):
                model=self._child(child,('oof',k,j)).fit(X[tr],y[tr])
                oof[va,j,:]=model.predict_proba(X[va])
        return oof

    def fit(self,X,y):
        X=np.asarray(X,float)
        y=np.asarray(y)
        if X.ndim!=2 or y.ndim!=1 or len(y)!=len(X) or len(y)<15 or not np.isfinite(X).all():
            raise ValueError('Expected >=15 aligned samples of finite numeric features and target labels')
        self.classes_=np.unique(y)
        if len(self.classes_)<2:
            raise ValueError('Classification requires >=2 classes')
        self.n_features_in_=X.shape[1]
        spec=self.spec
        if isinstance(spec,Base):
            self.estimator_=_cls_base(spec,self._seed('base'),len(y)).fit(X,y)
            return self
        kind=spec.kind
        self.children_=[]
        if kind=='features':
            self.mapper_=FeatureMapper(method=spec.params.get('method','standard'),
              random_state=self._seed('features'), **{k:v for k,v in spec.params.items() if k!='method'}).fit(X)
            self.children_=[self._child(spec.children[0],0).fit(self.mapper_.transform(X),y)]
            return self
        if kind=='bag':
            p=spec.params
            rng=np.random.default_rng(self._seed('bag'))
            for j in range(int(p.get('n_estimators',5))):
                for attempt in range(50):
                    idx=rng.choice(len(X),size=max(10,int(round(len(X)*p.get('sample_fraction',1.)))),replace=True)
                    if len(np.unique(y[idx]))==len(self.classes_):
                        break
                else:
                    raise ValueError('Could not bootstrap all classes; increase sample size')
                self.children_.append(self._child(spec.children[0],j).fit(X[idx],y[idx]))
            return self
        if kind == 'chain':
            oof=self._oof(spec.children[:1],X,y)[:,0,:]
            first=self._child(spec.children[0],0).fit(X,y)
            second=self._child(spec.children[1],1).fit(np.column_stack([X,oof]),y)
            self.children_=[first,second]
            return self
        if kind == 'average':
            self.children_=[self._child(c,j).fit(X,y) for j,c in enumerate(spec.children)]
            return self
        oof=self._oof(spec.children,X,y)
        n,e,c=oof.shape
        idx=np.searchsorted(self.classes_,y)
        p=spec.params
        if kind in ('stack',):
            self.meta_=LogisticRegression(C=1./max(p.get('alpha',1.),1e-8),max_iter=1000,
                                         random_state=self._seed('meta')).fit(oof.reshape(n,-1),y)
        elif kind in ('gate','attention'):
            self.meta_=ClassificationGate(alpha=p.get('alpha',.1),temperature=p.get('temperature',1.)).fit(X,oof,idx)
        elif kind == 'cluster_gate':
            self.cluster_=make_pipeline(StandardScaler(),KMeans(n_clusters=p.get('n_clusters',3),
                               random_state=self._seed('clusters'),n_init=5)).fit(X)
            assignment=self.cluster_.predict(X)
            penalty=-np.log(np.clip(oof[np.arange(n),:,idx],1e-12,1))
            global_loss=penalty.mean(axis=0)
            self.cluster_weights_=[]
            temp=p.get('temperature',1.)
            for g in range(self.cluster_[-1].n_clusters):
                local=penalty[assignment==g]
                shrunk=(local.sum(axis=0)+p.get('shrink_strength',10.)*global_loss)/(len(local)+p.get('shrink_strength',10.))
                self.cluster_weights_.append(softmax(-shrunk/temp))
            self.cluster_weights_=np.asarray(self.cluster_weights_)
        elif kind in ('blend','select'):
            if kind=='select':
                losses=-np.mean(np.log(np.clip(oof[np.arange(n),:,idx],1e-12,1)),axis=0)
                self.chosen_=np.argsort(losses)[:min(e,int(p.get('max_experts',2)))].tolist()
            else:
                probs=oof[np.arange(n),:,idx]
                a=float(p.get('alpha',.01))
                sol=minimize(lambda w:-np.mean(np.log(np.clip(probs@w,1e-12,1)))+a*np.sum((w-1/e)**2),
                             np.ones(e)/e,method='SLSQP',bounds=[(0,1)]*e,
                             constraints=[{'type':'eq','fun':lambda w:np.sum(w)-1}],
                             options={'maxiter':120})
                w=np.maximum(sol.x,0)
                self.weights_=w/max(w.sum(),1e-12)
        else:
            raise ValueError(f'Unsupported classifier wrapper {kind!r}')
        self.children_=[self._child(c,j).fit(X,y) for j,c in enumerate(spec.children)]
        return self

    def predict_proba(self,X):
        X=np.asarray(X,float)
        if not hasattr(self,'classes_'):
            raise ValueError('Must fit before predict')
        if X.ndim!=2 or X.shape[1]!=self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError('Incompatible prediction features')
        if isinstance(self.spec,Base):
            probs=self.estimator_.predict_proba(X)
            # Fold classes must have all globally expected classes.
            classes=getattr(self.estimator_,'classes_',None)
            if classes is None and hasattr(self.estimator_,'steps'):
                classes=self.estimator_.steps[-1][1].classes_
            if classes is not None and not np.array_equal(classes,self.classes_):
                mapped=np.zeros((len(X),len(self.classes_)))
                for j,label in enumerate(classes):
                    mapped[:,np.where(self.classes_==label)[0][0]]=probs[:,j]
                probs=mapped
            return _normalize(probs)
        kind=self.spec.kind
        if kind=='features':
            return self.children_[0].predict_proba(self.mapper_.transform(X))
        if kind=='chain':
            first=self.children_[0].predict_proba(X)
            return self.children_[1].predict_proba(np.column_stack([X,first]))
        P=np.stack([c.predict_proba(X) for c in self.children_],axis=1)
        if kind in ('average','bag'):
            return _normalize(P.mean(axis=1))
        if kind=='stack':
            return _normalize(self.meta_.predict_proba(P.reshape(len(X),-1)))
        if kind in ('gate','attention'):
            return self.meta_.predict_proba(X,P)
        if kind=='cluster_gate':
            w=self.cluster_weights_[self.cluster_.predict(X)]
            return _normalize((w[:,:,None]*P).sum(axis=1))
        if kind=='select':
            return _normalize(P[:,self.chosen_,:].mean(axis=1))
        if kind=='blend':
            return _normalize((P*self.weights_[None,:,None]).sum(axis=1))
        raise AssertionError('unreachable')

    def predict(self,X):
        return self.classes_[np.argmax(self.predict_proba(X),axis=1)]
