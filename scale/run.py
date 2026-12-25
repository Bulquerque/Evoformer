"""Matched CPU checkpoints with no post-budget retraining."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time
import numpy as np
import statsmodels.api as sm
import statsmodels
import pandas as pd
from sklearn.datasets import make_friedman1
from sklearn.model_selection import KFold,GroupKFold,train_test_split
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from evoformer import GrowthConfig, morphogenetic_search, reproducible_morphogenesis_config

REAL=['RAND','Fair','Cattaneo','RACD']
SIM=['Friedman','Curva','Interacao','Hibrida']
ARMS=['original','credito','filtro','marginal','grade']
LIMITS=(1.,3.)
BASE=Path(statsmodels.__file__).parent


def dataset(name):
    groups=None
    if name=='RAND':
        d=pd.read_csv(BASE/'datasets/randhie/src/randhie.csv')
        groups=d.zper.to_numpy()
        cols='xage female coins income lfam disea physlm'
        y='mdvis'
    elif name=='Fair':
        d=sm.datasets.fair.load_pandas().data
        cols='rate_marriage age yrs_married children religious educ'
        y='affairs'
    elif name=='Cattaneo':
        d=pd.read_csv(BASE/'treatment/tests/results/cataneo2.csv')
        cols='mage medu fage fedu nprenatal order foreign alcohol birthmonth'
        y='bweight'
    elif name=='RACD':
        d=pd.read_csv(BASE/'sandbox/regression/tests/racd10data_with_transformed.csv')
        cols='offer age educyr medicaid private female phylim actlim income totchr'
        y='docvis'
    elif name=='Friedman':
        return (*make_friedman1(12000,16,noise=1,random_state=370),None)
    elif name in SIM:
        n={'Curva':16000,'Interacao':24000,'Hibrida':40000}[name]
        rng=np.random.default_rng(370+SIM.index(name))
        x=rng.normal(size=(n,12))
        a,b,c=x[:,:3].T
        f={'Curva':np.sin(2*a)+b*b,'Interacao':a*b,
           'Hibrida':3*a-2*b+1.5*(c>0)+np.sin(x[:,3])}[name]
        return x,f+.3*rng.normal(size=n),None
    else:
        raise ValueError(name)
    return d[cols.split()].to_numpy(float),d[y].to_numpy(float),groups


def split(x,y,groups,fold):
    cv=KFold(5,shuffle=True,random_state=370) if groups is None else GroupKFold(5)
    return list(cv.split(x,y,groups))[fold]


class Checkpoints:
    def __init__(self):
        self.models={}
        self.trace=[]
        self.rejected=[]
        self.start=process_time()

    def record(self,event,model):
        elapsed=process_time()-self.start
        self.trace.append(dict(event,elapsed=elapsed))
        if event['winner_accepted']:
            for cap in LIMITS:
                if elapsed<=cap:
                    self.models[cap]=(model,len(self.trace))


def grid(x,y,seed,clock):
    tr,va=train_test_split(np.arange(len(y)),test_size=.23,random_state=seed)
    tr,va=np.sort(tr),np.sort(va)
    best=np.inf
    for j in range(32):
        group=j%4
        models=[make_pipeline(StandardScaler(),Ridge(alpha=(1,.1,10,100)[group])),
                HistGradientBoostingRegressor(max_iter=40+20*(j//4),max_leaf_nodes=(15,7,31,63)[group],
                                              random_state=seed,early_stopping=False),
                ExtraTreesRegressor(n_estimators=24+8*(j//4),min_samples_leaf=(3,1,8,16)[group],
                                    n_jobs=1,random_state=seed+j)]
        for m in models:
            t=process_time()
            m.fit(x[tr],y[tr])
            loss=float(np.mean((y[va]-m.predict(x[va]))**2))
            clock.record(dict(action=type(m).__name__,winner_accepted=bool(loss<best),
                              objective=loss,cpu_seconds=process_time()-t),m)
            best=min(loss,best)
            if process_time()-clock.start>=max(LIMITS):
                return


def fit(x,y,arm,seed):
    if arm not in ARMS:
        raise ValueError(arm)
    clock=Checkpoints()
    if arm=='grade':
        grid(x,y,seed,clock)
    else:
        g=GrowthConfig(max_evaluations=2000,rounds=2000,proposals_per_round=4,max_nodes=8,
                       n_folds=2,random_state=seed,bases=('ridge','tree','extra_tree'))
        cfg=reproducible_morphogenesis_config(growth=g,base_seed_pool=g.bases,
            max_search_cpu_seconds=max(LIMITS),marginal_policy=arm in ('credito','marginal'),
            selection_gate='paired_se' if arm in ('filtro','marginal') else 'none',gate_strength=1.)
        r=morphogenetic_search(x,y,config=cfg,on_complete=clock.record,refit=False)
        for h in r.history:
            if h['status']=='failed' and h['reason']=='ValueError: Feature map polynomial expansion exceeds safe feature budget':
                clock.rejected.append(h)
            elif h['status'] in ('failed','diagnostic_failure'):
                raise RuntimeError(h)
    total=process_time()-clock.start
    if len(clock.models)!=len(LIMITS):
        raise RuntimeError('No timely initial model')
    return clock,total


def job(args):
    folder,name,f=args
    x,y,groups=dataset(name)
    tr,te=split(x,y,groups,f)
    records=[]
    with threadpool_limits(1):
        for arm in np.random.default_rng(370+f).permutation(ARMS):
            clock,total=fit(x[tr],y[tr],str(arm),701+f)
            for cap,(model,i) in clock.models.items():
                pred=model.predict(x[te])
                if pred.shape!=y[te].shape or not np.isfinite(pred).all():
                    raise ValueError('Invalid test prediction')
                e=pred-y[te]
                records.append(dict(task=name,fold=f,arm=str(arm),budget=cap,n=len(te),sse=e@e,
                    sae=abs(e).sum(),winner=i,ready=clock.trace[i-1]['elapsed'],spent=total,
                    eligible=sum(t['elapsed']<=cap for t in clock.trace)))
            (folder/f'{name}_{f}_{arm}.json').write_text(json.dumps(clock.trace,allow_nan=False))
            if clock.rejected:
                (folder/f'{name}_{f}_{arm}.rejections').write_text(json.dumps(clock.rejected))
            del clock,model
    pd.DataFrame(records).to_csv(folder/f'{name}_{f}.csv',index=False)
    return name,f


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    a.folder.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(a.workers) as pool:
        for result in pool.map(job,[(a.folder,t,f) for t in REAL+SIM for f in range(5)]):
            print(result,flush=True)
