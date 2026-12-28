"""Offline six-task benchmark. One trajectory, three eligibility windows."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import json
import sys
import numpy as np
import pandas as pd
import rdatasets
from sklearn.model_selection import KFold, GroupKFold, train_test_split
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from evoformer import GrowthConfig,morphogenetic_search,reproducible_morphogenesis_config

TASKS=['Diamonds','CPS','Movies','Scorecard','InstEval','Flights']
ARMS=['original','credito','filtro','conjunta','adaptativa','grade']
LIMITS=(5.,8.,12.)


def load(name):
    pkg,item,target,cols,group = {
        'Diamonds':('ggplot2','diamonds','price','carat depth table x y z',None),
        'CPS':('AER','CPSSW8','earnings','age education gender region',None),
        'Movies':('ggplot2movies','movies','rating','year length Action Animation Comedy Drama Documentary Romance Short',None),
        'Scorecard':('causaldata','scorecard','earnings_med','year pred_degree_awarded_ipeds count_working count_not_working','unitid'),
        'InstEval':('lme4','InstEval','y','studage lectage service','s'),
        'Flights':('nycflights13','flights','arr_delay','month day hour minute dep_delay distance',None)
    }[name]
    d=rdatasets.data(pkg,item)
    use=cols.split()+[target]+([group] if group else [])
    d=d[use].dropna()
    x=pd.get_dummies(d[cols.split()],dtype=float).to_numpy(float)
    y=d[target].to_numpy(float)
    g=d[group].to_numpy() if group else None
    if name=='Flights':
        # Expanding windows. Test months 4-6, 7-9 and 10-12.
        cuts=[(np.flatnonzero(d.month<m),np.flatnonzero((d.month>=m)&(d.month<m+3)))
              for m in [4,7,10]]
    elif group:
        cuts=list(GroupKFold(3).split(x,y,g))
        assert all(not set(g[t])&set(g[v]) for t,v in cuts)
    else:
        cuts=list(KFold(3,shuffle=True,random_state=380).split(x))
    assert np.isfinite(x).all() and np.isfinite(y).all()
    return x,y,cuts


class Stream:
    def __init__(self):
        self.models={}
        self.trace=[]
        self.reject=[]
        self.start=process_time()

    def add(self,event,model):
        clock=process_time()-self.start
        self.trace.append(dict(event,elapsed=clock))
        if event['winner_accepted']:
            for limit in LIMITS:
                if clock<=limit:
                    self.models[limit]=(len(self.trace),model)


def fit(x,y,arm,seed):
    if arm not in ARMS:
        raise ValueError(arm)
    stream=Stream()
    if arm=='grade':
        tr,v=train_test_split(np.arange(len(y)),test_size=.23,random_state=seed)
        tr,v=np.sort(tr),np.sort(v)
        best=np.inf
        for j in range(512):
            if j==0:
                m=make_pipeline(StandardScaler(),Ridge())
            else:
                m=HistGradientBoostingRegressor(max_leaf_nodes=[15,31,7,63][(j-1)%4],
                    max_iter=50+25*((j-1)//4),early_stopping=False,random_state=seed)
            loss=float(np.mean((m.fit(x[tr],y[tr]).predict(x[v])-y[v])**2))
            stream.add(dict(action=type(m).__name__,objective=loss,winner_accepted=bool(loss<best)),m)
            best=min(best,loss)
            if process_time()-stream.start>=max(LIMITS):
                break
    else:
        growth=GrowthConfig(max_evaluations=3000,rounds=3000,max_search_seconds=600.,max_nodes=6,max_estimated_fits=15,
            n_folds=2,proposals_per_round=4,random_state=seed,bases=('ridge','tree','extra_tree'))
        cfg=reproducible_morphogenesis_config(growth=growth,base_seed_pool=growth.bases,
            max_search_cpu_seconds=max(LIMITS),adaptive_policy=arm=='adaptativa',
            selection_gate='paired_se' if arm in ('filtro','conjunta') else 'none',
            gate_strength=1.,marginal_policy=arm in ('credito','conjunta'))
        result=morphogenetic_search(x,y,config=cfg,on_complete=stream.add,refit=False)
        stream.reject=[h for h in result.history if h['status'] in ('failed','diagnostic_failure')]
    stream.spent=process_time()-stream.start
    if len(stream.models)!=len(LIMITS):
        raise RuntimeError('Late initialization')
    return stream


def work(job):
    folder,t,f=job
    x,y,cuts=load(t)
    tr,te=cuts[f]
    with threadpool_limits(limits=1):
        for arm in np.random.default_rng(380+f).permutation(ARMS).tolist():
            target=folder/f'{t}_{f}_{arm}.json'
            if target.exists():
                continue
            s=fit(x[tr],y[tr],arm,801+f)
            rows=[]
            for cap,(i,m) in s.models.items():
                e=m.predict(x[te])-y[te]
                assert e.shape==y[te].shape and np.isfinite(e).all()
                rows.append(dict(task=t,arm=arm,fold=f,budget=cap,train=len(tr),test=len(te),
                    sse=float(e@e),sae=float(abs(e).sum()),winner=i,ready=s.trace[i-1]['elapsed'],
                    eligible=sum(z['elapsed']<=cap for z in s.trace),spent=s.spent))
            tmp=target.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(rows=rows,trace=s.trace,rejected=s.reject),allow_nan=False))
            tmp.replace(target)
            del s,m
    return t,f


if __name__=='__main__':
    folder=Path(sys.argv[1])
    folder.mkdir(parents=True,exist_ok=True)
    jobs=[(folder,t,f) for f in range(3) for t in TASKS]
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for item in pool.map(work,jobs):
            print(item,flush=True)
