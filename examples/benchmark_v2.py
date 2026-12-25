"""Reproducible Evoformer v2 development/test benchmark; test labels sealed.

Run: python examples/benchmark_v2.py --seeds 3 11 19 --out results/v2/benchmark

Three morphogenesis arms share the same candidate cap, grammar and data.
Cache-on/off arm comparisons must produce identical predictions. Strong
baselines are tuned only on the development portion.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from evoformer import GrowthConfig,MorphogenesisConfig,morphogenetic_search


def make_problem(problem,seed,n_train=195,n_test=280):
    rng=np.random.default_rng(10000+seed)
    X=rng.uniform(-2,2,(n_train+n_test,6))
    if problem=='shift':
        X[:n_train]=rng.uniform(-2,.5,(n_train,6))
        X[n_train:]=rng.uniform(.7,2,(n_test,6))
    a,b,c,d,e,f=X.T
    if problem=='linear':v=2*a-1.6*b+.5*c
    elif problem=='piecewise':v=np.where(c<-.5,2*a-2*b,np.where(c<.8,np.sin(3*a*b)+c,1.2*(a-.4)**2+b))
    elif problem=='interactions':v=2*np.sin(2*a*b)+1.5*c*d+.6*e**2
    elif problem=='smooth':v=1.5*np.sin(2*a)+.8*np.cos(3*b)+.5*c*d
    elif problem=='shift':v=2*a-1.6*b+.5*c+.18*a*b
    else:raise ValueError(problem)
    y=v+rng.normal(0,.28,len(v))
    return X[:n_train],y[:n_train],X[n_train:],y[n_train:]


def _baseline(X,y,Xt,yt,model):
    t=time.perf_counter()
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.fit(X,y);pred=model.predict(Xt)
    return float(np.sqrt(np.mean((pred-yt)**2))),time.perf_counter()-t


def _tuned_xgb(X,y,Xt,yt,seed):
    train,val=train_test_split(np.arange(len(y)),test_size=.22,random_state=seed)
    params=((70,2,.07),(110,3,.07),(160,2,.045),(130,4,.06))
    elapsed=time.perf_counter();scores=[]
    with threadpool_limits(limits=1):
        for i,(n,d,lr) in enumerate(params):
            m=XGBRegressor(n_estimators=n,max_depth=d,learning_rate=lr,
                           n_jobs=1,random_state=seed,verbosity=0)
            m.fit(X[train],y[train]);scores.append(float(np.mean((y[val]-m.predict(X[val]))**2)))
        n,d,lr=params[int(np.argmin(scores))]
        final=XGBRegressor(n_estimators=n,max_depth=d,learning_rate=lr,
                           n_jobs=1,random_state=seed,verbosity=0)
        final.fit(X,y)
        rmse=float(np.sqrt(np.mean((final.predict(Xt)-yt)**2)))
    return rmse,time.perf_counter()-elapsed


def run(out,seeds=(3,11,19),evaluations=7,resume=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    trace=out/'traces';trace.mkdir(exist_ok=True)
    tasks=('linear','piecewise','interactions','smooth','shift')
    rows=(pd.read_csv(out/'raw.csv').to_dict(orient='records') if resume and (out/'raw.csv').exists() else [])
    for task in tasks:
        for seed in seeds:
            expected={'Ridge','ExtraTrees','MLP','XGBoost_tuned4','AGG_guided_cache',
                      'AGG_guided_no_cache','AGG_random_cache','AGG_terrain_cache'}
            complete={str(r['model']) for r in rows if r['task']==task and int(r['seed'])==seed}
            if expected.issubset(complete):
                print(task,seed,'skipped (already complete)',flush=True)
                continue
            if complete:
                # Re-evaluate interrupted job only, no duplicated results.
                rows=[r for r in rows if not (r['task']==task and int(r['seed'])==seed)]
            X,y,Xt,yt=make_problem(task,seed)
            models={
                'Ridge':Ridge(alpha=1.),
                'ExtraTrees':ExtraTreesRegressor(n_estimators=60,max_depth=8,min_samples_leaf=2,
                                                random_state=seed,n_jobs=1),
                'MLP':make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(24,12),
                                        max_iter=140,alpha=.03,early_stopping=True,random_state=seed)),
            }
            for name,model in models.items():
                rmse,seconds=_baseline(X,y,Xt,yt,model)
                rows.append({'task':task,'seed':seed,'model':name,'rmse':rmse,
                             'seconds':seconds,'evaluations':1,'nodes':1,'oof_hits':0})
            rmse,seconds=_tuned_xgb(X,y,Xt,yt,seed)
            rows.append({'task':task,'seed':seed,'model':'XGBoost_tuned4','rmse':rmse,
                         'seconds':seconds,'evaluations':5,'nodes':1,'oof_hits':0})
            arms=(('guided',True),('guided',False),('random',True),('terrain',True))
            for arm,cache in arms:
                cfg=MorphogenesisConfig(growth=GrowthConfig(rounds=3,proposals_per_round=3,
                      max_evaluations=evaluations,max_nodes=6,max_estimated_fits=30,
                      n_folds=2,max_search_seconds=18,random_state=seed,
                      bases=('ridge','tree','extra_tree','hist_boost')),
                      arm=arm,cache=cache,base_seed_pool=('ridge','tree','extra_tree'))
                t=time.perf_counter()
                result=morphogenetic_search(X,y,config=cfg)
                pred=result.model.predict(Xt)
                elapsed=time.perf_counter()-t
                label=f'AGG_{arm}' + ('_cache' if cache else '_no_cache')
                rmse=float(np.sqrt(np.mean((pred-yt)**2)))
                rows.append({'task':task,'seed':seed,'model':label,
                             'rmse':rmse,'seconds':elapsed,'evaluations':result.evaluated,
                             'nodes':len(result.selected_spec.ancestors(result.selected_spec.output).nodes),
                             'oof_hits':result.cache_stats['oof']['hits'] if cache else 0})
                result.save(trace/f'{task}_{seed}_{label}.json')
            subset={r['model']:r for r in rows if r['task']==task and r['seed']==seed}
            if not np.isclose(subset['AGG_guided_cache']['rmse'],subset['AGG_guided_no_cache']['rmse'],rtol=1e-10):
                raise AssertionError('Cache changed chosen predictions')
            pd.DataFrame(rows).to_csv(out/'raw.csv',index=False)
            print(task,seed,'complete',flush=True)
    df=pd.DataFrame(rows)
    ref=df[df.model=='XGBoost_tuned4'][['task','seed','rmse']].rename(columns={'rmse':'reference'})
    joined=df.merge(ref,on=['task','seed'])
    joined['relative']=joined.rmse/joined.reference
    summary=joined.groupby('model',as_index=False).agg(n=('relative','size'),
                  geometric_relative_rmse=('relative',lambda x:float(np.exp(np.log(x).mean()))),
                  median_seconds=('seconds','median'),
                  median_nodes=('nodes','median'),oof_cache_hits=('oof_hits','sum'))
    summary.to_csv(out/'summary.csv',index=False)
    meta={'tasks':list(tasks),'seeds':list(seeds),'n_train':195,'n_test':280,
          'candidate_limit':evaluations,'test_data_used_for_search':False,
          'caveats':['IID regression only','One internal holdout adaptively queried',
                     'Caps are number of candidate graph fits, not equal CPU-seconds',
                     'XGBoost tune uses four preselected configurations',
                     'No production hard wall clock enforcement in in-process search']}
    (out/'manifest.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False))
    print(summary.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='results/v2/benchmark')
    p.add_argument('--seeds',nargs='+',type=int,default=[3,11,19])
    p.add_argument('--evaluations',type=int,default=7)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args();run(args.out,tuple(args.seeds),args.evaluations,args.resume)
