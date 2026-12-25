"""Paired synthetic benchmark. This does NOT establish paper-level superiority.

Usage: python examples/benchmark_intelligent_growth.py --out results/v09
Never pass external test labels to architecture search.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import time
import warnings

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from threadpoolctl import threadpool_limits

from evoformer import GrowthConfig
from evoformer.intelligent_growth import IntelligentConfig, intelligent_grow_graph, describe


def synth(problem, seed, n_train=230, n_test=280):
    rng=np.random.default_rng(seed)
    X=rng.uniform(-2,2,size=(n_train+n_test,6))
    if problem=='extrapolation':
        X[:n_train]=rng.uniform(-2,.5,size=(n_train,6))
        X[n_train:]=rng.uniform(.7,2,size=(n_test,6))
    a,b,c,d,e,f = X.T
    if problem=='linear': target=2*a-1.5*b+.7*c
    elif problem=='friedman':target=2*np.sin(np.pi*a*b)+.4*(c+.4)**2+1.1*d-.4*e
    elif problem=='piecewise':target=np.where(c<-.5,2*a-b,np.where(c<.5,np.sin(3*a*b)+c,1.5*(a-.4)**2+b))
    elif problem=='extrapolation':target=2*a-1.5*b+.7*c+.15*a*b
    else:raise ValueError(problem)
    y=target + rng.normal(0,.25,size=len(target))
    return X[:n_train],y[:n_train],X[n_train:],y[n_train:]


def run(outdir, seeds=(4,12), max_evals=7, diverse=False):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for problem in ('linear','friedman','piecewise','extrapolation'):
        for seed in seeds:
            X,y,Xt,yt=synth(problem,seed)
            models={
                'Ridge':Ridge(alpha=1.),
                'ExtraTrees':ExtraTreesRegressor(n_estimators=80,max_depth=8,min_samples_leaf=2,n_jobs=1,random_state=seed),
                'HistBoost':HistGradientBoostingRegressor(max_iter=90,max_leaf_nodes=15,learning_rate=.075,random_state=seed),
            }
            try:
                from xgboost import XGBRegressor
                models['XGBoost']=XGBRegressor(n_estimators=100,max_depth=3,learning_rate=.075,
                    subsample=.9,colsample_bytree=.9,n_jobs=1,random_state=seed,verbosity=0)
            except ImportError:
                pass
            for name,model in models.items():
                start=time.perf_counter()
                with threadpool_limits(limits=1):
                    model.fit(X,y);pred=model.predict(Xt)
                elapsed=time.perf_counter()-start
                rows.append({'task':problem,'seed':seed,'model':name,
                             'rmse':float(np.sqrt(mean_squared_error(yt,pred))),
                             'seconds':elapsed,'evaluations':1,'nodes':1,
                             'depth':1,'archive_cells':0})
            for mode in ('random_growth','residual_growth','adaptive'):
                growth=GrowthConfig(rounds=3,proposals_per_round=3,max_evaluations=max_evals,
                    max_nodes=5,max_estimated_fits=22,n_folds=2,max_search_seconds=15,
                    random_state=seed,selection_complexity=.002,selection_time=.0005,
                    bases=('ridge','tree','extra_tree','hist_boost'))
                config=IntelligentConfig(growth=growth,mode=mode,
                   mutations=('residual','branch','deepen','merge','feature','rewire',
                              'prune','replace','tune','restart'),
                   use_cost_surrogate=True,max_predicted_candidate_seconds=4,
                   initial_population=('ridge','tree','hist_boost') if diverse else ('ridge',))
                start=time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',category=UserWarning)
                    out=intelligent_grow_graph(X,y,config=config)
                pred=out.model.predict(Xt)
                total=time.perf_counter()-start
                shape=describe(out.selected_spec)
                name='AGG-'+mode
                rows.append({'task':problem,'seed':seed,'model':name,
                             'rmse':float(np.sqrt(mean_squared_error(yt,pred))),
                             'seconds':total,'evaluations':out.full_evaluations,
                             'nodes':shape.nodes,'depth':shape.depth,'archive_cells':len(out.archive.cells)})
                out.save(outdir/f'trace_{problem}_{seed}_{mode}.json')
            print(problem,seed,'completed',flush=True)
    with (outdir/'raw.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    models=sorted(set(r['model'] for r in rows))
    summaries=[]
    for model in models:
        subset=[r for r in rows if r['model']==model]
        rel=[]
        for r in subset:
            peers=[k for k in rows if k['task']==r['task'] and k['seed']==r['seed']]
            denom=next(v['rmse'] for v in peers if v['model']=='XGBoost') if 'XGBoost' in models else min(v['rmse'] for v in peers)
            rel.append(r['rmse']/denom)
        summaries.append({'model':model,'geometric_relative_rmse':float(np.exp(np.mean(np.log(rel)))),
                          'median_seconds':float(np.median([r['seconds'] for r in subset])),
                          'median_evaluations':float(np.median([r['evaluations'] for r in subset])),
                          'median_archive_cells':float(np.median([r['archive_cells'] for r in subset]))})
    summary={'protocol':{'tasks':4,'seeds':list(seeds),'max_evaluations_per_run':max_evals,
        'n_train':230,'n_test':280,'diverse_initial_roots':diverse,'holdout':'test labels never used for search',
        'warning':'Equal FULL-fit count cap, not equal wall-clock or GPU budgets; illustrative small study'},
        'summary':summaries,'results':len(rows)}
    (outdir/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='results/v09')
    parser.add_argument('--seeds',type=int,nargs='+',default=[4,12])
    parser.add_argument('--max-evals',type=int,default=7)
    parser.add_argument('--diverse',action='store_true')
    args=parser.parse_args()
    print(json.dumps(run(args.out,tuple(args.seeds),args.max_evals,args.diverse),indent=2))
