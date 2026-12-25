"""v1.0 reproducible, paired benchmark. No external-test labels passed to search.

The code includes the v0.9 policy as a true ablation with the same evaluator,
not a historical CSV. Two v1.0 configurations share the SAME candidate seed
and parent policy to measure leaf cache effects without changing predictions.
"""
from __future__ import annotations
import argparse, csv, json, time, warnings
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from xgboost import XGBRegressor
from evoformer.growth import GrowthConfig
from evoformer.intelligent_growth import IntelligentConfig,intelligent_grow_graph,describe


def data(task,seed,n_train=230,n_test=280):
    rng=np.random.default_rng(100_000+seed)
    X=rng.uniform(-2,2,size=(n_train+n_test,6))
    if task=='extrapolation':
        X[:n_train]=rng.uniform(-2,.5,(n_train,6))
        X[n_train:]=rng.uniform(.7,2,(n_test,6))
    a,b,c,d,e,f=X.T
    if task=='linear':mu=2*a-1.5*b+.7*c
    elif task=='friedman':mu=2*np.sin(np.pi*a*b)+.4*(c+.4)**2+1.1*d-.4*e
    elif task=='piecewise':mu=np.where(c<-.5,2*a-b,np.where(c<.5,np.sin(3*a*b)+c,1.5*(a-.4)**2+b))
    elif task=='extrapolation':mu=2*a-1.5*b+.7*c+.15*a*b
    elif task=='mixed':mu=(np.where(a<-.4,2*b-c, np.where(a<.6,2*np.sin(b*c)+d, (b-1)**2+1.5*e))
                             +.3*np.cos(3*f*d))
    else:raise ValueError(task)
    y=mu+rng.normal(0,.25,size=len(mu))
    return X[:n_train],y[:n_train],X[n_train:],y[n_train:]


def benchmark(out,seeds=(4,12,20),max_evals=8):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    methods=('v09_adaptive','v10_adaptive_no_cache','v10_adaptive_cache','v10_random_cache')
    rows=[];trace_dir=out/'traces';trace_dir.mkdir(exist_ok=True)
    tasks=('linear','friedman','piecewise','extrapolation','mixed')
    for task in tasks:
        for seed in seeds:
            X,y,Xt,yt=data(task,seed)
            reference={
                'Ridge':Ridge(alpha=1),
                'ExtraTrees':ExtraTreesRegressor(n_estimators=80,max_depth=8,min_samples_leaf=2,n_jobs=1,random_state=seed),
                'XGBoost':XGBRegressor(n_estimators=150,max_depth=3,learning_rate=.075,
                        subsample=.9,colsample_bytree=.9,n_jobs=1,random_state=seed,verbosity=0),
            }
            for label,m in reference.items():
                t=time.perf_counter()
                with threadpool_limits(limits=1):m.fit(X,y);p=m.predict(Xt)
                rows.append({'task':task,'seed':seed,'model':label,'rmse':float(np.sqrt(np.mean((p-yt)**2))),
                            'seconds':time.perf_counter()-t,'evaluations':1,'nodes':1,'depth':1,
                            'cache_hits':0,'cache_misses':0,'archive_cells':0})
            for method in methods:
                cfg=GrowthConfig(rounds=4,proposals_per_round=4,max_evaluations=max_evals,
                    max_nodes=6,max_estimated_fits=24,n_folds=2,
                    max_search_seconds=14,random_state=seed, selection_complexity=.002,
                    selection_time=0.,bases=('ridge','tree','extra_tree','hist_boost'))
                v10=method.startswith('v10')
                opts=IntelligentConfig(growth=cfg,
                   mode='random_growth' if 'random' in method else 'adaptive',
                   mutations=('residual','branch','deepen','merge','feature','rewire',
                              'prune','replace','tune','restart'),
                   initial_population=('ridge','tree','hist_boost'),
                   use_cost_surrogate=False,common_candidate_seed=v10,
                   parent_sampling='quality_diversity' if v10 else 'uniform',
                   legal_mutations=v10,share_leaf_fits=method in ('v10_adaptive_cache','v10_random_cache'))
                tic=time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',UserWarning)
                    res=intelligent_grow_graph(X,y,config=opts)
                pred=res.model.predict(Xt)
                duration=time.perf_counter()-tic
                shape=describe(res.selected_spec)
                stats=res.fit_cache_stats or {}
                rows.append({'task':task,'seed':seed,'model':method,
                    'rmse':float(np.sqrt(np.mean((pred-yt)**2))),
                    'seconds':duration,'evaluations':res.full_evaluations,
                    'nodes':shape.nodes,'depth':shape.depth,
                    'cache_hits':stats.get('hits',0),'cache_misses':stats.get('misses',0),
                    'archive_cells':len(res.archive.cells)})
                res.save(trace_dir/f'{task}_{seed}_{method}.json')
            # Equal-seed cache on/off has identical validation quality whenever
            # timing selection penalties are disabled (we set selection_time=0).
            a=next(r for r in rows if r['task']==task and r['seed']==seed and r['model']=='v10_adaptive_no_cache')
            b=next(r for r in rows if r['task']==task and r['seed']==seed and r['model']=='v10_adaptive_cache')
            if not np.isclose(a['rmse'],b['rmse'],rtol=2e-9,atol=2e-9):
                raise AssertionError(f'Cache prediction mismatch for {task}, {seed}: {a}, {b}')
            print(task,seed,'complete',flush=True)
            with (out/'raw.csv').open('w',newline='',encoding='utf8') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    s=[]
    for m in sorted(set(r['model'] for r in rows)):
        a=[r for r in rows if r['model']==m]
        rel=[];wins=0
        for r in a:
            base=next(z['rmse'] for z in rows if z['task']==r['task'] and z['seed']==r['seed'] and z['model']=='XGBoost')
            rel.append(r['rmse']/base)
            wins+=(r['rmse']<base)
        s.append({'model':m,'geo_relative_rmse':float(np.exp(np.mean(np.log(rel)))),
                  'median_seconds':float(np.median([x['seconds'] for x in a])),
                  'wins_vs_xgb':int(wins), 'mean_nodes':float(np.mean([x['nodes'] for x in a])),
                  'cache_hits_total':int(sum(x['cache_hits'] for x in a))})
    report={'task_families':list(tasks),'seeds':list(seeds),'n_train':230,'n_test':280,
            'same_test_splits':True,'max_evaluations':max_evals,
            'split_comment':'development data passed to search, external test labels never used',
            'comparison_caution':'same candidate fits cap, not equal wall-time CPU budget; caches reduce time; XGB is fixed hyperparameters',
            'results':s}
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='results/v10')
    ap.add_argument('--seeds',type=int,nargs='+',default=[4,12,20])
    ap.add_argument('--max-evals',type=int,default=8)
    opts=ap.parse_args()
    print(json.dumps(benchmark(opts.out,tuple(opts.seeds),opts.max_evals),indent=2))
