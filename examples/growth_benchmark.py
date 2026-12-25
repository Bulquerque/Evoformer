"""Reproducible independent external-test pilot: three AGG policies vs baselines.

Usage:
  python examples/growth_benchmark.py --seeds 2 --limit 8
  python examples/growth_benchmark.py --seeds 1 --limit 4 --fast

This pilot is exploratory, NOT a statistical proof or compute-matched SOTA claim.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import time
import warnings
import platform

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from evoformer import GrowthConfig,grow_graph


def task_data(name,seed,n_train=280,n_test=440):
    rng=np.random.default_rng(seed*101+1101)
    X=rng.uniform(-2,2,(n_train,8))
    Xt=rng.uniform(.8,3.0,(n_test,8)) if name=='shift' else rng.uniform(-2,2,(n_test,8))
    def f(Z):
        a,b,c,d,e,f,g,h=Z.T
        if name=='linear':return 3*a-2*b+.5*c
        if name=='friedman':return 10*np.sin(np.pi*(a+2)/4*(b+2)/4)+3*(c**2)+1.5*d
        if name=='mixed':return np.where(c<-.6, 3*a-2*b,
                              np.where(c>.65, 3*np.sin(a*b)+.5*d**2, (a-.8)**2+1.4*b))
        if name=='interaction':return 3*np.sin(2*a*b)+2*c*d+1.4*e**2-.2*f
        if name=='shift':return 2.2*a+1.5*b+np.sin(3*c)+.3*d
        raise ValueError(name)
    signal=f(X)
    noise=.13*max(float(np.std(signal)),1e-9)
    return X,signal+rng.normal(0,noise,len(X)),Xt,f(Xt)+rng.normal(0,noise,len(Xt)),noise


def baselines(seed):
    return {
        'Ridge':make_pipeline(StandardScaler(),Ridge(alpha=1.)),
        'MLP_24x24':make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(24,24),
                         alpha=.05,max_iter=180,random_state=seed,early_stopping=False)),
        'RandomForest_80':RandomForestRegressor(n_estimators=80,max_depth=9,
                         min_samples_leaf=3,random_state=seed,n_jobs=1),
        'ExtraTrees_80':ExtraTreesRegressor(n_estimators=80,max_depth=9,
                         min_samples_leaf=3,random_state=seed,n_jobs=1),
        'XGBoost_150':XGBRegressor(n_estimators=150,max_depth=3,learning_rate=.07,
                         subsample=.9,colsample_bytree=.95,random_state=seed,n_jobs=1,verbosity=0),
    }


def evaluate_baseline(name,model,X,y,Xt,yt):
    t0=time.perf_counter()
    with threadpool_limits(limits=1):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model.fit(X,y)
        pred=model.predict(Xt)
    sec=time.perf_counter()-t0
    return {'model':name,'test_rmse':float(np.sqrt(mean_squared_error(yt,pred))),
            'total_seconds':sec,'search_seconds':0.,'fit_seconds':sec,
            'selected_nodes':1,'full_evaluations':1,'pilot_evaluations':0,'status':'ok'}


def tuned_xgb(seed,X,y,Xt,yt):
    tr,va=train_test_split(np.arange(len(y)),test_size=.23,random_state=seed)
    params=[(60,2,.08),(120,2,.08),(150,3,.07),(120,4,.07),(230,2,.045),(80,5,.08)]
    start=time.perf_counter()
    pool=[]
    with threadpool_limits(limits=1):
        for i,(n,d,l) in enumerate(params):
            model=XGBRegressor(n_estimators=n,max_depth=d,learning_rate=l,n_jobs=1,
                               random_state=seed,verbosity=0)
            model.fit(X[tr],y[tr]);pr=model.predict(X[va])
            pool.append((float(np.sqrt(mean_squared_error(y[va],pr))),i))
        sel=min(pool)[1]
        n,d,l=params[sel]
        model=XGBRegressor(n_estimators=n,max_depth=d,learning_rate=l,n_jobs=1,
                           random_state=seed,verbosity=0)
        model.fit(X,y);pred=model.predict(Xt)
    sec=time.perf_counter()-start
    return {'model':'XGBoost_tuned6','test_rmse':float(np.sqrt(mean_squared_error(yt,pred))),
            'total_seconds':sec,'search_seconds':sec,'fit_seconds':sec,
            'selected_nodes':1,'full_evaluations':len(params),'pilot_evaluations':0,'status':'ok',
            'selected_xgb_params':dict(n_estimators=n,max_depth=d,learning_rate=l)}


def dot_graph(graph):
    lines=['digraph G {','rankdir=TB;','graph [bgcolor="white", nodesep=".32", ranksep=".57",pad=".25"];',
           'node [shape=box,style="rounded,filled",fontname="DejaVu Sans",fontsize=10];',
           'edge [color="#64748b",arrowsize=.7];',
           'X [label="Input X",fillcolor="#e2e8f0"];']
    fill={'base':'#dbeafe','residual':'#fce7f3','mean':'#ccfbf1','stack':'#a7f3d0',
          'attention':'#e9d5ff','blend':'#99f6e4','feature':'#fef3c7','bag':'#fecaca','boost':'#fde68a'}
    for node in graph.nodes:
        desc=(node.op.upper()+'\\n'+node.kind) if node.op in ('base','residual','feature') else node.op.upper()
        lines.append(f'"{node.id}" [label="{desc}",fillcolor="{fill.get(node.op,"#e2e8f0")}"];')
        if not node.parents:lines.append(f'X -> "{node.id}";')
        else:
            for p in node.parents:lines.append(f'"{p}" -> "{node.id}";')
            if node.op in ('base','residual') and node.input_mode=='concat':
                lines.append(f'X -> "{node.id}" [style=dashed,color="#cbd5e1"];')
    lines.append('}')
    return '\n'.join(lines)


def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    (out/'traces').mkdir(exist_ok=True)
    jobs=[(task,seed) for task in ['linear','friedman','mixed','interaction','shift'] for seed in range(args.seeds)]
    if args.limit:jobs=jobs[:args.limit]
    rows=[]; traces={}
    for i,(task,seed) in enumerate(jobs,1):
        X,y,Xt,yt,noise=task_data(task,seed)
        print(f'[{i}/{len(jobs)}] {task} seed={seed} noise={noise:.3f}',flush=True)
        for name,model in baselines(seed).items():
            row=evaluate_baseline(name,model,X,y,Xt,yt)
            rows.append({'task':task,'seed':seed,**row})
        rows.append({'task':task,'seed':seed,**tuned_xgb(seed,X,y,Xt,yt)})
        cfg=GrowthConfig(rounds=(2 if args.fast else 3),
                         proposals_per_round=(4 if args.fast else 7),
                         max_evaluations=(4 if args.fast else 8),
                         max_nodes=(5 if args.fast else 7),
                         max_estimated_fits=(22 if args.fast else 45),
                         n_folds=2,random_state=seed+173,
                         max_search_seconds=(12 if args.fast else 35),
                         max_candidate_seconds=12,bases=('ridge','tree','extra_tree','mlp','xgboost'),
                         pilot_fraction=.70,finalists_per_round=2,
                         selection_complexity=.002,selection_time=.0005)
        for arm in ('guided','random','terrain'):
            start=time.perf_counter()
            try:
                result=grow_graph(X,y,config=cfg,arm=arm)
                with threadpool_limits(limits=1):pred=result.model.predict(Xt)
                elapsed=time.perf_counter()-start
                rmse=float(np.sqrt(mean_squared_error(yt,pred)))
                row={'model':'Evoformer_AGG_'+arm,'test_rmse':rmse,'total_seconds':elapsed,
                     'search_seconds':result.elapsed_seconds,'fit_seconds':result.final_fit_seconds,
                     'selected_nodes':len(result.selected_spec.nodes),'full_evaluations':result.full_evaluations,
                     'pilot_evaluations':result.pilot_evaluations,'status':'ok',
                     'selected_hash':result.selected_spec.fingerprint(), 'stop':result.stopped_reason}
                artifact=result.to_dict();artifact['external_test_rmse']=rmse
                traces[f'{task}_{seed}_{arm}']=artifact
                (out/'traces'/f'{task}_seed{seed}_{arm}.json').write_text(
                    json.dumps(artifact,indent=2,ensure_ascii=False),encoding='utf8')
                if i==1:
                    (out/f'topology_{arm}.dot').write_text(dot_graph(result.selected_spec),encoding='utf8')
            except Exception as ex:
                row={'model':'Evoformer_AGG_'+arm,'test_rmse':float('nan'),
                     'total_seconds':time.perf_counter()-start,'status':'failed','error':f'{type(ex).__name__}: {ex}'}
            rows.append({'task':task,'seed':seed,**row})
        frame=pd.DataFrame(rows)
        frame.to_csv(out/'raw_results.csv',index=False)
    df=pd.DataFrame(rows)
    if not df.empty:
        xgb=df[df.model=='XGBoost_tuned6'].set_index(['task','seed']).test_rmse
        summary=[]
        for model,g in df.groupby('model'):
            z=g.set_index(['task','seed']).test_rmse
            ratio=z/xgb.reindex(z.index)
            summary.append({'model':model,'scenarios':int(len(z)),'gm_rmse_relative_to_tuned_xgb':float(np.exp(np.log(ratio).mean())),
                            'mean_train_and_search_seconds':float(g.total_seconds.mean()),
                            'median_train_and_search_seconds':float(g.total_seconds.median()),
                            'external_wins_vs_tuned_xgb':int((ratio<1).sum()),
                            'failed':int((g.status!='ok').sum())})
        summary=sorted(summary,key=lambda x:x['gm_rmse_relative_to_tuned_xgb'])
        pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    metadata={'type':'evoformer.agg.benchmark.v1','jobs':jobs,'seeds':args.seeds,'config':'fixed in script',
              'numpy':np.__version__,'python':platform.python_version(),
              'note':'Exploratory. Shared external tests; selection never uses test labels. Tuned-XGB search separate and not exactly CPU-matched.'}
    (out/'manifest.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
    print('SUMMARY:')
    print(pd.DataFrame(summary).to_string(index=False,float_format=lambda x:f'{x:.3f}'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,default=2)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--fast',action='store_true')
    p.add_argument('--output',default='results/pilot')
    run(p.parse_args())
