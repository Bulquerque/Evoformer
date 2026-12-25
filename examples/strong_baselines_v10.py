"""Independent external baselines supplement, no refitting Evoformer required.

Tuning uses a split carved from development ONLY, then refits on full
training observations. The external test is scored once after selection.
"""
from __future__ import annotations
import csv, json, time, warnings
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from xgboost import XGBRegressor
from threadpoolctl import threadpool_limits
from benchmark_v10 import data


def run(folder):
    folder=Path(folder)
    existing=list(csv.DictReader((folder/'raw.csv').open()))
    tasks=sorted({r['task'] for r in existing}); seeds=sorted({int(r['seed']) for r in existing})
    extras=[]
    grid=[(80,2,.08),(150,2,.05),(150,3,.08),(240,3,.05),
          (240,4,.05),(350,2,.04),(350,3,.035),(180,4,.09)]
    for task in tasks:
        for seed in seeds:
            X,y,Xt,yt=data(task,seed)
            Xtr,Xval,ytr,yval=train_test_split(X,y,test_size=.25,random_state=seed+518)
            baselines={
                'HistBoost':HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=15,learning_rate=.075,random_state=seed),
                'MLP_small':make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(24,),max_iter=250,
                                    alpha=.01,random_state=seed,early_stopping=True,n_iter_no_change=20)),
                'MLP_medium':make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(48,24),max_iter=250,
                                    alpha=.01,random_state=seed,early_stopping=True,n_iter_no_change=20)),
            }
            for label,model in baselines.items():
                start=time.perf_counter()
                with warnings.catch_warnings(),threadpool_limits(limits=1):
                    warnings.simplefilter('ignore',UserWarning)
                    model.fit(X,y);pred=model.predict(Xt)
                duration=time.perf_counter()-start
                extras.append({'task':task,'seed':seed,'model':label,
                   'rmse':float(np.sqrt(np.mean((pred-yt)**2))),
                   'seconds':duration,'evaluations':1,'nodes':1,'depth':1,
                   'cache_hits':0,'cache_misses':0,'archive_cells':0})
            start=time.perf_counter()
            best=None
            with threadpool_limits(limits=1):
                for n,d,lr in grid:
                    est=XGBRegressor(n_estimators=n,max_depth=d,learning_rate=lr,
                      subsample=.9,colsample_bytree=.9,n_jobs=1,random_state=seed,verbosity=0)
                    est.fit(Xtr,ytr)
                    val=est.predict(Xval)
                    rmse=float(np.sqrt(np.mean((val-yval)**2)))
                    if best is None or rmse<best[0]:best=(rmse,(n,d,lr))
                n,d,lr=best[1]
                final=XGBRegressor(n_estimators=n,max_depth=d,learning_rate=lr,
                  subsample=.9,colsample_bytree=.9,n_jobs=1,random_state=seed,verbosity=0)
                final.fit(X,y);pred=final.predict(Xt)
            duration=time.perf_counter()-start
            extras.append({'task':task,'seed':seed,'model':'XGBoost_tuned8',
                   'rmse':float(np.sqrt(np.mean((pred-yt)**2))),
                   'seconds':duration,'evaluations':9,'nodes':1,'depth':1,
                   'cache_hits':0,'cache_misses':0,'archive_cells':0})
        print('Strong baselines:',task,'done',flush=True)
    rows=existing+extras
    with (folder/'all_models.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return rows


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--folder',default='results/v10_final')
    print('rows',len(run(ap.parse_args().folder)))
