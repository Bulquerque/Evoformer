"""Supplementary real-data replication (not used to tune algorithm design).

Diabetes (scikit-learn) and Engel food-income expenditure (statsmodels).
Labels are held out before any standardization/search. The study has only TWO
independent datasets; split seeds are repeated measures, not independent tasks.
"""
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from evoformer import MorphogenesisConfig, GrowthConfig, morphogenetic_search
from examples.benchmark_v2 import _tuned_xgb
from examples.benchmark_v22 import starter, POLICIES


def data(name,seed):
    if name=='diabetes':
        X,y=load_diabetes(return_X_y=True,scaled=False)
    elif name=='engel':
        frame=sm.datasets.engel.load_pandas().data
        X=frame[['foodexp']].to_numpy(); y=frame['income'].to_numpy()
    else:raise ValueError(name)
    train,test=train_test_split(np.arange(len(y)),test_size=.25,random_state=seed)
    scaler=StandardScaler().fit(X[train])  # never fit preprocessing on test
    return scaler.transform(X[train]),np.asarray(y)[train],scaler.transform(X[test]),np.asarray(y)[test]


def run(out='results/v22/real',seeds=(3,11,19,27)):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    (out/'traces').mkdir(exist_ok=True)
    rows=[]
    selected=['global','local_corr','local_conditional','local_corr_gate','local_random_site','random_local']
    for dataset in ('diabetes','engel'):
        for seed in seeds:
            X,y,Xt,yt=data(dataset,seed)
            baseline,sec=_tuned_xgb(X,y,Xt,yt,seed)
            rows.append({'task':dataset,'seed':seed,'model':'XGBoost_tuned4',
                         'rmse':baseline,'seconds':sec,'nodes':1,'evaluations':5})
            for name,m in [('Ridge',Ridge(alpha=1)),('ExtraTrees',ExtraTreesRegressor(
                        n_estimators=80,max_depth=8,min_samples_leaf=2,
                        random_state=seed,n_jobs=1))]:
                tic=time.perf_counter()
                with threadpool_limits(limits=1):m.fit(X,y);pred=m.predict(Xt)
                rows.append({'task':dataset,'seed':seed,'model':name,
                     'rmse':float(np.sqrt(np.mean((pred-yt)**2))),
                     'seconds':time.perf_counter()-tic,'nodes':1,'evaluations':1})
            initial=starter('branched')
            for name,arm,local,site,gate in POLICIES:
                if name not in selected:continue
                growth=GrowthConfig(rounds=4,proposals_per_round=4,max_evaluations=8,
                    max_nodes=8,max_estimated_fits=65,n_folds=2,
                    max_search_seconds=25,random_state=seed,
                    bases=('ridge','tree','extra_tree'))
                cfg=MorphogenesisConfig(growth=growth,arm=arm,cache=True,
                    diversity=False,base_seed_pool=('ridge','tree','extra_tree'),
                    local_search=local,local_site_strategy=site,selection_gate=gate,
                    gate_strength=.75,local_probability=.7,local_exploration=.15)
                tic=time.perf_counter()
                with threadpool_limits(limits=1):
                    outcom=morphogenetic_search(X,y,config=cfg,initial=initial)
                    pred=outcom.model.predict(Xt)
                rows.append({'task':dataset,'seed':seed,'model':name,
                    'rmse':float(np.sqrt(np.mean((pred-yt)**2))),
                    'seconds':time.perf_counter()-tic,
                    'nodes':len(outcom.selected_spec.nodes),'evaluations':outcom.evaluated})
                outcom.save(out/'traces'/f'{dataset}_{seed}_{name}.json')
            pd.DataFrame(rows).to_csv(out/'raw.csv',index=False)
            print(dataset,seed,'completed',flush=True)
    frame=pd.DataFrame(rows)
    x=frame[frame.model=='XGBoost_tuned4'][['task','seed','rmse']].rename(columns={'rmse':'ref'})
    frame=frame.merge(x,on=['task','seed'])
    frame['ratio']=frame.rmse/frame.ref
    summary=frame.groupby(['task','model'],as_index=False).agg(
       n=('ratio','size'),relative_rmse=('ratio',lambda x:float(np.exp(np.mean(np.log(x))))),
       median_seconds=('seconds','median'),median_nodes=('nodes','median'))
    summary.to_csv(out/'summary.csv',index=False)
    (out/'manifest.json').write_text(json.dumps({'datasets':['diabetes','engel'],
       'references':['scikit-learn: load_diabetes','statsmodels: Engel (1857)'],
       'seeds':list(seeds),'train_fraction':.75,'test_fraction':.25,
       'preprocessing':'standard scaler fit on development train only',
       'note':'Only 2 real datasets; repeated random splits are not independent datasets.'},indent=2))
    print(summary.to_string(index=False))

if __name__=='__main__':run()
