"""Offline outer CV. Each worker writes a separate task/fold record."""
import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import process_time
import numpy as np
import pandas as pd
import plotly.express as px
import statsmodels.api as sm
from sklearn.datasets import load_diabetes, make_friedman1
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor
from evoformer import GrowthConfig, morphogenetic_search, reproducible_morphogenesis_config
from evoformer.composition import structures, GraphModel

NEW = 'Tips Carshare Gapminder Iris ANES STAR Cancer Wine Fertility'.split()
OLD = ['Diabetes', 'Engel', 'Fair']
SIM = 'Linear Friedman Limiar Ruido Curva Produto'.split()
TASKS = NEW + OLD + SIM
SEARCH = ['restart', 'evolve', 'bandit', 'placebo', 'guided', 'guided8', 'guided32']


def dataset(task):
    if task in SIM:
        rng = np.random.default_rng(2026)
        x = rng.normal(size=(600, 8))
        a, b = x[:, 0], x[:, 1]
        e = rng.normal(size=len(x))
        if task == 'Friedman':
            return make_friedman1(600, 8, noise=1, random_state=2026)
        return x, dict(Linear=2*a-b+.3*e, Limiar=np.where(a>0,b,-b)+.2*e,
                       Ruido=e, Curva=np.sin(2*a)+b*b+.3*e, Produto=a*b+.2*e)[task]
    if task in ('Iris','Wine'):
        from sklearn.datasets import load_iris, load_wine
        x = (load_iris if task=='Iris' else load_wine)().data
        idx = 2 if task=='Iris' else 0
        return np.delete(x,idx,axis=1),x[:,idx]
    if task == 'Diabetes':
        return load_diabetes(return_X_y=True, scaled=False)
    if task == 'Tips':
        d, target, cols = px.data.tips(), 'tip', ['total_bill','size']
    elif task == 'Carshare':
        d, target, cols = px.data.carshare(), 'car_hours', ['centroid_lat','centroid_lon']
    elif task == 'Gapminder':
        d = px.data.gapminder().query('year == 2007').copy()
        d['logGDP'] = np.log(d.gdpPercap)
        target, cols = 'lifeExp', ['logGDP','pop']
    else:
        name, target, cols = {
            'ANES': ('anes96','TVnews','age educ income selfLR popul'),
            'STAR': ('star98','rate','LOWINC PERASIAN PERBLACK PERHISP PERMINTE AVYRSEXP AVSALK PERSPENK PTRATIO PCTAF'),
            'Cancer': ('cancer','cancer','population'),
            'Fertility': ('fertility','2010','1960 1970 1980 1990 2000'),
            'Engel': ('engel','foodexp','income'),
            'Fair': ('fair','affairs','rate_marriage age yrs_married children religious educ')
        }[task]
        d = getattr(sm.datasets, name).load_pandas().data
        cols = cols.split()
        if task == 'STAR':
            d['rate'] = d.NABOVE/(d.NABOVE+d.NBELOW)
    d = d[cols+[target]].dropna()
    return d[cols].to_numpy(float), d[target].to_numpy(float)


def search(x, y, arm, seed):
    b = {'guided8':8,'guided32':32}.get(arm,16)
    g = GrowthConfig(max_evaluations=b, rounds=b, proposals_per_round=4, max_nodes=8,
                     n_folds=2, random_state=seed, bases=('ridge','tree','extra_tree'))
    cfg = reproducible_morphogenesis_config(growth=g, base_seed_pool=g.bases,
                                            shuffle_diagnostic_residuals=arm=='placebo')
    if arm in ('restart','evolve','bandit'):
        cfg = replace(cfg, arm=dict(restart='terrain',evolve='random',bandit='guided')[arm],
                      use_terrain_restarts=arm=='restart', use_mutation_bandit=arm=='bandit',
                      diagnostics_enabled=False, diagnostic_calibration='none',
                      contextual_override_probability=0.)
    out = morphogenetic_search(x, y, config=cfg)
    r = out.to_dict()
    if r['evaluated'] != b:
        raise RuntimeError((arm, r['stop'], r['evaluated']))
    return out.model, r


def fixed(seed):
    return dict(mean=DummyRegressor(), rf=RandomForestRegressor(n_estimators=100,random_state=seed,n_jobs=1),
                extra=ExtraTreesRegressor(n_estimators=100,random_state=seed,n_jobs=1),
                hist=HistGradientBoostingRegressor(max_iter=100, early_stopping=False, random_state=seed),
                xgb=XGBRegressor(n_estimators=100,max_depth=4,learning_rate=.08,n_jobs=1,random_state=seed),
                svr=make_pipeline(StandardScaler(),SVR()), **{
                    k:GraphModel(v,random_state=seed,n_folds=2) for k,v in structures().items()})


def job(args):
    folder, task, fold = args
    x,y = dataset(task)
    tr,te = list(KFold(5,shuffle=True,random_state=2026).split(x))[fold]
    seed = 701+fold
    rows = []
    with threadpool_limits(1):
        models = fixed(seed)
        for arm in list(models)+SEARCH:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                start = process_time()
                if arm in SEARCH:
                    m,r = search(x[tr],y[tr],arm,seed)
                else:
                    m,r = models[arm].fit(x[tr],y[tr]),{}
                p = m.predict(x[te])
                cpu = process_time()-start
            assert p.shape == y[te].shape and np.isfinite(p).all()
            err = p-y[te]
            h = r.get('history',[])
            probes = [e['strength'] for e in h if e['status']=='diagnostic_calibration']
            rows.append(dict(task=task,fold=fold,arm=arm,n=len(te),features=x.shape[1],
                             sse=float(err@err),sae=float(abs(err).sum()),cpu=cpu,
                             nodes=len(r.get('graph',{}).get('nodes',[])),evaluated=r.get('evaluated',0),
                             probes=len(probes),positive=sum(v>0 for v in probes),
                             warnings=[w.category.__name__ for w in caught],
                             graph=r.get('graph'), trace=[{k:e[k] for k in
                               ('action','status','hash','parent_hash','winner_accepted','objective','strength','nodes')
                               if k in e} for e in h]))
    (folder/f'{task}_{fold}.json').write_text(json.dumps(rows,allow_nan=False))
    return task,fold


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('--workers',type=int,default=2)
    a=ap.parse_args()
    a.folder.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(a.workers) as pool:
        for key in pool.map(job,[(a.folder,t,f) for t in TASKS for f in range(5)]):
            print(key,flush=True)
