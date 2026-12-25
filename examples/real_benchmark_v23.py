"""External replication on diabetes and Engel using development-only search."""
from pathlib import Path
import json, time, argparse
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.linear_model import Ridge
from evoformer import GrowthConfig,MorphogenesisConfig,morphogenetic_search
from examples.benchmark_real_v22 import data
from examples.benchmark_v2 import _tuned_xgb
from examples.benchmark_v23 import starter

# Pre-registered selection. No tuning of these policies on the real labels.
POLICIES=[
 ('global',False,'correlation','always','guided'),
 ('corr_local',True,'correlation','always','guided'),
 ('topology_corr',True,'correlation','branch_aware','guided'),
 ('topology_credit',True,'credit','branch_aware','guided'),
 ('random_growth',True,'random','branch_aware','random'),
]

def run(path='results/v23/real',seeds=(3,11,19,27),layouts=('single','branched')):
    out=Path(path);out.mkdir(exist_ok=True,parents=True);(out/'traces').mkdir(exist_ok=True)
    rows=[]
    for task in ('diabetes','engel'):
        for seed in seeds:
            X,y,Xt,yt=data(task,seed)
            for layout in layouts:
                initial=starter(layout)
                rmse,t=_tuned_xgb(X,y,Xt,yt,seed)
                rows.append({'task':task,'seed':seed,'layout':layout,'model':'XGBoost_tuned4','rmse':rmse,
                             'wall_seconds':t,'cpu_seconds':t,'evaluations':5,'nodes':1})
                t0=time.perf_counter();c0=time.process_time()
                with threadpool_limits(limits=1):reg=Ridge(alpha=1.).fit(X,y);pred=reg.predict(Xt)
                rows.append({'task':task,'seed':seed,'layout':layout,'model':'Ridge',
                             'rmse':np.sqrt(np.mean((pred-yt)**2)),
                             'wall_seconds':time.perf_counter()-t0,'cpu_seconds':time.process_time()-c0,
                             'evaluations':1,'nodes':1})
                for name,local,site,trigger,arm in POLICIES:
                    g=GrowthConfig(rounds=4,proposals_per_round=4,max_evaluations=8,
                        max_nodes=8,max_estimated_fits=65,n_folds=2,max_search_seconds=25,
                        random_state=seed,bases=('ridge','tree','extra_tree'))
                    cfg=MorphogenesisConfig(growth=g,arm=arm,cache=True,diversity=False,
                        local_search=local,local_site_strategy=site,
                        local_trigger=trigger,empty_site_fallback='uniform',
                        local_probability=.70,local_exploration=.15)
                    t0=time.perf_counter();c0=time.process_time()
                    with threadpool_limits(limits=1):
                        result=morphogenetic_search(X,y,initial=initial,config=cfg)
                        pred=result.model.predict(Xt)
                    rows.append({'task':task,'seed':seed,'layout':layout,'model':name,
                                 'rmse':np.sqrt(np.mean((pred-yt)**2)),
                                 'wall_seconds':time.perf_counter()-t0,
                                 'cpu_seconds':time.process_time()-c0,
                                 'evaluations':result.evaluated,'nodes':len(result.selected_spec.nodes)})
                    result.save(out/'traces'/f'{task}_{seed}_{layout}_{name}.json')
                pd.DataFrame(rows).to_csv(out/'raw.csv',index=False)
                print('REAL COMPLETED',task,seed,layout,flush=True)
    d=pd.DataFrame(rows)
    base=d[d.model=='XGBoost_tuned4'][['task','seed','layout','rmse']].rename(columns={'rmse':'ref'})
    df=d.merge(base,on=['task','seed','layout']);df['relative_rmse']=df.rmse/df.ref
    summary=df.groupby(['task','layout','model'],as_index=False).agg(
       n=('relative_rmse','size'),geo_relative=('relative_rmse',lambda z:float(np.exp(np.log(z).mean()))),
       median_cpu=('cpu_seconds','median'))
    summary.to_csv(out/'summary.csv',index=False)
    (out/'manifest.json').write_text(json.dumps({'datasets':['sklearn diabetes','statsmodels engel'],
        'seeds':list(seeds),'layouts':list(layouts),'policies':POLICIES,
        'source':'examples/benchmark_real_v22.py: data',
        'caution':'Only two independent datasets, repeated splits; test labels never given to search. CPU not matched.'},indent=2))
    return summary
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='results/v23/real')
    args=ap.parse_args();print(run(args.out).to_string(index=False))
