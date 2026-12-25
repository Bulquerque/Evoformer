"""Real-dataset checks for v2.4; two datasets, several held-out splits.
No external test labels enter model search; not a claim of broad generalization.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import pandas as pd,numpy as np
from threadpoolctl import threadpool_limits
from evoformer import GrowthConfig,MorphogenesisConfig,morphogenetic_search
from examples.benchmark_real_v22 import data
from examples.benchmark_v2 import _tuned_xgb
from examples.benchmark_v24 import POLICIES


def run(out='results/v24_real',seeds=(5,13,23)):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    (out/'traces').mkdir(exist_ok=True)
    rows=[]
    for dataset in ('diabetes','engel'):
      for seed in seeds:
        X,y,Xt,yt=data(dataset,seed)
        base,cost=_tuned_xgb(X,y,Xt,yt,seed)
        rows.append(dict(task=dataset,seed=seed,model='XGBoost_tuned4',rmse=base,wall_seconds=cost,
                         cpu_seconds=np.nan,nodes=1,evaluations=5))
        for name,kws in POLICIES.items():
            g=GrowthConfig(rounds=3,proposals_per_round=4,max_evaluations=7,
                max_nodes=6,max_estimated_fits=30,n_folds=2,max_search_seconds=20,
                random_state=seed,bases=('ridge','tree','extra_tree','hist_boost'))
            cfg=MorphogenesisConfig(growth=g,cache=True,diversity=True,
                  base_seed_pool=('ridge','tree','extra_tree'),local_search=False,**kws)
            start=time.perf_counter();cpu=time.process_time()
            with threadpool_limits(limits=1):
                result=morphogenetic_search(X,y,config=cfg)
                p=result.model.predict(Xt)
            rows.append(dict(task=dataset,seed=seed,model=name,
                 rmse=float(np.sqrt(np.mean((p-yt)**2))),
                 wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
                 nodes=len(result.selected_spec.ancestors(result.selected_spec.output).nodes),
                 evaluations=result.evaluated))
            result.save(out/'traces'/f'{dataset}_{seed}_{name}.json')
        pd.DataFrame(rows).to_csv(out/'raw.csv',index=False)
        print('real',dataset,seed,'completed',flush=True)
    d=pd.DataFrame(rows);base=d[d.model=='XGBoost_tuned4'][['task','seed','rmse']].rename(columns={'rmse':'reference'})
    a=d.merge(base,on=['task','seed']);a['ratio']=a.rmse/a.reference
    s=a.groupby(['task','model'],as_index=False).agg(n=('ratio','size'),
       geom_relative=('ratio',lambda z:float(np.exp(np.mean(np.log(z))))),
       median_wall=('wall_seconds','median'),median_cpu=('cpu_seconds','median'))
    s.to_csv(out/'summary.csv',index=False)
    (out/'protocol.json').write_text(json.dumps({'datasets':['sklearn diabetes','statsmodels engel'],
       'seeds':list(seeds),'split_test_fraction':.25,'preprocessing':'train-only StandardScaler',
       'warning':'Only two datasets, repeated splits not independent datasets; no CPU parity'},indent=2))
    return s

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='results/v24_real')
    ap.add_argument('--seeds',type=int,nargs='+',default=[5,13,23])
    a=ap.parse_args();print(run(a.out,tuple(a.seeds)).to_string(index=False))
