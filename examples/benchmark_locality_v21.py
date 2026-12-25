"""Paired controlled evaluation of local graph mutations.

Tasks and external test data are generated independently of search; no test
labels enter morphogenetic_search. All policy arms have identical candidate
counts and catalog, but CPU seconds are *measured*, not forcibly equalized.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from evoformer import MorphogenesisConfig, GrowthConfig, morphogenetic_search
from examples.benchmark_v2 import make_problem, _tuned_xgb


def run(output='results/v21',seeds=(3,11,19,27),max_evaluations=8):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    (output/'traces').mkdir(exist_ok=True)
    cases=('linear','piecewise','interactions','smooth','shift')
    policies=(('guided_original','guided',False),
              ('guided_local','guided',True),
              ('random_local','random',True),
              ('terrain','terrain',False))
    rows=[]
    for task in cases:
        for seed in seeds:
            X,y,Xt,yt=make_problem(task,seed)
            xgb_rmse,xgb_seconds=_tuned_xgb(X,y,Xt,yt,seed)
            rows.append({'task':task,'seed':seed,'model':'XGBoost_tuned4',
                         'rmse':xgb_rmse,'seconds':xgb_seconds,'evaluations':5,
                         'nodes':1,'local_actions_trained':0,'archive_size':0,'oof_cache_hits':0})
            for label,arm,local in policies:
                growth=GrowthConfig(rounds=4,proposals_per_round=4,
                                    max_evaluations=max_evaluations,max_nodes=7,
                                    max_estimated_fits=65,n_folds=2,
                                    max_search_seconds=25,random_state=seed,
                                    bases=('ridge','tree','extra_tree'))
                cfg=MorphogenesisConfig(growth=growth,arm=arm,cache=True,
                       base_seed_pool=('ridge','tree','extra_tree'),
                       local_search=local,local_probability=.45,
                       min_functional_distance=.025)
                start=time.perf_counter()
                with threadpool_limits(limits=1):
                    out=morphogenetic_search(X,y,config=cfg)
                    pred=out.model.predict(Xt)
                seconds=time.perf_counter()-start
                local_success=sum(r['status']=='ok' and
                                  r.get('action') in ('splice_residual','parallel_graft')
                                  for r in out.history)
                rows.append({'task':task,'seed':seed,'model':label,
                             'rmse':float(np.sqrt(np.mean((pred-yt)**2))),
                             'seconds':seconds,'evaluations':out.evaluated,
                             'nodes':len(out.selected_spec.nodes),
                             'local_actions_trained':local_success,
                             'archive_size':len(out.archive.items),
                             'oof_cache_hits':out.cache_stats['oof']['hits']})
                out.save(output/'traces'/f'{task}_{seed}_{label}.json')
            pd.DataFrame(rows).to_csv(output/'raw.csv',index=False)
            print(f'{task} seed {seed}: complete',flush=True)
    data=pd.DataFrame(rows)
    ref=data[data.model=='XGBoost_tuned4'][['task','seed','rmse']].rename(columns={'rmse':'xgb'})
    data=data.merge(ref,on=['task','seed'])
    data['rel_rmse']=data.rmse/data.xgb
    summary=data.groupby('model',as_index=False).agg(
        n=('rel_rmse','size'),
        geo_relative_rmse=('rel_rmse',lambda v:float(np.exp(np.log(v).mean()))),
        median_seconds=('seconds','median'),
        median_nodes=('nodes','median'),
        total_local_training=('local_actions_trained','sum'),
        oof_cache_hits=('oof_cache_hits','sum'))
    summary.to_csv(output/'summary.csv',index=False)
    manifest={'tasks':list(cases),'seeds':list(seeds),
              'n_train':195,'n_test':280,
              'max_evaluations':max_evaluations,
              'policies':[p[0] for p in policies],
              'protocol':'External-test labels never passed into Evoformer search',
              'caveats':['Different arms are limited by full fit count, not CPU seconds',
                         'Synthetic IID regression, external shift test is diagnostic',
                         'Same adaptive validation split reused internally',
                         'Local actions may be proposed but rejected by fit budget',
                         'No causal advantage claimed for guided node scores']}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
    print(summary.to_string(index=False,float_format=lambda v:f'{v:.4f}'))
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='results/v21')
    parser.add_argument('--seeds',nargs='+',type=int,default=[3,11,19,27])
    parser.add_argument('--evaluations',type=int,default=8)
    args=parser.parse_args()
    run(args.out,tuple(args.seeds),args.evaluations)
