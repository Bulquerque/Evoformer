"""Registered v2.3 ablation: site fallback, topology gate, online intervention credit.

Test labels never reach the search function. Data, seed, initial layout,
candidate cap and base families are paired. CPU is *measured*, not equalized.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.linear_model import Ridge
from evoformer import GraphNode,GraphSpec,GrowthConfig,MorphogenesisConfig,morphogenetic_search
from examples.benchmark_v2 import make_problem,_tuned_xgb

TASKS=('linear','piecewise','interactions','smooth','shift')
POLICIES=(
 ('global',False,'correlation','always','uniform','guided'),
 ('corr_legacy',True,'correlation','always','legacy_first','guided'),
 ('corr_uniform',True,'correlation','always','uniform','guided'),
 ('topology_corr',True,'correlation','branch_aware','uniform','guided'),
 ('topology_credit',True,'credit','branch_aware','uniform','guided'),
 ('topology_random_site',True,'random','branch_aware','uniform','guided'),
 ('random_growth',True,'random','branch_aware','uniform','random'),
)

def starter(layout):
    if layout=='single':return GraphSpec((GraphNode('root0','base',kind='ridge',params={'alpha':1.}),),'root0')
    if layout=='branched':return GraphSpec((GraphNode('ridge','base',kind='ridge',params={'alpha':1.}),
                                          GraphNode('tree','base',kind='tree',params={'max_depth':3,'min_samples_leaf':5}),
                                          GraphNode('mix','mean',parents=('ridge','tree'))),'mix')
    raise ValueError(layout)


def run(output, seeds=(3,11,19,27), layouts=('single','branched'), evals=8):
    out=Path(output);out.mkdir(exist_ok=True,parents=True)
    traces=out/'traces';traces.mkdir(exist_ok=True)
    saved=(pd.read_csv(out/'raw.csv').to_dict('records') if (out/'raw.csv').exists() else [])
    seen={(r['task'],int(r['seed']),r['layout'],r['model']) for r in saved}
    for task in TASKS:
      for seed in seeds:
        X,y,Xt,yt=make_problem(task,seed)
        for layout in layouts:
          initial=starter(layout)
          def write(model,rmse,seconds,cpu,evaluations,nodes,**extras):
            key=(task,int(seed),layout,model)
            if key in seen:return
            row={'task':task,'seed':seed,'layout':layout,'model':model,
                 'rmse':float(rmse),'seconds':float(seconds),'cpu_seconds':float(cpu),
                 'evaluations':int(evaluations),'nodes':int(nodes),**extras}
            saved.append(row);seen.add(key)
            pd.DataFrame(saved).to_csv(out/'raw.csv',index=False)
          if (task,seed,layout,'XGBoost_tuned4') not in seen:
            t=time.perf_counter();c=time.process_time()
            rmse,_=_tuned_xgb(X,y,Xt,yt,seed)
            write('XGBoost_tuned4',rmse,time.perf_counter()-t,time.process_time()-c,5,1)
          if (task,seed,layout,'Ridge') not in seen:
            m=Ridge(alpha=1.)
            t=time.perf_counter();c=time.process_time()
            with threadpool_limits(limits=1):m.fit(X,y);pred=m.predict(Xt)
            write('Ridge',np.sqrt(np.mean((pred-yt)**2)),time.perf_counter()-t,time.process_time()-c,1,1)
          for name,local,site,trigger,fallback,arm in POLICIES:
            if (task,seed,layout,name) in seen:continue
            growth=GrowthConfig(rounds=4,proposals_per_round=4,max_evaluations=evals,
                max_nodes=8,max_estimated_fits=65,n_folds=2,
                max_search_seconds=20,random_state=seed,bases=('ridge','tree','extra_tree'))
            cfg=MorphogenesisConfig(growth=growth,arm=arm,cache=True,diversity=False,
                base_seed_pool=('ridge','tree','extra_tree'),
                local_search=local,local_site_strategy=site,local_trigger=trigger,
                empty_site_fallback=fallback,local_probability=.70,
                local_exploration=.15,selection_gate='none')
            t=time.perf_counter();c=time.process_time()
            with threadpool_limits(limits=1):
                r=morphogenetic_search(X,y,initial=initial,config=cfg)
                pred=r.model.predict(Xt)
            total=time.perf_counter()-t;cpu=time.process_time()-c
            r.save(traces/f'{task}_{seed}_{layout}_{name}.json')
            trained=[q for q in r.history if q.get('status')=='ok']
            write(name,np.sqrt(np.mean((pred-yt)**2)),total,cpu,r.evaluated,len(r.selected_spec.nodes),
                  local_actions=sum(q['action'] in ('splice_residual','parallel_graft') for q in trained),
                  accepted=sum(q.get('winner_accepted',False) and q.get('round',0)>0 for q in trained),
                  credit_updates=r.credit_stats['updates'],
                  oof_hits=r.cache_stats['oof']['hits'])
          print('COMPLETED',task,seed,layout,flush=True)
    d=pd.DataFrame(saved)
    ref=d[d.model=='XGBoost_tuned4'][['task','seed','layout','rmse']].rename(columns={'rmse':'reference'})
    z=d.merge(ref,on=['task','seed','layout'])
    z['relative_rmse']=z.rmse/z.reference
    summary=z.groupby(['layout','model'],as_index=False).agg(
        n=('rmse','size'),geo_relative=('relative_rmse',lambda a:float(np.exp(np.log(a).mean()))),
        median_cpu=('cpu_seconds','median'),median_wall=('seconds','median'),
        avg_nodes=('nodes','mean'),mean_evals=('evaluations','mean'))
    summary.to_csv(out/'summary.csv',index=False)
    (out/'manifest.json').write_text(json.dumps({'type':'evoformer-v23-ablation','tasks':TASKS,
      'seeds':list(seeds),'layouts':list(layouts),'max_full_evals':evals,
      'policies':POLICIES,'n_train':195,'n_test':280,
      'caveat':'Same number of full evaluations, not matched total CPU. External test is not used by search.'},indent=2))
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='results/v23/benchmark')
    ap.add_argument('--seeds',type=int,nargs='+',default=[3,11,19,27])
    ap.add_argument('--layouts',nargs='+',default=['single','branched'])
    ap.add_argument('--evals',type=int,default=8)
    args=ap.parse_args()
    print(run(args.out,tuple(args.seeds),tuple(args.layouts),args.evals).to_string(index=False))
