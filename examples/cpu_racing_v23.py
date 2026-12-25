"""Same soft SEARCH CPU cap: four methods on paired synthetic tasks.

This is closer to compute parity than a candidate-count cap, but not exact:
non-preemptible individual fits can overshoot and final refit is outside cap.
"""
from __future__ import annotations
from pathlib import Path
import json, time
import pandas as pd, numpy as np
from threadpoolctl import threadpool_limits
from evoformer import GrowthConfig,MorphogenesisConfig,morphogenetic_search
from examples.benchmark_v23 import starter,TASKS
from examples.benchmark_v2 import make_problem,_tuned_xgb

BUDGET=.15
POLICIES=[('global',False,'correlation','guided'),
          ('topology_corr',True,'correlation','guided'),
          ('topology_credit',True,'credit','guided'),
          ('random_growth',True,'random','random')]

out=Path('results/v23/cpu_racing_guarded');out.mkdir(exist_ok=True,parents=True)
rows=[]
for task in TASKS:
 for seed in (7,13,23): # held-out seeds vs initial 3,11,19,27
  X,y,Xt,yt=make_problem(task,seed)
  for layout in ('single','branched'):
   reference,_=_tuned_xgb(X,y,Xt,yt,seed)
   for model,local,site,arm in POLICIES:
    g=GrowthConfig(rounds=5,proposals_per_round=4,max_evaluations=10,
        max_nodes=5,max_estimated_fits=20,n_folds=2,max_search_seconds=10,
        random_state=seed,bases=('ridge','tree','extra_tree'))
    c=MorphogenesisConfig(growth=g,arm=arm,cache=True,diversity=False,
        local_search=local,local_site_strategy=site,local_trigger='branch_aware',
        max_search_cpu_seconds=BUDGET,local_probability=.7,local_exploration=.15)
    tic=time.process_time()
    with threadpool_limits(limits=1):
      res=morphogenetic_search(X,y,initial=starter(layout),config=c)
      pred=res.model.predict(Xt)
    cpu=time.process_time()-tic
    rows.append({'task':task,'seed':seed,'layout':layout,'model':model,
       'rmse':float(np.sqrt(np.mean((pred-yt)**2))),
       'relative_rmse':float(np.sqrt(np.mean((pred-yt)**2)))/reference,
       'total_cpu_s':cpu,'search_cpu_s':res.search_cpu_seconds,
       'final_refit_s':res.refit_seconds,'evaluations':res.evaluated,
       'stop':res.stopped_reason,'nodes':len(res.selected_spec.nodes)})
   pd.DataFrame(rows).to_csv(out/'raw.csv',index=False)
   print('CPU RACING COMPLETED',task,seed,layout,flush=True)
df=pd.DataFrame(rows)
summary=df.groupby(['layout','model'],as_index=False).agg(n=('rmse','size'),
 geo_rel=('relative_rmse',lambda z:float(np.exp(np.log(z).mean()))),
 median_cpu=('total_cpu_s','median'),median_search_cpu=('search_cpu_s','median'),
 mean_evals=('evaluations','mean'),mean_nodes=('nodes','mean'))
summary.to_csv(out/'summary.csv',index=False)
(out/'manifest.json').write_text(json.dumps({'search_cpu_budget_s':BUDGET,
 'tasks':TASKS,'seeds':[7,13,23],'layouts':['single','branched'],'max_full_evals':10,
 'limitations':['CPU cap is soft and checked between fits','Final refit outside search CPU cap',
 'External test labels not used by search','Only 5 generator families, 3 repetitions']},indent=2))
print(summary.to_string(index=False))
