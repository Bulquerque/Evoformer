"""Does the formerly implicit first-node fallback affect archive-origin mutations?"""
from pathlib import Path
import json, time
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from evoformer import GrowthConfig,MorphogenesisConfig,morphogenetic_search
from examples.benchmark_v23 import starter
from examples.benchmark_v2 import make_problem

out=Path('results/v23/archive_parent');out.mkdir(exist_ok=True,parents=True)
records=[]
for task in ('piecewise','interactions'):
 for seed in (3,11,19):
  X,y,Xt,yt=make_problem(task,seed)
  for layout in ('single','branched'):
   for fallback in ('legacy_first','uniform'):
    g=GrowthConfig(rounds=4,proposals_per_round=4,max_evaluations=9,max_nodes=8,
      max_estimated_fits=65,n_folds=2,random_state=seed,
      max_search_seconds=20,bases=('ridge','tree','extra_tree'))
    cfg=MorphogenesisConfig(growth=g,arm='guided',diversity=True,cache=True,
      local_search=True,local_site_strategy='correlation',local_probability=.7,
      local_exploration=.15,empty_site_fallback=fallback)
    tic=time.process_time()
    with threadpool_limits(limits=1):
     r=morphogenetic_search(X,y,initial=starter(layout),config=cfg)
     pred=r.model.predict(Xt)
    records.append({'task':task,'seed':seed,'layout':layout,'fallback':fallback,
     'rmse':float(np.sqrt(np.mean((pred-yt)**2))),
     'cpu_seconds':time.process_time()-tic,'selected_nodes':len(r.selected_spec.nodes),
     'local_sites':[z['target_node'] for z in r.history if z.get('status')=='ok' and z.get('target_node')],
     'local_actions':sum(z.get('status')=='ok' and z.get('target_node') is not None for z in r.history)})
   print(task,seed,layout,'done',flush=True)
rows=pd.DataFrame(records)
rows['local_sites']=rows.local_sites.map(json.dumps)
rows.to_csv(out/'raw.csv',index=False)
pivot=rows.pivot(index=['task','seed','layout'],columns='fallback',values='rmse')
print('n',len(pivot),'changed_rmse',sum(~np.isclose(pivot.legacy_first,pivot.uniform)),
      'geo_uniform_to_legacy',float(np.exp(np.log(pivot.uniform/pivot.legacy_first).mean())))
