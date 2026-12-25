"""v2.4 comparison on entirely external tests, using fixed previously defined splits.

Policies: historical contextual override, simple guided, true retraining
stability penalty, random growth. Baselines: Ridge and 4-way tuned XGB.
Candidate caps are equal; total CPU is NOT equal; measured CPU is reported.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.linear_model import Ridge
from evoformer import GrowthConfig,MorphogenesisConfig,morphogenetic_search
from examples.benchmark_v2 import make_problem,_tuned_xgb

TASKS=('linear','piecewise','interactions','smooth','shift')
POLICIES={
  'guided_legacy':dict(arm='guided', contextual_override_probability=.30),
  'guided_simple':dict(arm='guided', contextual_override_probability=0),
  'guided_stability':dict(arm='guided', contextual_override_probability=0,
                          stability_repeats=1, stability_weight=.20),
  'random_growth':dict(arm='random',contextual_override_probability=0),
}

def run(out='results/v24',seeds=(7,17,31,43),evals=7):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    traces=out/'traces';traces.mkdir(exist_ok=True)
    rows=[]
    for task in TASKS:
      for seed in seeds:
        X,y,Xt,yt=make_problem(task,seed)
        xgb_rmse,xgb_wall=_tuned_xgb(X,y,Xt,yt,seed)
        rows.append(dict(task=task,seed=seed,model='XGBoost_tuned4',rmse=xgb_rmse,
                         seconds=xgb_wall,cpu_seconds=None,evaluations=5,nodes=1,
                         stability=None,stability_trials=0))
        start=time.perf_counter();cpustart=time.process_time()
        with threadpool_limits(limits=1):
            m=Ridge(alpha=1).fit(X,y)
            rmse=float(np.sqrt(np.mean((m.predict(Xt)-yt)**2)))
        rows.append(dict(task=task,seed=seed,model='Ridge',rmse=rmse,
                         seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpustart,
                         evaluations=1,nodes=1,stability=None,stability_trials=0))
        for name,kwargs in POLICIES.items():
            growth=GrowthConfig(rounds=3,proposals_per_round=4,max_evaluations=evals,
                max_nodes=6,max_estimated_fits=30,n_folds=2,
                max_search_seconds=18,random_state=seed,
                bases=('ridge','tree','extra_tree','hist_boost'))
            config=MorphogenesisConfig(growth=growth,cache=True,diversity=True,
                local_search=False,base_seed_pool=('ridge','tree','extra_tree'),**kwargs)
            t=time.perf_counter();c=time.process_time()
            with warnings.catch_warnings(),threadpool_limits(limits=1):
                warnings.simplefilter('ignore',UserWarning)
                outcome=morphogenetic_search(X,y,config=config)
                pred=outcome.model.predict(Xt)
            rows.append(dict(task=task,seed=seed,model=name,
                rmse=float(np.sqrt(np.mean((pred-yt)**2))),
                seconds=time.perf_counter()-t,cpu_seconds=time.process_time()-c,
                evaluations=outcome.evaluated,
                nodes=len(outcome.selected_spec.ancestors(outcome.selected_spec.output).nodes),
                stability=next((c.retrain_stability for c in outcome.archive.items if c.hash==outcome.selected_spec.fingerprint()),None),
                stability_trials=sum(h.get('stability_repeats',0) for h in outcome.history if h.get('status')=='ok')))
            outcome.save(traces/f'{task}_{seed}_{name}.json')
        pd.DataFrame(rows).to_csv(out/'raw.csv',index=False)
        print('completed',task,seed,flush=True)
    d=pd.DataFrame(rows)
    ref=d[d.model=='XGBoost_tuned4'][['task','seed','rmse']].rename(columns={'rmse':'ref'})
    d=d.merge(ref,on=['task','seed']);d['relative']=d.rmse/d.ref
    s=d.groupby('model').agg(n=('relative','size'),
         geo_relative=('relative',lambda x:float(np.exp(np.log(x).mean()))),
         median_wall=('seconds','median'),median_cpu=('cpu_seconds','median'),
         total_stability_retrains=('stability_trials','sum'),
         mean_nodes=('nodes','mean')).reset_index()
    s.to_csv(out/'summary.csv',index=False)
    (out/'protocol.json').write_text(json.dumps(dict(tasks=TASKS,seeds=seeds,evals=evals,
         policies=POLICIES,n_train=195,n_test=280,
         test_used_for_training=False,
         caveats=['One repeated internal selection holdout','Same full-evaluation count not equal CPU',
           'Stability penalty increases full model refits, not compute matched',
           'Five synthetic generating families; seeds are repeated measures',
           'XGBoost tuned among four fixed candidates only']),indent=2))
    return s

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='results/v24');ap.add_argument('--seeds',type=int,nargs='+',default=[7,17,31,43]);ap.add_argument('--evals',type=int,default=7)
    args=ap.parse_args();print(run(args.out,tuple(args.seeds),args.evals).to_string(index=False))
