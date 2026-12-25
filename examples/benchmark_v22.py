"""Preregistered exploratory external-test study of site selection and risk gates.

7 mutation policies share the exact same starter DAG, tasks, development rows,
validator, grammar and 8 full candidate-evaluation cap. Total CPU is measured,
NOT matched; the cheap diagnostic is included in total wall/CPU time.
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
from sklearn.ensemble import ExtraTreesRegressor

from evoformer import (GraphNode,GraphSpec,GrowthConfig,MorphogenesisConfig,
                     morphogenetic_search)
from examples.benchmark_v2 import make_problem,_tuned_xgb

POLICIES = (
 ('global','guided',False,'correlation','none'),
 ('local_corr','guided',True,'correlation','none'),
 ('local_conditional','guided',True,'conditional','none'),
 ('local_random_site','guided',True,'random','none'),
 ('local_corr_gate','guided',True,'correlation','paired_se'),
 ('local_conditional_gate','guided',True,'conditional','paired_se'),
 ('random_local','random',True,'random','none'),
)
TASKS=('linear','piecewise','interactions','smooth','shift')


def starter(layout):
    if layout=='single':
        return GraphSpec((GraphNode('root0','base',kind='ridge',params={'alpha':1.}),),'root0')
    if layout=='branched':
        return GraphSpec((GraphNode('ridge','base',kind='ridge',params={'alpha':1.}),
                          GraphNode('tree','base',kind='tree',params={'max_depth':3,'min_samples_leaf':5}),
                          GraphNode('mix','mean',parents=('ridge','tree'))),'mix')
    raise ValueError('Unknown layout')


def run(out, seeds=(3,11,19,27),layouts=('branched',),evals=8):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    traces=out/'traces';traces.mkdir(exist_ok=True)
    saved=(pd.read_csv(out/'raw.csv').to_dict('records') if (out/'raw.csv').exists() else [])
    ids={(str(r['task']),int(r['seed']),str(r['layout']),str(r['model'])) for r in saved}
    for task in TASKS:
        for seed in seeds:
            X,y,Xt,yt=make_problem(task,seed)
            for layout in layouts:
                initial=starter(layout)
                def write_row(row):
                    key=(task,seed,layout,row['model'])
                    if key in ids:return
                    row.update({'task':task,'seed':seed,'layout':layout})
                    saved.append(row);ids.add(key)
                    pd.DataFrame(saved).to_csv(out/'raw.csv',index=False)
                if (task,seed,layout,'XGBoost_tuned4') not in ids:
                    rmse,seconds=_tuned_xgb(X,y,Xt,yt,seed)
                    write_row({'model':'XGBoost_tuned4','rmse':rmse,'seconds':seconds,
                               'cpu_seconds':seconds,'evaluations':5,'nodes':1,
                               'accepted_mutations':0,'local_actions_trained':0,'oof_hits':0})
                for name,model in [('Ridge',Ridge(alpha=1.)),
                     ('ExtraTrees',ExtraTreesRegressor(n_estimators=80,max_depth=8,
                               min_samples_leaf=2,random_state=seed,n_jobs=1))]:
                    if (task,seed,layout,name) in ids:continue
                    tic=time.perf_counter()
                    with threadpool_limits(limits=1):
                        model.fit(X,y);pred=model.predict(Xt)
                    seconds=time.perf_counter()-tic
                    write_row({'model':name,'rmse':float(np.sqrt(np.mean((pred-yt)**2))),
                               'seconds':seconds,'cpu_seconds':seconds,'evaluations':1,
                               'nodes':1,'accepted_mutations':0,'local_actions_trained':0,'oof_hits':0})
                for name,arm,local,site,gate in POLICIES:
                    if (task,seed,layout,name) in ids:continue
                    growth=GrowthConfig(rounds=4,proposals_per_round=4,max_evaluations=evals,
                        max_nodes=8,max_estimated_fits=65,n_folds=2,
                        max_search_seconds=20,random_state=seed,
                        bases=('ridge','tree','extra_tree'))
                    cfg=MorphogenesisConfig(growth=growth,arm=arm,cache=True,
                        diversity=False,base_seed_pool=('ridge','tree','extra_tree'),
                        local_search=local,local_site_strategy=site,
                        selection_gate=gate,gate_strength=.75,
                        local_probability=.70,local_exploration=.15)
                    tic=time.perf_counter();cpu=time.process_time()
                    with threadpool_limits(limits=1):
                        outcome=morphogenetic_search(X,y,config=cfg,initial=initial)
                        pred=outcome.model.predict(Xt)
                    elapsed=time.perf_counter()-tic;cpu_used=time.process_time()-cpu
                    rows=[r for r in outcome.history if r.get('status')=='ok']
                    local_trained=sum(r['action'] in ('splice_residual','parallel_graft') for r in rows)
                    accepted_mut=sum(r.get('winner_accepted',False) and r.get('round',0)>0 for r in rows)
                    outcome.save(traces/f'{task}_{seed}_{layout}_{name}.json')
                    write_row({'model':name,'rmse':float(np.sqrt(np.mean((pred-yt)**2))),
                               'seconds':elapsed,'cpu_seconds':cpu_used,
                               'evaluations':outcome.evaluated,'nodes':len(outcome.selected_spec.nodes),
                               'accepted_mutations':accepted_mut,
                               'local_actions_trained':local_trained,
                               'oof_hits':outcome.cache_stats['oof']['hits']})
                print(task,seed,layout,'completed',flush=True)
    d=pd.DataFrame(saved)
    r=d[d.model=='XGBoost_tuned4'][['task','seed','layout','rmse']].rename(columns={'rmse':'ref_rmse'})
    d=d.merge(r,on=['task','seed','layout'])
    d['relative_rmse']=d.rmse/d.ref_rmse
    summary=d.groupby(['layout','model'],as_index=False).agg(
        n=('relative_rmse','size'),
        relative_rmse=('relative_rmse',lambda x:float(np.exp(np.mean(np.log(x))))),
        median_seconds=('seconds','median'),median_cpu_seconds=('cpu_seconds','median'),
        mean_nodes=('nodes','mean'),total_local_actions=('local_actions_trained','sum'),
        total_accepted_mutations=('accepted_mutations','sum'))
    summary.to_csv(out/'summary.csv',index=False)
    manifest={'tasks':TASKS,'seeds':list(seeds),'layouts':list(layouts),
       'n_train':195,'n_test':280,'full_candidate_cap':evals,
       'policies':POLICIES,'code':'examples/benchmark_v22.py',
       'data':'examples/benchmark_v2.py:make_problem',
       'warning':'Synthetic exploratory analysis. Only candidate count (not CPU) matched. Repeated validation reused adaptively. Screening adds CPU. Test labels never enter search.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print(summary.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    return d

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='results/v22/benchmark')
    ap.add_argument('--seeds',type=int,nargs='+',default=[3,11,19,27])
    ap.add_argument('--layouts',nargs='+',default=['branched'])
    ap.add_argument('--evals',type=int,default=8)
    args=ap.parse_args();run(args.out,tuple(args.seeds),tuple(args.layouts),args.evals)
