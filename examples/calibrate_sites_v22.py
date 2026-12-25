"""Independent diagnostic-ranking calibration vs measured validation contribution.

For every training-only dataset, probe the same pre-registered candidate patch
at each scalar node. Rank nodes by diagnostic scores from a disjoint partition;
measure actual post-refit validation improvement separately. No test rows.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ConstantInputWarning
import warnings
from evoformer import GraphNode,GraphSpec,GraphModel, GrowthConfig
from evoformer.growth import _split
from evoformer.local_growth import insert_local_residual,node_error_diagnostics,scalar_nodes
from evoformer.marginal_diagnostics import conditional_marginal_sites
from evoformer.runtime import derive_seed
from examples.benchmark_v2 import make_problem
from threadpoolctl import threadpool_limits


def seed_graph():
    return GraphSpec((GraphNode('ridge','base',kind='ridge',params={'alpha':1.}),
                      GraphNode('tree','base',kind='tree',params={'max_depth':3,'min_samples_leaf':5}),
                      GraphNode('mix','mean',parents=('ridge','tree'))),'mix')


def run(out, seeds=(3,11,19),tasks=('linear','piecewise','interactions','smooth','shift')):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for task in tasks:
        for seed in seeds:
            X,y,_,_=make_problem(task,seed)
            g=GrowthConfig(random_state=seed,n_folds=2)
            core,diagnostic,validation,work=_split(X,y,g)
            spec=seed_graph()
            with threadpool_limits(limits=1):
                probe=GraphModel(spec,random_state=derive_seed(seed,'v22-probe'),n_folds=2).fit(X[core],y[core])
                diag_values=probe.predict_nodes(X[diagnostic])
                diag_baseline_rmse=float(np.sqrt(np.mean((probe.predict(X[diagnostic])-y[diagnostic])**2)))
                old=node_error_diagnostics(diag_values,y[diagnostic],output_id=spec.output)
                new=conditional_marginal_sites(diag_values,y[diagnostic],output_id=spec.output,
                                               random_state=derive_seed(seed,'v22-sites'))
                champion=GraphModel(spec,random_state=derive_seed(seed,'v22-eval'),n_folds=2).fit(X[work],y[work])
                base_rmse=float(np.sqrt(np.mean((champion.predict(X[validation])-y[validation])**2)))
                for node in scalar_nodes(spec):
                    changed=insert_local_residual(spec,node,'tree',{'max_depth':3,'min_samples_leaf':5})
                    t=time.perf_counter()
                    pilot=GraphModel(changed,random_state=derive_seed(seed,'v22-probe'),n_folds=2).fit(X[core],y[core])
                    pilot_rmse=float(np.sqrt(np.mean((pilot.predict(X[diagnostic])-y[diagnostic])**2)))
                    candidate=GraphModel(changed,random_state=derive_seed(seed,'v22-eval'),n_folds=2).fit(X[work],y[work])
                    rmse=float(np.sqrt(np.mean((candidate.predict(X[validation])-y[validation])**2)))
                    rows.append({'task':task,'seed':seed,'node':node,'baseline_rmse':base_rmse,
                                 'pilot_gain':diag_baseline_rmse-pilot_rmse,
                                 'patch_rmse':rmse,'gain_rmse':base_rmse-rmse,
                                 'correlation_score':old[node],'conditional_score':new[node],
                                 'patch_fit_seconds':time.perf_counter()-t})
            pd.DataFrame(rows).to_csv(out/'patch_scores.csv',index=False)
            print(f'{task} seed={seed} calibrated',flush=True)
    df=pd.DataFrame(rows)
    comparisons=[]
    for (task,seed),group in df.groupby(['task','seed']):
        corr_node=group.loc[group.correlation_score.idxmax()]
        cond_node=group.loc[group.conditional_score.idxmax()]
        best=group.loc[group.gain_rmse.idxmax()]
        pilot_node=group.loc[group.pilot_gain.idxmax()]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',ConstantInputWarning)
            corr_spearman=spearmanr(group.correlation_score,group.gain_rmse).statistic
            cond_spearman=spearmanr(group.conditional_score,group.gain_rmse).statistic
            pilot_spearman=spearmanr(group.pilot_gain,group.gain_rmse).statistic
        comparisons.append({'task':task,'seed':seed,
           'best_patch_gain':float(best.gain_rmse),
           'corr_patch_gain':float(corr_node.gain_rmse),
           'cond_patch_gain':float(cond_node.gain_rmse),
           'corr_regret':float(best.gain_rmse-corr_node.gain_rmse),
           'cond_regret':float(best.gain_rmse-cond_node.gain_rmse),
           'pilot_regret':float(best.gain_rmse-pilot_node.gain_rmse),
           'pilot_patch_gain':float(pilot_node.gain_rmse),
           'corr_site':str(corr_node.node),'cond_site':str(cond_node.node),'pilot_site':str(pilot_node.node),'best_site':str(best.node),
           'corr_spearman':float(corr_spearman),
           'cond_spearman':float(cond_spearman),
           'pilot_spearman':float(pilot_spearman)})
    pd.DataFrame(comparisons).to_csv(out/'site_comparison.csv',index=False)
    aggregate={'n_tasks':len(comparisons),
               'mean_corr_regret':float(np.mean([r['corr_regret'] for r in comparisons])),
               'mean_cond_regret':float(np.mean([r['cond_regret'] for r in comparisons])),
               'mean_pilot_regret':float(np.mean([r['pilot_regret'] for r in comparisons])),
               'median_corr_regret':float(np.median([r['corr_regret'] for r in comparisons])),
               'median_cond_regret':float(np.median([r['cond_regret'] for r in comparisons])),
               'median_pilot_regret':float(np.median([r['pilot_regret'] for r in comparisons])),
               'site_agreement':float(np.mean([r['corr_site']==r['cond_site'] for r in comparisons])),
               'note':'Validation improvement following full graph refit is used ONLY for offline diagnostic calibration, not for fitting the site probes. Test rows never used.'}
    (out/'summary.json').write_text(json.dumps(aggregate,indent=2),encoding='utf8')
    print(json.dumps(aggregate,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='results/v22/site_calibration')
    ap.add_argument('--seeds',nargs='+',type=int,default=[3,11,19]);args=ap.parse_args()
    run(args.out,tuple(args.seeds))
