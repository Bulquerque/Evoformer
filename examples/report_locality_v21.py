"""Post-hoc report for independently held-out benchmark outcomes.

Does not fit models and never affects architecture search.
"""
from __future__ import annotations
from collections import Counter
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def run(folder):
    folder=Path(folder)
    data=pd.read_csv(folder/'raw.csv')
    modes=['guided_original','guided_local','random_local','terrain','XGBoost_tuned4']
    groups=data.groupby(['task','seed'])
    if data.duplicated(['task','seed','model']).any() or any(set(g.model)!=set(modes) for _,g in groups):
        raise ValueError('Missing or duplicated test results')
    if not np.isfinite(data[['rmse','seconds']]).all().all():
        raise ValueError('Invalid numerical results')
    wide=data.pivot(index=['task','seed'],columns='model',values='rmse').sort_index()
    times=data.pivot(index=['task','seed'],columns='model',values='seconds').sort_index()
    ratio=wide.div(wide['XGBoost_tuned4'],axis=0)
    geo=lambda z:float(np.exp(np.mean(np.log(z))))
    by_task=ratio.groupby(level='task').agg(geo).reindex(columns=modes)
    overall={mode:geo(ratio[mode]) for mode in modes}
    nonlin=ratio.loc[ratio.index.get_level_values('task').isin(['interactions','piecewise','smooth'])]

    rng=np.random.default_rng(20261105)
    def paired_block_bootstrap(a,b):
        logdiff=np.log(wide[a]/wide[b]).groupby(level='task').mean().values
        samples=rng.integers(0,len(logdiff),size=(12000,len(logdiff)))
        distribution=np.exp(logdiff[samples].mean(axis=1))
        return {'ratio':float(np.exp(logdiff.mean())),
                'ci95':[float(np.quantile(distribution,.025)),float(np.quantile(distribution,.975))]}

    stats={}
    for method in ['guided_local','random_local']:
        records=[]
        for file in (folder/'traces').glob('*_'+method+'.json'):
            trace=json.loads(file.read_text())
            records.extend([h for h in trace['history']
                            if h['status']=='ok' and h.get('action') in ('splice_residual','parallel_graft')])
        stats[method]={
            'local_trained':len(records),
            'actions':dict(Counter(x['action'] for x in records)),
            'targets':dict(Counter(x['target_node'] for x in records)),
            'archive_accepted':sum(bool(x.get('archive_accepted')) for x in records),
            'positive_parent_gain':sum(float(x.get('marginal_gain') or 0)>0 for x in records),
        }

    report={'status':'completed external-test exploratory benchmark',
            'scenarios':int(len(wide)), 'outer_results':int(len(data)),
            'relative_to_xgboost':overall,
            'nonlinear_relative_to_xgboost':{k:geo(nonlin[k]) for k in modes},
            'by_task_relative':by_task.to_dict('index'),
            'median_seconds':{key:float(times[key].median()) for key in modes},
            'winner_counts':wide.idxmin(axis=1).value_counts().to_dict(),
            'guided_local_to_original':paired_block_bootstrap('guided_local','guided_original'),
            'guided_local_to_random_local':paired_block_bootstrap('guided_local','random_local'),
            'local_mutations':stats,
            'caveats':[
                'Only five synthetic generating mechanisms and four seeds each',
                'Bootstrap resamples task families, not seeds as independent datasets',
                'Equal number of full model evaluations, NOT equal CPU-seconds',
                'Diagnostic site ranking is a heuristic and did not improve pooled RMSE',
                'XGBoost searched only four hyperparameter configurations',
                'External test labels never entered candidate selection',
                'Repeated internal validation queries can overfit search',
                'Group/temporal semantics not covered by this search API'
            ]}
    (folder/'analysis.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))

    fig,ax=plt.subplots(figsize=(10,5))
    by_task.plot.bar(ax=ax,rot=0)
    ax.set_title('Evoformer v2.1: erro externo por família sintética')
    ax.set_ylabel('RMSE geométrico relativo ao XGBoost ajustado (↓)')
    ax.axhline(1,color='gray',ls='--',lw=1)
    fig.tight_layout();fig.savefig(folder/'relative_rmse_by_task.png',dpi=170);plt.close(fig)

    fig,ax=plt.subplots(figsize=(9,5))
    for m in modes:
        ax.scatter(times[m].median(),overall[m],s=65)
        ax.annotate(m,(times[m].median(),overall[m]),fontsize=8,xytext=(4,4),textcoords='offset points')
    ax.axhline(1,color='gray',ls='--',lw=1)
    ax.set_xscale('log')
    ax.set_xlabel('Tempo total mediano por cenário, incluindo busca (s, log)')
    ax.set_ylabel('RMSE geométrico / XGBoost ajustado (↓)')
    ax.set_title('Custo versus previsão — não equalizado em CPU')
    fig.tight_layout();fig.savefig(folder/'cost_vs_rmse.png',dpi=170);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,4))
    labels=['splice_residual','parallel_graft']
    x=np.arange(len(labels));width=.32
    for i,m in enumerate(('guided_local','random_local')):
        arr=[stats[m]['actions'].get(l,0) for l in labels]
        ax.bar(x+(i-.5)*width,arr,width,label=m)
    ax.set_xticks(x,labels)
    ax.set_ylabel('Mutações locais treinadas')
    ax.set_title('Operadores topológicos locais efetivamente avaliados')
    ax.legend()
    fig.tight_layout();fig.savefig(folder/'local_mutations.png',dpi=170);plt.close(fig)

    print('RESULTADO',len(wide),'cenários,',len(data),'linhas')
    for m in sorted(overall,key=overall.get):
        print(f'{m:19} RMSE rel={overall[m]:.4f}, mediana s={times[m].median():.3f}')
    print('paired:',report['guided_local_to_original'])
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',default='results/v21')
    args=parser.parse_args()
    run(args.folder)
