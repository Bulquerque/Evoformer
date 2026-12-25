"""Grouped, paired posthoc analysis with task-family bootstrap (not pseudo-iid seeds)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/v23'
SYN=pd.read_csv(OUT/'benchmark/raw.csv')
REAL=pd.read_csv(OUT/'real/raw.csv')
SITE=pd.read_csv(OUT/'site_transfer/summary.csv')

def geometric(x):return float(np.exp(np.log(np.asarray(x,dtype=float)).mean()))
def ratios(df, group_keys):
    ref=df[df.model=='XGBoost_tuned4'][group_keys+['rmse']].rename(columns={'rmse':'reference'})
    out=df.merge(ref,on=group_keys)
    out['relative']=out.rmse/out.reference
    return out
syn=ratios(SYN,['task','seed','layout'])
real=ratios(REAL,['task','seed','layout'])
policy_names=['global','corr_legacy','corr_uniform','topology_corr','topology_credit','topology_random_site','random_growth']
summary=syn.groupby(['layout','model'],as_index=False).agg(
    n=('relative','size'),geometric_rmse=('relative',geometric),
    cpu_median=('cpu_seconds','median'),model_nodes=('nodes','mean'),
    mean_evaluations=('evaluations','mean'))
summary.to_csv(OUT/'synthetic_summary_reviewed.csv',index=False)
real_summary=real.groupby(['task','layout','model'],as_index=False).agg(
    n=('relative','size'),geometric_rmse=('relative',geometric),
    cpu_median=('cpu_seconds','median'))
real_summary.to_csv(OUT/'real_summary_reviewed.csv',index=False)
byfam=syn.groupby(['task','layout','model']).relative.apply(geometric).reset_index(name='relative_rmse')
byfam.to_csv(OUT/'synthetic_by_family.csv',index=False)

# Bootstrap 5 generating-mechanism families as clusters; seeds aggregate FIRST.
rng=np.random.default_rng(49033)
pairwise=[]
for layout in ['single','branched']:
    z=syn[syn.layout==layout].pivot(index=['task','seed'],columns='model',values='rmse')
    pairs=[('topology_corr','corr_uniform'),('topology_corr','global'),
           ('topology_credit','topology_corr'),('random_growth','topology_corr'),
           ('corr_uniform','corr_legacy')]
    for a,b in pairs:
        grouped=np.log(z[a]/z[b]).groupby(level='task').mean().to_numpy()
        samples=grouped[rng.integers(0,len(grouped),size=(10000,len(grouped)))].mean(axis=1)
        pairwise.append({'layout':layout,'model_a':a,'model_b':b,
                         'ratio_a_over_b':float(np.exp(grouped.mean())),
                         'bootstrap95_low':float(np.exp(np.quantile(samples,.025))),
                         'bootstrap95_high':float(np.exp(np.quantile(samples,.975))),
                         'bootstrap_units':len(grouped)})
paired=pd.DataFrame(pairwise)
paired.to_csv(OUT/'paired_bootstrap_by_family.csv',index=False)

n_traces=len(list((OUT/'benchmark/traces').glob('*.json')))
changes=syn[syn.model.isin(policy_names)].groupby(['layout','model']).agg(
    avg_nodes=('nodes','mean'),mean_local_trained=('local_actions','mean'),
    mean_accepted=('accepted','mean'),mean_credit_updates=('credit_updates','mean')).reset_index()
changes.to_csv(OUT/'mutation_counts.csv',index=False)

# Plots: geomean relative error per layout and method, plus CPU.
d=syn[syn.model.isin(policy_names)]
fig,ax=plt.subplots(figsize=(10,5))
for layout in ('single','branched'):
    dat=summary[(summary.layout==layout)&summary.model.isin(policy_names)].set_index('model').reindex(policy_names)
    x=np.arange(len(policy_names))
    ax.plot(x,dat.geometric_rmse,marker='o',label=layout)
ax.set_xticks(range(len(policy_names)),['Global','Correlação\nantiga','Correlação\ncorrigida','Topologia\n+ correlação',
    'Topologia\n+ crédito','Topologia\n+ sítio aleatório','Mutações\naleatórias'])
ax.set_ylabel('RMSE geométrico / XGBoost ajustado (menor melhor)')
ax.set_title('Evoformer 2.3: comportamento segundo arquitetura inicial')
ax.legend();fig.tight_layout();fig.savefig(OUT/'comparison_by_layout.png',dpi=175);plt.close(fig)

fig,ax=plt.subplots(figsize=(10,5))
for layout in ('single','branched'):
    dat=summary[(summary.layout==layout)&summary.model.isin(policy_names)].set_index('model').reindex(policy_names)
    ax.plot(range(len(policy_names)),dat.cpu_median,marker='o',label=layout)
ax.set_xticks(range(len(policy_names)),['Global','Corr.\nantiga','Corr.\ncorrigida','Topologia\n+ corr.',
    'Topologia\n+ crédito','Topologia\n+ aleatório','Crescimento\naleatório'])
ax.set_ylabel('CPU mediana total (segundos)')
ax.set_title('Custo: busca + diagnóstico + retreinamento')
ax.legend();fig.tight_layout();fig.savefig(OUT/'cpu_by_layout.png',dpi=175);plt.close(fig)

focus=['global','corr_local','topology_corr','topology_credit','random_growth','Ridge']
fig,ax=plt.subplots(figsize=(10,4.5))
for task in ('diabetes','engel'):
    vals=real_summary[(real_summary.task==task)&(real_summary.layout=='branched')].set_index('model').reindex(focus)
    ax.plot(range(len(focus)),vals.geometric_rmse,marker='o',label=task)
ax.set_xticks(range(len(focus)),['Global','Correlação','Topologia','Crédito','Aleatório','Ridge'])
ax.set_ylabel('RMSE geométrico / XGBoost ajustado')
ax.set_title('Dados reais: apenas dois datasets independentes')
ax.legend();fig.tight_layout();fig.savefig(OUT/'real_branched.png',dpi=175);plt.close(fig)

report={
    'synthetic_unique_conditions':len(syn.groupby(['task','seed','layout'])),
    'synthetic_external_results':len(SYN),
    'real_unique_conditions':len(real.groupby(['task','seed','layout'])),
    'real_external_results':len(REAL),
    'n_trajectory_json_files':n_traces,
    'synthetic_ratio_to_xgb':{layout:{row.model:float(row.geometric_rmse) for row in summary[summary.layout==layout].itertuples()}
                              for layout in ('single','branched')},
    'pairwise':pairwise,
    'transfer_site_regret':dict(zip(SITE.strategy,SITE.mean_regret)),
    'limitations':['Five synthetic generating families and two real datasets, not 40 independent datasets',
      'Same limit of 8 full candidate evaluations; CPU not equalized',
      'Multiple adaptive reuse of internal selection validation; do not interpret bootstrap as confirmatory p-values',
      'The v2.2 calibration is in-distribution to the generator types, but transfer training holds out one task family',
      'Preliminary experimental policies; external tests were inspected for research comparison']}
(OUT/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps({'synthetic_conditions':report['synthetic_unique_conditions'],
 'synthetic_external_results':report['synthetic_external_results'],
 'real_external_results':report['real_external_results'],
 'pairwise':pairwise},indent=2))
