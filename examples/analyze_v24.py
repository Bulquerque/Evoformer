"""Quantify paired comparisons; five families, seeds nested in families.
Never treat repeated seeds as independent scientific datasets.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

out=Path('results/v24')
d=pd.read_csv(out/'raw.csv')
r=pd.read_csv('results/v24_real/raw.csv')
w=d.pivot(index=['task','seed'],columns='model',values='rmse').sort_index()
t=d.pivot(index=['task','seed'],columns='model',values='seconds').sort_index()

rng=np.random.default_rng(240523)
def family_bootstrap(a,b,repeat=10000):
    logratio=np.log(w[a]/w[b]).groupby(level='task').mean().to_numpy()
    values=np.exp(logratio[rng.integers(0,len(logratio),(repeat,len(logratio)))].mean(axis=1))
    return {'ratio':float(np.exp(logratio.mean())),
            'interval_95_exploratory':[float(np.quantile(values,.025)),float(np.quantile(values,.975))],
            'families':len(logratio)}

names=['guided_legacy','guided_simple','guided_stability','random_growth','XGBoost_tuned4']
rel=w[names].div(w['XGBoost_tuned4'],axis=0)
per_task=np.exp(np.log(rel).groupby(level='task').mean())
metrics={
    'n_synthetic_scenarios':len(w),'n_synthetic_external_predictions':len(d),
    'n_real_scenarios':len(r.groupby(['task','seed'])),'n_real_external_predictions':len(r),
    'synthetic_geo_relative_to_xgb':{a:float(np.exp(np.log(rel[a]).mean())) for a in names},
    'synthetic_per_task':per_task.to_dict('index'),
    'paired_guided_simple_vs_legacy':family_bootstrap('guided_simple','guided_legacy'),
    'paired_stability_vs_simple':family_bootstrap('guided_stability','guided_simple'),
    'paired_guided_simple_vs_random':family_bootstrap('guided_simple','random_growth'),
    'paired_time_stability_over_simple':float(np.median(t['guided_stability']/t['guided_simple'])),
    'stability_extra_refits':int(d.stability_trials.sum()),
    'stability_wins_vs_simple':int((w['guided_stability']<w['guided_simple']).sum()),
    'stability_ties_vs_simple':int(np.isclose(w['guided_stability'],w['guided_simple']).sum()),
    'nonlinear_geo_relative_to_xgb':{
        a:float(np.exp(np.log(rel.loc[rel.index.get_level_values('task').isin(['piecewise','interactions','smooth']),a]).mean()))
        for a in names},
    'limitations':['Five synthetic functions and only two real datasets',
      'Comparisons share candidate cap, not total CPU-seconds',
      'Stability penalty uses extra graph refits and so is computationally more expensive',
      'Bootstrap resamples only five task families, descriptive not a proof of broad generalization',
      'Adaptive selection reuses the same internal validation holdout',
      'No full public AutoML benchmark; XGBoost tuned within 4 fixed configurations']}
(out/'analysis.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')

# Per-task grid
fig,ax=plt.subplots(figsize=(10,4.7))
per_task[['guided_legacy','guided_simple','guided_stability','random_growth']].plot.bar(ax=ax,rot=0)
ax.set_ylabel('RMSE / XGBoost ajustado, média geométrica')
ax.set_xlabel('Família de dados sintéticos')
ax.set_title('Ablação Evoformer v2.4 — resultados externos')
ax.axhline(1,ls='--',lw=1)
ax.legend(['Guiada v2.3','Guiada simplificada','Guiada + estabilidade','Aleatória'],fontsize=8)
fig.tight_layout();fig.savefig(out/'family_comparison.png',dpi=160);plt.close(fig)

# Actual total CPU/wall differences
fig,ax=plt.subplots(figsize=(9,4))
m=d[d.model.isin(names)].groupby('model').seconds.median().reindex(names)
ax.bar(np.arange(len(m)),m.values)
ax.set_xticks(range(len(m)),['Guia v2.3','Guia simples','Guia+estab.','Aleatório','XGB tun.'],rotation=0)
ax.set_ylabel('Segundos medianos de treino e busca (pareado por tarefa)')
ax.set_title('Custo de algoritmos: estabilidade inclui retreinamentos extras')
fig.tight_layout();fig.savefig(out/'cost_comparison.png',dpi=160);plt.close(fig)

# paired relative stability to no stability
fig,ax=plt.subplots(figsize=(8,4))
ratio=w['guided_stability']/w['guided_simple']
ax.hist(ratio.values,bins=10)
ax.axvline(1,ls='--',lw=1)
ax.set_xlabel('RMSE com estabilidade / RMSE sem estabilidade')
ax.set_ylabel('Número de cenários')
ax.set_title('Ganho ou perda ao penalizar instabilidade')
fig.tight_layout();fig.savefig(out/'stability_ablation.png',dpi=160);plt.close(fig)
print(json.dumps({k:metrics[k] for k in ('paired_guided_simple_vs_legacy','paired_stability_vs_simple','paired_guided_simple_vs_random','paired_time_stability_over_simple','stability_wins_vs_simple','stability_ties_vs_simple','nonlinear_geo_relative_to_xgb')},indent=2))
