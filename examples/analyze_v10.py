"""Reviewed, independent benchmark summaries. No data leakage into fitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT=Path('results/v10_final')
data=pd.read_csv(OUT/'all_models.csv')
wide=data.pivot(index=['task','seed'],columns='model',values='rmse').sort_index()
times=data.pivot(index=['task','seed'],columns='model',values='seconds').sort_index()
methods=['Ridge','ExtraTrees','MLP_medium','XGBoost','XGBoost_tuned8',
         'v09_adaptive','v10_random_cache','v10_adaptive_cache']
base='XGBoost_tuned8'
ratios=wide[methods].div(wide[base],axis=0)
by_task=ratios.groupby(level='task').apply(lambda df: np.exp(np.log(df).mean(axis=0)))
summary=ratios.apply(lambda col: float(np.exp(np.log(col).mean())))
nonlin=ratios.loc[ratios.index.get_level_values('task').isin(['friedman','piecewise','mixed'])]

# Resample *families* as independent blocks, not eight seeds as independent tasks.
rng=np.random.default_rng(58304)
def cluster_ci(a,b,boots=10000):
    dif=np.log(wide[a]/wide[b]).groupby(level='task').mean().values
    inds=rng.integers(0,len(dif),size=(boots,len(dif)))
    vals=np.exp(dif[inds].mean(axis=1))
    return [float(np.exp(dif.mean())),float(np.quantile(vals,.025)),float(np.quantile(vals,.975))]

pair=times['v10_adaptive_no_cache']/times['v10_adaptive_cache']
red=1-times['v10_adaptive_cache']/times['v10_adaptive_no_cache']
metrics={
 'n_scenarios':int(len(wide)),
 'n_model_results':int(len(data)),
 'nonlinear_families':['friedman','piecewise','mixed'],
 'geo_rmse_relative_to_tuned_xgb':{k:float(v) for k,v in summary.items()},
 'nonlinear_geo_rmse_relative_to_tuned_xgb':{k:float(v) for k,v in nonlin.apply(lambda col:np.exp(np.log(col).mean())).items()},
 'per_family_geo_relative_to_tuned_xgb':by_task.round(6).to_dict(orient='index'),
 'cluster_bootstrap_ratio_v10_to_v09':cluster_ci('v10_adaptive_cache','v09_adaptive'),
 'cluster_bootstrap_ratio_adaptive_to_random':cluster_ci('v10_adaptive_cache','v10_random_cache'),
 'cluster_bootstrap_ratio_v10_to_tuned_xgb':cluster_ci('v10_adaptive_cache','XGBoost_tuned8'),
 'cache_median_paired_time_reduction':float(red.median()),
 'cache_faster_pairs':int((red>0).sum()),
 'cache_total_hits':int(data[data.model=='v10_adaptive_cache'].cache_hits.sum()),
 'cache_rmse_identical':bool(np.allclose(wide['v10_adaptive_cache'],wide['v10_adaptive_no_cache'],rtol=1e-9)),
 'selected_multi_node_v10':int((data[data.model=='v10_adaptive_cache'].nodes>1).sum()),
 'median_seconds':{k:float(v) for k,v in times.median().items()},
 'limitations':['Five synthetic generating mechanisms; seeds are not independent tasks',
     'XGBoost tuned only over eight specified candidates',
     'Full fit evaluation count cap; CPU time not equal across methods',
     'V0.9 versus v1.0 changes mutation policy and random seed allocation',
     'Cache ablation uses identical candidate seeds and zero time-penalty on selection',
     'Repeated reuse of the selection holdout can overfit architecture search']
}
(OUT/'analysis.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding='utf8')

fig,ax=plt.subplots(figsize=(10,5))
keys=['v09_adaptive','v10_random_cache','v10_adaptive_cache','XGBoost_tuned8']
by_task[keys].plot.bar(ax=ax,rot=0)
ax.set_ylabel('RMSE relativo ao XGBoost ajustado (menor é melhor)')
ax.set_xlabel('Família da função sintética')
ax.set_title('Evoformer v1.0 — comparação por família de tarefa')
ax.axhline(1,linestyle='--',linewidth=1)
ax.legend(handles=ax.containers,labels=['v0.9 adaptativo','v1.0 aleatório','v1.0 adaptativo','XGBoost ajustado'],fontsize=8)
fig.tight_layout();fig.savefig(OUT/'by_family.png',dpi=170);plt.close(fig)

fig,ax=plt.subplots(figsize=(9,5))
for m in methods:
    r=data[data.model==m]
    ax.scatter(np.median(r.seconds),np.exp(np.log(wide[m]/wide['XGBoost_tuned8']).mean()),s=60)
    ax.annotate(m.replace('v10_','v1.0 ').replace('v09_','v0.9 '),
        (np.median(r.seconds),np.exp(np.log(wide[m]/wide['XGBoost_tuned8']).mean())),
        xytext=(5,4),textcoords='offset points',fontsize=7)
ax.set_xscale('log')
ax.set_xlabel('Mediana do tempo total por execução (segundos; log)')
ax.set_ylabel('RMSE geométrico relativo ao XGBoost ajustado')
ax.axhline(1,linestyle='--',linewidth=1)
ax.set_title('Precisão e custo — 40 cenários, busca incluída')
fig.tight_layout();fig.savefig(OUT/'cost_accuracy.png',dpi=170);plt.close(fig)

fig,ax=plt.subplots(figsize=(8,4))
ax.hist(red.values,bins=13)
ax.axvline(np.median(red),linestyle='--')
ax.set_xlabel('Redução relativa do tempo com cache (por cenário)')
ax.set_ylabel('Quantidade de cenários')
ax.set_title('Cache de bases: diferença pareada com as mesmas previsões')
fig.tight_layout();fig.savefig(OUT/'cache_savings.png',dpi=170);plt.close(fig)
print(json.dumps({k:metrics[k] for k in ['cluster_bootstrap_ratio_v10_to_v09','cluster_bootstrap_ratio_adaptive_to_random','cache_median_paired_time_reduction','cache_faster_pairs','selected_multi_node_v10','nonlinear_geo_rmse_relative_to_tuned_xgb']},indent=2))
