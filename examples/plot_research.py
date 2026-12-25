"""Charts generated from immutable CSV results; never recompute model scores."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'results'/'v09_diverse'/'raw.csv'
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
d=pd.read_csv(P)
x=d.loc[d.model=='XGBoost',['task','seed','rmse']].rename(columns={'rmse':'xgb_rmse'})
a=d.merge(x,on=['task','seed'])
a['relative']=a.rmse/a.xgb_rmse

order=['Ridge','XGBoost','HistBoost','ExtraTrees','AGG-random_growth','AGG-residual_growth','AGG-adaptive']
summary=a.groupby('model').relative.apply(lambda x:float(np.exp(np.log(x).mean()))).reindex(order)
fig,ax=plt.subplots(figsize=(10,4.5))
ax.bar(np.arange(len(order)),summary.values)
ax.axhline(1,ls='--',linewidth=1)
ax.set_xticks(np.arange(len(order)),[s.replace('AGG-','AGG\n') for s in order],fontsize=9)
ax.set_ylabel('RMSE relativo ao XGBoost (média geométrica)')
ax.set_title('Benchmark exploratório: 4 funções × 8 sementes')
fig.tight_layout();fig.savefig(OUT/'v09_relative_rmse.png',dpi=170);plt.close(fig)

models=['AGG-adaptive','AGG-random_growth','AGG-residual_growth','XGBoost','HistBoost','Ridge']
tasks=['linear','friedman','piecewise','extrapolation']
z=np.array([[float(np.exp(np.log(a[(a.model==m)&(a.task==t)].relative).mean()))
             for m in models] for t in tasks])
fig,ax=plt.subplots(figsize=(10,4))
image=ax.imshow(z,aspect='auto',cmap='coolwarm',vmin=0,vmax=2)
ax.set_xticks(range(len(models)),[m.replace('AGG-','AGG\n') for m in models],fontsize=9)
ax.set_yticks(range(len(tasks)),tasks)
for i in range(z.shape[0]):
    for j in range(z.shape[1]):
        ax.text(j,i,f'{z[i,j]:.2f}',ha='center',va='center',fontsize=9)
ax.set_title('Erro por mecanismo gerador (menor é melhor)')
fig.colorbar(image,ax=ax,label='RMSE / XGBoost')
fig.tight_layout();fig.savefig(OUT/'v09_by_problem.png',dpi=170);plt.close(fig)

s=d[d.model.isin(models)].groupby('model').seconds.median().reindex(models)
fig,ax=plt.subplots(figsize=(9,4))
ax.bar(np.arange(len(s)),s.values)
ax.set_xticks(np.arange(len(s)),[m.replace('AGG-','AGG\n') for m in models],fontsize=9)
ax.set_ylabel('Segundos medianos por execução')
ax.set_title('Custo medido: busca + refit no AGG; treino simples nos baselines')
fig.tight_layout();fig.savefig(OUT/'v09_cost.png',dpi=170);plt.close(fig)
print('created charts in',OUT)
