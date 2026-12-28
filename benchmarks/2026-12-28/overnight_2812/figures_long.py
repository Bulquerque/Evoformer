"""Generate descriptive task-weighted figures for one panel, not mixed across protocols."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('summary',type=Path);p.add_argument('--provisional',action='store_true');a=p.parse_args();d=a.summary
r=pd.read_csv(d/('provisional_task_ratios.csv' if a.provisional else 'complete_task_ratios.csv'))
if r.empty:raise SystemExit('No complete task results for figure')
t=pd.read_csv(d/'summary.csv')
scope='provisional' if a.provisional else 'full'
t=t[(t.scope==scope)&(t.subset=='all')]
fig,ax=plt.subplots(1,2,figsize=(11,4.6),constrained_layout=True)
for comp,col,marker in [('original','#244f56','o'),('grade','#937755','s')]:
 z=t[t.comparator.eq(comp)].sort_values('budget')
 ax[0].plot(z.budget,100*(z.geomean_ratio-1),label=comp,marker=marker,color=col)
 ax[0].fill_between(z.budget,100*(z.min_loo-1),100*(z.max_loo-1),color=col,alpha=.12)
ax[0].axhline(0,ls='--',color='.4');ax[0].set(xscale='log',xticks=[10,30,90,180],xticklabels=['10','30','90','180'],xlabel='Janela de elegibilidade (s CPU)',ylabel='Diferença relativa de RMSE (%)');ax[0].legend(title='Comparador')
z=r[r.budget.eq(180)].sort_values('ratio_original')
y=np.arange(len(z))
ax[1].axvline(0,ls='--',color='.4')
ax[1].scatter(100*(z.ratio_original-1),y-.12,label='original',color='#244f56')
ax[1].scatter(100*(z.ratio_grade-1),y+.12,label='grade',color='#937755',marker='s')
ax[1].set(yticks=y,yticklabels=z.task,xlabel='Adaptativa vs comparador (%) — janela 180 s')
ax[1].invert_yaxis();ax[1].legend(fontsize=8)
fig.suptitle('Evoformer 3.8 — '+('painel provisório' if a.provisional else 'painel fechado')+' (menor é melhor)',fontsize=13)
fig.savefig(d/'benchmark_long.pdf');fig.savefig(d/'benchmark_long.png',dpi=160)
