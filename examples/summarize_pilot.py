from pathlib import Path
import json,subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evoformer.graph import GraphSpec
from examples.growth_benchmark import dot_graph

root=Path('results/pilot_current')
df=pd.read_csv(root/'raw_results.csv')
assert len(df)==90 and df.status.eq('ok').all()
p=df.pivot_table(index=['task','seed'],columns='model',values='test_rmse')
reference=p['XGBoost_tuned6']
models=['Ridge','MLP_24x24','RandomForest_80','ExtraTrees_80','XGBoost_150',
        'XGBoost_tuned6','Evoformer_AGG_guided','Evoformer_AGG_random','Evoformer_AGG_terrain']
all_labels=['guided','random','terrain']
results={}
for model in models:
    ratio=p[model]/reference
    in_dist=ratio.loc[[ix for ix in ratio.index if ix[0]!='shift']]
    results[model]={'relative_rmse_all':float(np.exp(np.mean(np.log(ratio)))),
                    'relative_rmse_no_shift':float(np.exp(np.mean(np.log(in_dist)))),
                    'beats_tuned_xgb':int((ratio<1).sum()),
                    'median_total_seconds':float(df[df.model==model].total_seconds.median()),
                    'absolute_wins':int((p.idxmin(axis=1)==model).sum())}
(root/'findings.json').write_text(json.dumps(results,indent=2,ensure_ascii=False))
print('RATIO ALL vs without shift')
for m in models:
    r=results[m]
    print(f"{m:<21} {r['relative_rmse_all']:.3f} / {r['relative_rmse_no_shift']:.3f}; wins={r['absolute_wins']} cost_med={r['median_total_seconds']:.3f}")

# Error per task: compact heatmap of log ratio with a symmetric scale.
ratio=(p[models]/reference.to_numpy()[:,None]).groupby(level=0).apply(
    lambda g:np.exp(np.log(g).mean(axis=0)))
fig,ax=plt.subplots(figsize=(11,5))
from matplotlib.colors import TwoSlopeNorm
vals=np.log(ratio.to_numpy()); im=ax.imshow(vals,aspect='auto',cmap='coolwarm',norm=TwoSlopeNorm(vcenter=0.,vmin=-1.5,vmax=1.5))
ax.set_xticks(np.arange(len(models)),[m.replace('Evoformer_AGG_','Evoformer ') for m in models],rotation=32,ha='right')
ax.set_yticks(range(len(ratio.index)),ratio.index)
ax.set_title('Evoformer AGG — RMSE relativo ao XGBoost ajustado (por tarefa)')
for i in range(vals.shape[0]):
 for j in range(vals.shape[1]):
  ax.text(j,i,f'{np.exp(vals[i,j]):.2f}',ha='center',va='center',fontsize=8,
          color='white' if abs(vals[i,j])>.7 else 'black')
fig.colorbar(im,ax=ax,label='log(RMSE modelo / RMSE XGBoost ajustado)')
fig.tight_layout();fig.savefig('figures/relative_rmse_by_task.png',dpi=170);plt.close(fig)

fig,ax=plt.subplots(figsize=(8,5))
for name in models:
 r=results[name]
 ax.scatter(r['median_total_seconds'],r['relative_rmse_all'],s=65)
 ax.annotate(name.replace('Evoformer_AGG_','AGG '),(r['median_total_seconds'],r['relative_rmse_all']),xytext=(5,4),textcoords='offset points',fontsize=9)
ax.axhline(1,ls=':',color='gray');ax.set_xscale('log')
ax.set_xlabel('Mediana do tempo total (segundos, escala log)')
ax.set_ylabel('RMSE relativo ao XGBoost ajustado (10 cenários)')
ax.set_title('Precisão vs custo — piloto 2 sementes × 5 tarefas')
fig.tight_layout();fig.savefig('figures/cost_accuracy.png',dpi=170);plt.close(fig)

# Growth trajectory: best guided example with 4 nodes after two rounds.
file=root/'traces/interaction_seed1_guided.json'
record=json.loads(file.read_text())
fig,ax=plt.subplots(figsize=(7,4))
rounds=[0]+[r['round'] for r in record['rounds']]
base=next(r for r in record['history'] if r['action']=='initial')
errors=[base['rmse']]+[r['champion_validation_rmse'] for r in record['rounds']]
ax.plot(rounds,errors,marker='o')
ax.set_xticks(rounds)
ax.set_xlabel('Rodada de crescimento')
ax.set_ylabel('RMSE interno de validação')
ax.set_title('Exemplo de evolução: interação não linear, semente 1')
ax.grid(alpha=.25)
fig.tight_layout();fig.savefig('figures/trajectory_guided.png',dpi=170);plt.close(fig)

# Render actual chosen graph, rather than a hypothetical one.
graph=GraphSpec.from_dict(record['selected_graph'])
dot='figures/example_guided.dot'
Path(dot).write_text(dot_graph(graph),encoding='utf8')
subprocess.run(['dot','-Tpng',dot,'-o','figures/example_guided.png'],check=True)
for arm in all_labels:
 dot=root/f'topology_{arm}.dot'
 if dot.exists():subprocess.run(['dot','-Tpng',str(dot),'-o',f'figures/sample_{arm}.png'],check=True)
