"""Read-only analysis. Resampling block is task-family, not individual seeds."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT/'results/v22'
S=DIR/'benchmark'
P=DIR/'site_calibration'
R=DIR/'real'
F=DIR/'figures'
F.mkdir(exist_ok=True)
synthetic=pd.read_csv(S/'raw.csv')
assert len(synthetic)==400, f'Expected 400 rows, got {len(synthetic)}'
assert synthetic[['task','seed','layout','model']].duplicated().sum()==0
assert set(synthetic.groupby(['task','seed','layout']).model.nunique())=={10}
real=pd.read_csv(R/'raw.csv')
assert len(real)==72
realsource=real[real.model=='XGBoost_tuned4'][['task','seed','rmse']].rename(columns={'rmse':'ref'})
real=real.merge(realsource,on=['task','seed']);real['relative']=real.rmse/real.ref
ref=synthetic[synthetic.model=='XGBoost_tuned4'][['task','seed','layout','rmse']].rename(columns={'rmse':'ref'})
a=synthetic.merge(ref,on=['task','seed','layout']);a['relative']=a.rmse/a.ref
summary=a.groupby(['layout','model'],as_index=False).agg(
    n=('relative','size'),geometric_relative_rmse=('relative',lambda x:float(np.exp(np.log(x).mean()))),
    median_cpu_s=('cpu_seconds','median'),median_wall_s=('seconds','median'),
    mean_nodes=('nodes','mean'),evaluated_local_actions=('local_actions_trained','sum'))
summary.to_csv(DIR/'synth_summary_reviewed.csv',index=False)

rng=np.random.default_rng(2205)
def block_bootstrap(layout, left, right, bootstrap=9000):
    z=a[a.layout==layout].pivot(index=['task','seed'],columns='model',values='rmse')
    d=np.log(z[left]/z[right]).groupby(level='task').mean().values
    idx=rng.integers(0,len(d),size=(bootstrap,len(d)))
    boot=np.exp(d[idx].mean(axis=1))
    return {'ratio':float(np.exp(d.mean())), 'lo95':float(np.quantile(boot,.025)),
            'hi95':float(np.quantile(boot,.975)),
            'better_pairs':int((z[left]<z[right]).sum()),
            'total_pairs':int(len(z))}

comparison={}
for layout in ('branched','single'):
    comparison[layout]={}
    for left,right in [('local_corr','global'),('local_conditional','local_corr'),
                       ('local_random_site','local_corr'),('local_corr_gate','local_corr'),
                       ('local_conditional_gate','local_conditional'),('random_local','local_corr'),
                       ('local_corr','XGBoost_tuned4')]:
        comparison[layout][f'{left}_vs_{right}']=block_bootstrap(layout,left,right)
comparison['real']={}
for dataset in ('diabetes','engel'):
    z=real[real.task==dataset].pivot(index='seed',columns='model',values='rmse')
    comparison['real'][dataset]={}
    for left,right in [('local_corr','global'),('local_conditional','local_corr'),
                       ('random_local','local_corr'),('local_corr','XGBoost_tuned4')]:
        comparison['real'][dataset][f'{left}_vs_{right}']={
           'geometric_ratio':float(np.exp(np.log(z[left]/z[right]).mean())),
           'pair_wins':int((z[left]<z[right]).sum()),'splits':int(len(z))}

patch=pd.read_csv(P/'site_comparison.csv')
scores=pd.read_csv(P/'patch_scores.csv')
calibration={
 'n_cases':len(patch),'n_patches':len(scores),
 'mean_regret':{label:float(patch[f'{label}_regret'].mean()) for label in ('corr','cond','pilot')},
 'median_regret':{label:float(patch[f'{label}_regret'].median()) for label in ('corr','cond','pilot')},
 'fraction_best_site':{label:float(np.mean(patch[f'{label}_site']==patch.best_site)) for label in ('corr','cond','pilot')},
 'mean_spearman':{label:float(patch[f'{label}_spearman'].dropna().mean()) for label in ('corr','cond','pilot')},
 'pilot_is_not_free':True,
 'caution':'Best site is an ORACLE selected using validation labels exclusively for OFFLINE analysis; never used as model-selection procedure.'}
# A naïve significance gate is NOT a p-value and adaptive reuse invalidates its confidence semantics.
raw_gate=[]
for path in (S/'traces').glob('*gate.json'):
    j=json.loads(path.read_text())
    entries=[h for h in j['history'] if h.get('status')=='ok' and h.get('gate') is not None]
    raw_gate.extend(entries)
comparison['gate_stats']={'paired_checks':len(raw_gate),
                          'passed':sum(e['gate']['accepted'] for e in raw_gate),
                          'rejected':sum(not e['gate']['accepted'] for e in raw_gate)}
all_meta={'synthetic_scenarios':40,'synthetic_evaluations':len(synthetic),
          'real_independent_datasets':2,'real_test_splits':8,'real_evaluations':len(real),
          'calibration_cases':len(patch),'calibration_patch_fits':len(scores),
          'comparison':comparison,'calibration':calibration,
          'limitations':['Five synthetic task mechanisms; seeds/layouts are correlated repeats',
                         'Only 2 real-world regression datasets',
                         'Equal candidate graph evaluation count, not equal wall CPU',
                         'Adaptive validation reuse can cause optimistic model selection',
                         'Diagnostic regression proxy is not intervention-effect estimator',
                         'Paired standard-error gate is heuristic, not a valid post-selection test',
                         'No hard timeout in in-process graph fits']}
(DIR/'statistical_analysis.json').write_text(json.dumps(all_meta,indent=2,ensure_ascii=False))

# Figure 1: grouped rankings by layout
plots=['global','local_corr','local_conditional','local_random_site','local_corr_gate','random_local']
fig,ax=plt.subplots(figsize=(11,5))
labels=['Global','Local correlation','Local conditional','Random site','Local + gate','Random growth']
base_x=np.arange(len(plots));width=.38
for i,layout in enumerate(['branched','single']):
    rows=summary[summary.layout==layout].set_index('model').reindex(plots)
    ax.bar(base_x+(i-.5)*width,rows.geometric_relative_rmse,width=width,label=layout)
ax.axhline(1,color='gray',ls='--',lw=1)
ax.set_xticks(base_x,labels,rotation=26,ha='right')
ax.set_ylabel('Geometric mean of RMSE / tuned XGBoost')
ax.set_title('Site selection and initialization: 5 tasks × 4 seeds × 2 starts')
ax.legend()
fig.tight_layout();fig.savefig(F/'synth_by_layout.png',dpi=170);plt.close(fig)

# Figure 2: family-level variation for branched layout
selected=['global','local_corr','local_conditional','local_random_site','random_local']
byfam=a[a.layout=='branched'].groupby(['task','model']).relative.apply(lambda x:float(np.exp(np.log(x).mean()))).unstack()
fig,ax=plt.subplots(figsize=(10,5))
matrix=byfam[selected]
im=ax.imshow(matrix.values,aspect='auto',vmin=.65,vmax=1.6,cmap='coolwarm')
ax.set_xticks(range(len(selected)),[x.replace('local_','') for x in selected],rotation=25,ha='right')
ax.set_yticks(range(len(matrix.index)),list(matrix.index))
for i in range(len(matrix.index)):
 for j in range(len(selected)):
  ax.text(j,i,f'{matrix.iloc[i,j]:.2f}',ha='center',va='center',fontsize=9)
fig.colorbar(im,ax=ax,label='RMSE ratio to tuned XGBoost')
ax.set_title('Non-uniform effects by synthetic task (branched starter)')
fig.tight_layout();fig.savefig(F/'task_heatmap.png',dpi=170);plt.close(fig)

# Figure 3: offline site-ranking *regret* (oracle has 0, but leaks val if used to select)
fig,ax=plt.subplots(figsize=(9,4))
errs=[patch[f'{label}_regret'].to_numpy() for label in ('corr','cond','pilot')]
ax.boxplot(errs,tick_labels=['Correlation','Conditional probe','Direct pilot fit'])
ax.axhline(0,color='gray',linestyle='--')
ax.set_ylabel('RMSE gain of best patch minus gain of selected patch')
ax.set_title('Offline site-ranking calibration (20 cases, 3 sites each)')
fig.tight_layout();fig.savefig(F/'site_regret.png',dpi=170);plt.close(fig)

# Figure 4: time vs accuracy
fig,ax=plt.subplots(figsize=(9,5))
for layout in ('branched','single'):
    rows=summary[(summary.layout==layout) & summary.model.isin(plots)]
    ax.scatter(rows.median_cpu_s,rows.geometric_relative_rmse,s=60,label=layout)
    for row in rows.itertuples():
        if row.model in ('global','local_corr','local_conditional'):
            ax.annotate(f'{layout[:1]}:{row.model}',(row.median_cpu_s,row.geometric_relative_rmse),
                        xytext=(4,3),textcoords='offset points',fontsize=8)
ax.set_xlabel('Median observed CPU seconds (search + final refit)')
ax.set_ylabel('Geometric mean RMSE / XGBoost')
ax.axhline(1,color='gray',ls='--')
ax.legend()
ax.set_title('Accuracy–cost tradeoff (CPU not matched)')
fig.tight_layout();fig.savefig(F/'accuracy_cost.png',dpi=170);plt.close(fig)

print('Analyzed synthetic:',len(synthetic),'real:',len(real))
print('CALIBRATION',json.dumps(calibration,indent=2))
print('BRANCHED',json.dumps(comparison['branched'],indent=2))
print('SINGLE',json.dumps(comparison['single'],indent=2))
