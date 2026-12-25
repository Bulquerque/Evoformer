"""Factorial diagnostic: local intensity (.40/.60) x site credit (on/off).

The initial 'bundle beats components' heuristic was confounded by local
intensity. This explicit 2x2 ablation estimates the interaction on the same
meta-screening holdout. No external test is read in this script.
"""
from __future__ import annotations
from pathlib import Path
import json
import pandas as pd
import numpy as np
from examples.iterative_paperlab_v25 import VARIANTS,run_case,append_row

CELLS={
  'A_local40_corr':{'local_search':True,'local_probability':.40,'local_site_strategy':'correlation'},
  'B_local40_credit':{'local_search':True,'local_probability':.40,'local_site_strategy':'credit'},
  'C_local60_corr':{'local_search':True,'local_probability':.60,'local_site_strategy':'correlation'},
  'D_local60_credit':{'local_search':True,'local_probability':.60,'local_site_strategy':'credit'},
}
SOURCE_MAP={
  'B_local40_credit':'C07_local_credit_proxy',
  'C_local60_corr':'B09_local_growth',
  'D_local60_credit':'PAIR_local_and_credit',
}

def run(folder='results/v25_iterative'):
  folder=Path(folder)
  protocol=json.loads((folder/'preregistration.json').read_text())
  raw=pd.read_csv(folder/'raw.csv')
  target=folder/'local_credit_factorial_raw.csv'
  rows=[]
  VARIANTS['A_local40_corr']=CELLS['A_local40_corr']
  for task in protocol['tasks']:
    for seed in protocol['seeds']:
      row=run_case(task,seed,'A_local40_corr','screen',protocol['evals'])
      append_row(target,row);rows.append(row)
      print('FACTORIAL',task,seed,'complete',flush=True)
  frames=[pd.DataFrame(rows)]
  for cell,base in SOURCE_MAP.items():
    subset=raw[(raw.variant==base)&(raw.stage=='screen')].copy()
    subset['variant']=cell;frames.append(subset)
  df=pd.concat(frames,ignore_index=True)
  pivot=df.pivot(index=['task','seed'],columns='variant',values='rmse')
  logs=np.log(pivot)
  interaction=(logs['D_local60_credit']-logs['C_local60_corr'])-(logs['B_local40_credit']-logs['A_local40_corr'])
  marginal_credit_40=logs['B_local40_credit']-logs['A_local40_corr']
  marginal_credit_60=logs['D_local60_credit']-logs['C_local60_corr']
  by_task=interaction.groupby(level='task').mean()
  result={'intervention':'local probability 0.40/0.60 x correlation/credit site chooser',
      'n_pairs':len(interaction),'n_task_families':len(by_task),
      'geometric_interaction_ratio':float(np.exp(by_task.mean())),
      'geometric_credit_gain_at_local40':float(np.exp(marginal_credit_40.groupby(level='task').mean().mean())),
      'geometric_credit_gain_at_local60':float(np.exp(marginal_credit_60.groupby(level='task').mean().mean())),
      'per_task_interaction_ratio':{k:float(np.exp(v)) for k,v in by_task.items()},
      'n_interaction_beneficial_families':int((by_task<0).sum()),
      'warning':'Descriptive. Interaction may depend on optimization path and noisy short budget. Not independent task proof.'}
  (folder/'local_credit_factorial.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
  print('RESULT',result,flush=True)
  return result

if __name__=='__main__':run()
