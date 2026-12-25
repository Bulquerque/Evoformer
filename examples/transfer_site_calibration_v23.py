"""Leakage-aware, leave-one-TASK-family-out prediction of complete mutation gains.

Uses the v2.2 validation gains of 60 prefit patches as labels only in the
OFFLINE training families. No held-out family's patch gains enter fitting.
This is research analysis, not a deployed search-time site predictor.
"""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge


def run(output='results/v23/site_transfer'):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).resolve().parents[1]/'results/v22/site_calibration/patch_scores.csv'
    df=pd.read_csv(source)
    columns=['node','correlation_score','conditional_score','baseline_rmse']
    transform=ColumnTransformer([('role',OneHotEncoder(handle_unknown='ignore'),['node']),
        ('numeric',StandardScaler(),columns[1:])])
    holdouts=[]
    for task in sorted(df.task.unique()):
        train=df[df.task!=task]
        held=df[df.task==task].copy()
        model=make_pipeline(transform,Ridge(alpha=10.))
        model.fit(train[columns],train.gain_rmse)
        held['prediction_of_mutation_gain']=model.predict(held[columns])
        holdouts.append(held)
    scored=pd.concat(holdouts,ignore_index=True)
    scored.to_csv(out/'loto_predictions.csv',index=False)
    rows=[]
    for (task,seed),g in scored.groupby(['task','seed']):
        oracle=float(g.gain_rmse.max())
        for strategy,field in [('correlation','correlation_score'),('conditional','conditional_score'),
                               ('learned_transfer','prediction_of_mutation_gain')]:
            chosen=g.loc[g[field].idxmax()]
            rows.append({'task':task,'seed':seed,'strategy':strategy,'site':chosen.node,
                         'chosen_gain':float(chosen.gain_rmse),'oracle_gain':oracle,
                         'regret':oracle-float(chosen.gain_rmse)})
        fixed=g[g.node=='ridge'].iloc[0]
        rows.append({'task':task,'seed':seed,'strategy':'fixed_ridge','site':'ridge',
                     'chosen_gain':float(fixed.gain_rmse),'oracle_gain':oracle,
                     'regret':oracle-float(fixed.gain_rmse)})
    res=pd.DataFrame(rows)
    res.to_csv(out/'loto_comparison.csv',index=False)
    summary=res.groupby('strategy',as_index=False).agg(mean_regret=('regret','mean'),
                       median_regret=('regret','median'),mean_chosen_gain=('chosen_gain','mean'))
    summary.to_csv(out/'summary.csv',index=False)
    (out/'manifest.json').write_text(json.dumps({'train_groups':'four source task families',
        'test_groups':'one held-out task family, repeated for all five families',
        'n_scenarios':int(df.groupby(['task','seed']).ngroups),
        'research_limit':'20 scenarios, 3 sites each; not independent real tasks; not used to tune v2.3 search'},indent=2))
    return summary

if __name__=='__main__':print(run().to_string(index=False))
