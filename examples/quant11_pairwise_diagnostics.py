"""Paired circular monthly-block bootstrap for frozen Quant11 OOS returns.

Pure diagnostic: uses published v3.0 OOS returns, does not select models or
hyperparameters, and does not claim untouched holdout status for v3.1.
"""
import csv,json,argparse
from pathlib import Path
import numpy as np
from evoformer.finance import sharpen_ci,metrics

MODELS=('Evoformer','MLP','RandomForest','XGBoost','Quant11_EqualWeight')

def run(input_file='results/quant11_final/daily_returns.csv',output='results/quant11_final/pairwise_oos_diagnostics.json'):
    data={k:[] for k in MODELS}
    with open(input_file,newline='') as f:
        for r in csv.DictReader(f):
            if r['model'] in data:data[r['model']].append((r['date'],float(r['net_return'])))
    dates=[d for d,r in data['Evoformer']]
    assert len(dates)>500
    for name in MODELS:
        assert [d for d,r in data[name]]==dates
    pairwise=[]
    for i,a in enumerate(MODELS):
        for b in MODELS[i+1:]:
            x=np.asarray(data[a],dtype=object);y=np.asarray(data[b],dtype=object)
            xa=metrics(x)['sharpe'];xb=metrics(y)['sharpe']
            ci=sharpen_ci(x,y,blocks=3,rep=1400,seed=42)
            pairwise.append(dict(a=a,b=b,delta_sharpe=round(xa-xb,6),
                                 bootstrap_ci95=[round(float(z),6) for z in ci],
                                 excludes_zero=(ci[0]>0 or ci[-1]<0)))
    obj=dict(source_file=input_file,days=len(dates),models=list(MODELS),
             bootstrap='Paired moving circular 3-calendar-month blocks, 1400 replications, 26 months of OOS',
             pairs=pairwise,
             caution='Retrospective intervals; low power, 26 months, prior OOS inspected; not a proof of optimal strategy')
    path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False))
    return obj

if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('--input',default='results/quant11_final/daily_returns.csv');pa.add_argument('--output',default='results/quant11_final/pairwise_oos_diagnostics.json')
    a=pa.parse_args();r=run(a.input,a.output)
    print('Pairwise confidence intervals:')
    for x in r['pairs']:
        print(x['a'],'vs',x['b'],'delta',x['delta_sharpe'],'CI',x['bootstrap_ci95'])
