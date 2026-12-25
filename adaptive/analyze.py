"""Audit trajectories without retraining. Recompute all paper aggregates."""
import json
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from .run import TASKS, LIMITS, ARMS, load
from evoformer.controller import AdaptiveController

ROOT=Path(__file__).resolve().parent
STATES=['original','credito','filtro','conjunta']


def check_policy(trace):
    controller=AdaptiveController()
    for entry in trace:
        if entry['action']=='initial':
            continue
        decision=entry['decision']
        if controller.decide(decision['remaining'])!=decision:
            raise ValueError('Decision contradicts prior events')
        if decision['gate']!=(entry['gate'] is not None):
            raise ValueError('Gate did not match policy')
        if decision['gate'] and entry['winner_accepted'] and not entry['gate']['accepted']:
            raise ValueError('Invalid winner')
        if entry['action']!='seed':
            controller.observe(entry['cpu_seconds'],entry['edit'],entry['observed_guard'])


def audit(path, arms=ARMS, limits=LIMITS):
    allrows,events=[],[]
    expected={f'{t}_{f}_{a}.json' for t,f,a in product(TASKS,range(3),arms)}
    if {p.name for p in path.glob('*.json')}!=expected:
        raise ValueError('Missing or extra trajectory')
    for task in TASKS:
        x,y,cuts=load(task)
        for fold,(tr,te) in enumerate(cuts):
            if len(np.intersect1d(tr,te)) or (task=='Flights' and x[tr,0].max()>=x[te,0].min()):
                raise ValueError('Invalid external split')
            for arm in arms:
                data=json.loads((path/f'{task}_{fold}_{arm}.json').read_text())
                h=data['trace']
                if data['rejected']:
                    raise ValueError(data['rejected'][:2])
                if np.any(np.diff([e['elapsed'] for e in h])<0):
                    raise ValueError('Clock regression')
                if [r['budget'] for r in data['rows']]!=list(limits):
                    raise ValueError('Incomplete budgets')
                for r in data['rows']:
                    n=sum(z['elapsed']<=r['budget'] for z in h)
                    i=max(j for j,z in enumerate(h[:n],1) if z['winner_accepted'])
                    if (r['task'],r['fold'],r['arm'],r['train'],r['test'],r['eligible'],
                        r['winner'],r['ready'])!=(task,fold,arm,len(tr),len(te),n,i,h[i-1]['elapsed']):
                        raise ValueError('Candidate eligibility mismatch')
                    if (r['spent']<h[-1]['elapsed'] or not np.isfinite([r['sse'],r['sae']]).all()
                            or min(r['sse'],r['sae'])<=0):
                        raise ValueError('Invalid time or error')
                    allrows.append(r)
                if arm!='adaptativa':
                    continue
                check_policy(h)
                last=None
                for j,z in enumerate(h,1):
                    if z['elapsed']>max(limits) or z['action'] in ('initial','seed'):
                        continue
                    d=z['decision']
                    state=STATES[int(d['credit'])+2*int(d['gate'])]
                    events.append(dict(task=task,fold=fold,order=j,elapsed=z['elapsed'],state=state,
                        change=last is not None and state!=last,accepted=z['winner_accepted'],
                        action=z['action'],**d))
                    last=state
    return pd.DataFrame(allrows),pd.DataFrame(events)


def scores(d):
    s=d.groupby(['budget','task','arm'])[['test','sse','sae','eligible']].sum()
    s['rmse']=np.sqrt(s.sse/s.test)
    s['mae']=s.sae/s.test
    return s


def ratios(s, arms=ARMS, limits=LIMITS):
    rows=[]
    for cap in limits:
        for metric in ['rmse','mae']:
            w=s.loc[cap][metric].unstack()
            for a in arms:
                for ref in ['original','adaptativa']:
                    delta=np.log(w[a]/w[ref])
                    rows.append(dict(budget=cap,metric=metric,arm=a,base=ref,
                        pct=100*np.expm1(delta.mean()),wins=sum(delta<0),ties=sum(delta==0),
                        low=100*np.expm1((delta.sum()-delta.max())/(len(delta)-1)),
                        high=100*np.expm1((delta.sum()-delta.min())/(len(delta)-1))))
    return pd.DataFrame(rows)


def run(folder=ROOT):
    d,e=audit(folder/'raw')
    s=scores(d)
    q=ratios(s)
    alt=['original','adaptativa']
    u,z=audit(folder/'short_raw',alt,(6.,))
    aux=scores(u)
    q=pd.concat([q,ratios(aux,alt,(6.,))],ignore_index=True)
    s=pd.concat([s,aux]).sort_index()
    e['horizon']=12
    z['horizon']=6
    e=pd.concat([e,z],ignore_index=True)
    d=pd.concat([d,u],ignore_index=True)
    d.to_csv(folder/'folds.csv',index=False)
    e.to_csv(folder/'decisions.csv',index=False)
    s.to_csv(folder/'scores.csv')
    q.to_csv(folder/'comparisons.csv',index=False)
    print(q.query("metric=='rmse' and base=='original'").round(4).to_string(index=False))
    print(q.query("metric=='mae' and base=='original' and arm=='adaptativa'"))
    print(s.loc[12.].rmse.unstack().round(6))
    print('Switches',e.change.sum(),'decisions',len(e))
    print(pd.crosstab(e.task,e.state))
    print(d[d.budget==12].spent.describe())


if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)
