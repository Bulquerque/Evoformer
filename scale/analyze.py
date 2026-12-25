"""Audit the budget cutoffs and rebuild summaries from archived evidence."""
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .run import REAL,SIM,ARMS,LIMITS,dataset,split

HERE=Path(__file__).resolve().parent


def audit(folder,tasks,arms):
    frame=pd.concat([pd.read_csv(p) for p in sorted(folder.glob('*.csv'))],ignore_index=True)
    expected=set(itertools.product(tasks,range(5),arms,LIMITS))
    if len(frame)!=len(expected) or set(zip(frame.task,frame.fold,frame.arm,frame.budget))!=expected:
        raise ValueError('Missing or duplicated block')
    if not (np.isfinite(frame[['sse','sae','ready','spent']]).all().all() and
            (frame[['sse','sae','ready','spent']]>0).all().all()):
        raise ValueError('Invalid scores')
    edits=[]
    sizes={}
    for t in tasks:
        x,y,g=dataset(t)
        for f in range(5):
            tr,te=split(x,y,g,f)
            sizes[t,f]=len(te)
            if g is not None and set(g[tr])&set(g[te]):
                raise ValueError('Group leakage')
    for (t,f,a),block in frame.groupby(['task','fold','arm']):
        h=json.loads((folder/f'{t}_{f}_{a}.json').read_text())
        if np.any(np.diff([e['elapsed'] for e in h])<0):
            raise ValueError('Clock regression')
        for r in block.itertuples():
            prefix=[j for j in h if j['elapsed']<=r.budget]
            win=max(i+1 for i,e in enumerate(prefix) if e['winner_accepted'])
            if (r.eligible!=len(prefix) or win!=r.winner or r.n!=sizes[t,f] or
                    abs(r.ready-h[win-1]['elapsed'])>1e-8 or r.ready>r.budget or
                    r.spent+1e-8<h[-1]['elapsed']):
                raise ValueError('Invalid checkpoint')
        if a=='marginal':
            for j in h:
                if j['elapsed']>max(LIMITS) or j['action'] in ('initial','seed'):
                    continue
                edit=j['edit']
                if not np.isclose(edit['rate'],edit['discounted']/max(j['cpu_seconds'],.005)):
                    raise ValueError('Incorrect charge')
                edits.append(dict(task=t,fold=f,action=j['action'],accepted=j['winner_accepted'],
                    gate=j['gate']['accepted'],cpu=j['cpu_seconds'],**edit))
    return frame,pd.DataFrame(edits)


def summarize(frame):
    d=frame.groupby(['budget','task','arm'])[['sse','sae','n','eligible']].sum()
    d['rmse']=np.sqrt(d.sse/d.n)
    d['mae']=d.sae/d.n
    return d


def panel(d,tasks,metric='rmse'):
    w=d[metric].unstack()
    out=[]
    for b in LIMITS:
        v=w.loc[b].loc[tasks]
        for a in v:
            out.append(dict(budget=b,arm=a,metric=metric,
                effect=100*np.expm1(np.log(v[a]/v.original).mean()),
                wins=(v[a]<v.original).sum(),ties=(v[a]==v.original).sum()))
    return pd.DataFrame(out)


def run(folder=HERE):
    d,e=audit(folder/'raw',REAL+SIM,ARMS)
    r,_=audit(folder/'repeat',REAL,['original','marginal'])
    e.to_csv(folder/'edits.csv',index=False)
    d.to_csv(folder/'folds.csv',index=False)
    a,b=summarize(d),summarize(r)
    a.to_csv(folder/'scores.csv')
    b.to_csv(folder/'repeat_scores.csv')
    results=pd.concat([panel(s,tasks,m).assign(panel=k)
        for k,s,tasks in [('real',a,REAL),('simulation',a,SIM),('repeat',b,REAL)]
        for m in ['rmse','mae']])
    results.to_csv(folder/'contrasts.csv',index=False)
    print(results[(results.arm=='marginal')|(results.arm=='grade')].round(4).to_string(index=False))
    print(a.loc[3.].rmse.unstack().round(5))
    print('CPU spent per trajectory',d[d.budget==3].groupby('arm').spent.agg(['min','median','max']))
    print('Edits',e.groupby(e.task.isin(REAL)).agg({'gain':'size','accepted':'sum','gate':'sum','reward':lambda x:(x>0).sum()}))


if __name__=='__main__':
    run()
