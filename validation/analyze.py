"""Paired analysis. No test labels used for fitting or tuning."""
import itertools
import json
from pathlib import Path
import pandas as pd
import numpy as np
from statsmodels.stats.multitest import multipletests
from .run import TASKS, NEW, SIM, OLD, SEARCH, fixed, dataset
from .stress import PANELS, ARMS

ROOT = Path(__file__).parent/'results'
PAIRS = [('shared','parallel'),('evolve','restart'),('guided','bandit'),('guided','placebo')]


def verify(d, tasks, arms):
    if set(zip(d.task,d.fold,d.arm)) != set(itertools.product(tasks,range(5),arms)) or len(d)!=len(tasks)*5*len(arms):
        raise ValueError('Missing or duplicate record')
    if not (np.isfinite(d[['n','sse','sae','cpu']]).all().all() and (d[['n','sse','sae','cpu']]>0).all().all()):
        raise ValueError('Nonfinite or invalid metric')
    if d.groupby(['task','fold']).n.nunique().max()!=1:
        raise ValueError('Fold size mismatch')
    for task in tasks:
        if not (d[d.task==task].groupby('arm').n.sum()==len(dataset(task)[1])).all():
            raise ValueError('Invalid task size')


def scores(d):
    s=d.groupby(['task','arm'])[['n','sse','sae','cpu']].sum()
    s['rmse']=np.sqrt(s.sse/s.n)
    s['mae']=s.sae/s.n
    return s


def gm(x):
    return np.exp(np.log(x).mean(axis=0))


def contrast(w):
    rows=[]
    rng=np.random.default_rng(2026)
    signs=np.array(list(itertools.product([-1,1],repeat=len(w))))
    for a,b in PAIRS:
        x=np.log(w[a]/w[b]).to_numpy()
        boots=rng.choice(x,(10000,len(x))).mean(axis=1)
        p=np.mean(abs(signs@x)>=abs(x.sum())-1e-12)
        lo,hi=np.percentile(boots,[2.5,97.5])
        rows.append([a,b,*((np.exp([x.mean(),lo,hi])-1)*100),sum(x<0),sum(x==0),p])
    out=pd.DataFrame(rows,columns='arm base effect lo hi wins ties p'.split())
    out['holm']=multipletests(out.p,method='holm')[1]
    return out


def main():
    d=pd.DataFrame([r for f in sorted((ROOT/'raw').glob('*.json')) for r in json.loads(f.read_text())])
    verify(d,TASKS,list(fixed(0))+SEARCH)
    for arm in SEARCH:
        assert (d[d.arm==arm].evaluated=={'guided8':8,'guided32':32}.get(arm,16)).all()
    d.drop(columns=['graph','trace']).to_csv(ROOT/'folds.csv',index=False)
    s=scores(d)
    s.to_csv(ROOT/'scores.csv')
    w=s.rmse.unstack().loc[NEW]
    c=contrast(w)
    c.to_csv(ROOT/'contrasts.csv',index=False)
    print(c.to_string(index=False))
    print('nodes',d[(d.task.isin(NEW))&(d.arm=='guided')].nodes.value_counts())
    print(d[d.task.isin(NEW)].groupby('arm')[['probes','positive','evaluated']].sum().tail(19))
    print(d.warnings.astype(str).value_counts().head())
    print(pd.Series(e['status'] for h in d.trace for e in h).value_counts())
    a=pd.read_csv(ROOT/'stress.csv',dtype={'panel':str})
    out=[]
    for panel in PANELS:
        block=a[a.panel==panel]
        if panel=='2026':
            block=pd.concat([block,d[d.task.isin(NEW)]])
        verify(block,NEW,list(fixed(0))+SEARCH+['grid'] if panel=='2026' else ARMS+['grid'])
        r=scores(block)
        if panel=='2026':
            r.to_csv(ROOT/'main.csv')
        v=r.rmse.unstack().loc[NEW]
        for left,right in PAIRS+[('guided','grid'),('guided','linear'),('guided','extra')]:
            out.append([panel,left,right,100*(gm(v[left]/v[right])-1)])
    pd.DataFrame(out,columns=['panel','arm','base','effect']).to_csv(ROOT/'robust.csv',index=False)


if __name__=='__main__':
    main()
