"""Frozen analysis after resumption and before final panel.
Only paired cells; same complete folds for comparisons; complete tasks primary.
8 regression-only and 3 new task subsets reported, no pseudoreplication."""
from pathlib import Path
import gzip,json,hashlib,math,argparse
from collections import defaultdict
import numpy as np,pandas as pd
from overnight_2812 import run as runner
D=Path(__file__).resolve().parent
P=argparse.ArgumentParser();P.add_argument('--output',default=str(D/'summary'));args=P.parse_args()
out=Path(args.output);out.mkdir(exist_ok=True)
tasks=list(runner.EXTRA)+list(runner.prior.TASKS);arms=runner.ARMS;caps=(10.,30.,90.,180.)
expected={(t,f,r,a) for t in tasks for f in range(3) for r in range(3) for a in arms}
splits={}
for t in tasks:
 d,y,cols,cuts=runner.load(t)
 for f,(tr,te) in enumerate(cuts):splits[t,f]=(len(tr),len(te),hashlib.sha256(tr.tobytes()+te.tobytes()).hexdigest())
records=[];status=[];errors=[]
for t,f,r,a in sorted(expected):
 p=D/'raw'/f'{t}_{f}_{r}_{a}.json.gz'
 state={'task':t,'fold':f,'rep':r,'arm':a,'status':'missing'}
 if p.is_file():
  try:
   raw=p.read_bytes();z=json.loads(gzip.decompress(raw));state.update(status=z['status'],sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
   if z['status']=='ok':
    ntr,nte,sha=splits[t,f]
    assert z['seed']==281200+r*100+f and z['splitsha']==sha
    assert math.isfinite(z['spent']) and z['spent']>=0
    assert len(z['rows'])==len({q['budget'] for q in z['rows']})<=4
    for q in z['rows']:
     assert (q['task'],q['fold'],q['rep'],q['arm'])==(t,f,r,a)
     assert q['budget'] in caps and 0<=q['ready']<=q['budget'] and q['train']==ntr and q['test']==nte
     assert all(math.isfinite(q[k]) and q[k]>=0 for k in ['sse','sae','mean_sse'])
    records.extend(z['rows']);state.update(windows=len(z['rows']),spent=z['spent'])
   else:state['error']=z.get('error','unspecified error')
  except Exception as e:state.update(status='invalid',error=repr(e))
 status.append(state)
st=pd.DataFrame(status);st.to_csv(out/'status.csv',index=False)
d=pd.DataFrame(records);d.to_csv(out/'windows.csv',index=False)
if d.empty:raise SystemExit('No valid windows')
complete=d.groupby(['task','fold','rep','budget']).arm.nunique().eq(3)
paired=d.merge(complete[complete].rename('paired').reset_index(),on=['task','fold','rep','budget'])
paired.to_csv(out/'paired_windows.csv',index=False)
agg=paired.groupby(['task','rep','budget','arm']).agg(sse=('sse','sum'),n=('test','sum'),folds=('fold','nunique')).reset_index()
agg=agg[agg.folds.eq(3)].copy();agg['rmse']=np.sqrt(agg.sse/agg.n)
agg.to_csv(out/'complete_fold_repetitions.csv',index=False)
# Primary complete task: all 3 repetitions × 3 folds × 3 arms for a window.
task=agg.groupby(['task','budget','arm']).agg(sse=('sse','sum'),n=('n','sum'),reps=('rep','nunique')).reset_index()
task['rmse']=np.sqrt(task.sse/task.n)
task=task[task.reps.eq(3)]
wide=task.pivot(index=['task','budget'],columns='arm',values='rmse').reindex(columns=arms).dropna()
for a in ['original','grade']:wide['ratio_'+a]=wide['adaptativa']/wide[a]
wide.to_csv(out/'complete_task_ratios.csv')
# Provisional task panel has at least one complete repetition; report separately.
partial=agg.groupby(['task','budget','arm']).agg(sse=('sse','sum'),n=('n','sum'),reps=('rep','nunique')).reset_index()
partial['rmse']=np.sqrt(partial.sse/partial.n)
pr=partial.pivot(index=['task','budget'],columns='arm',values='rmse').reindex(columns=arms).dropna()
for a in ['original','grade']:pr['ratio_'+a]=pr['adaptativa']/pr[a]
pr.to_csv(out/'provisional_task_ratios.csv')
summ=[]
for scope,panel in [('full',wide),('provisional',pr)]:
 for cap in caps:
  if cap not in panel.index.get_level_values('budget'):continue
  sub=panel.xs(cap,level='budget')
  for subset,z in [('all',sub),('regression_only',sub.loc[sub.index!='Taxi']),('new_three',sub.loc[sub.index.isin(runner.EXTRA)])]:
   for a in ['original','grade']:
    v=z['ratio_'+a].to_numpy()
    if not len(v):continue
    lr=np.log(v)
    lo=[np.exp(np.delete(lr,i).mean()) for i in range(len(v))] if len(v)>1 else []
    summ.append(dict(scope=scope,budget=cap,subset=subset,comparator=a,n_tasks=len(v),geomean_ratio=np.exp(lr.mean()),wins=int((v<1).sum()),ties=int((v==1).sum()),min_loo=min(lo,default=np.nan),max_loo=max(lo,default=np.nan)))
pd.DataFrame(summ).to_csv(out/'summary.csv',index=False)
print(st.status.value_counts().to_dict(), 'valid windows',len(d),'paired windows',len(paired),'full task results',len(wide))
