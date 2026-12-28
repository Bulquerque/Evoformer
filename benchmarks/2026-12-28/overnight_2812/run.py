"""Frozen long-budget replication and extension; checkpoint each arm."""
import sys,os,json,hashlib,gzip,time,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd,rdatasets
from threadpoolctl import threadpool_limits
from sklearn.model_selection import GroupKFold
from adaptive import run as base
from independent_2812 import run as prior
D=Path(__file__).resolve().parent
base.LIMITS=(10.,30.,90.,180.)
EXTRA={
 'Ames':('modeldata','ames','Sale_Price','Lot_Area Neighborhood Overall_Cond Year_Built Gr_Liv_Area Full_Bath Bedroom_AbvGr Garage_Area Total_Bsmt_SF','Neighborhood'),
 'Taxi':('modeldata','taxi','tip','distance company local dow month hour','month'),
 'Airfare':('wooldridge','airfare','fare','year dist passen bmktshr concen','id')}
ARMS=['original','adaptativa','grade']
def load(t):
 if t not in EXTRA: return prior.load(t)
 p,i,y,f,g=EXTRA[t];cols=f.split(); raw=rdatasets.data(p,i)
 d=raw[list(dict.fromkeys(cols+[y,g]))].dropna().reset_index(drop=True)
 if t=='Taxi':
  assert set(d[y].unique())=={'yes','no'}
  d[y]=d[y].map({'no':0.,'yes':1.})
  month=d[g].map({'Jan':1,'Feb':2,'Mar':3,'Apr':4});assert month.notna().all()
  cuts=[(np.flatnonzero(month<k),np.flatnonzero(month==k)) for k in [2,3,4]]
 else:cuts=list(GroupKFold(3).split(d,groups=d[g]))
 return d,y,cols,cuts
def run(job):
 t,f,rep=job;d,y,cols,cuts=load(t);tr,te=cuts[f]
 train,test=d.iloc[tr],d.iloc[te];a=pd.get_dummies(train[cols],dtype=float);b=pd.get_dummies(test[cols],dtype=float).reindex(columns=a.columns,fill_value=0)
 x,xx=a.to_numpy(float),b.to_numpy(float);yy,yyy=train[y].to_numpy(float),test[y].to_numpy(float)
 seed=281200+rep*100+f
 with threadpool_limits(limits=1):
  for arm in np.random.default_rng(seed).permutation(ARMS):
   file=D/'raw'/f'{t}_{f}_{rep}_{arm}.json.gz'
   if file.exists():continue
   if time.time()>=float(os.environ.get('OVERNIGHT_DEADLINE','9999999999')):return t,f,rep,'time'
   try:
    s=base.fit(x,yy,arm,seed);rows=[]
    for cap,(i,m) in s.models.items():
     e=m.predict(xx)-yyy;assert np.isfinite(e).all() and s.trace[i-1]['elapsed']<=cap
     rows.append(dict(task=t,fold=f,rep=rep,arm=arm,budget=cap,train=len(tr),test=len(te),sse=float(e@e),sae=float(abs(e).sum()),mean_sse=float(((yyy-yy.mean())**2).sum()),ready=s.trace[i-1]['elapsed']))
    receipt=dict(status='ok',rows=rows,trace=s.trace,reject=s.reject,spent=s.spent,splitsha=hashlib.sha256(tr.tobytes()+te.tobytes()).hexdigest(),seed=seed)
   except Exception as exc:
    receipt=dict(status='error',task=t,fold=f,rep=rep,arm=arm,error=repr(exc),traceback=traceback.format_exc())
   tmp=file.with_suffix('.tmp');tmp.write_bytes(gzip.compress(json.dumps(receipt,allow_nan=False).encode(),compresslevel=4));tmp.replace(file)
   print(t,f,rep,arm,receipt['status'],flush=True)
 return t,f,rep,'finished'
if __name__=='__main__':
 tasks=list(EXTRA)+list(prior.TASKS)
 # Interleave datasets, folds, and repetitions for useful matched panels early.
 jobs=[(t,f,r) for r in range(3) for f in range(3) for t in tasks]
 with ProcessPoolExecutor(3) as pool:
  for _ in pool.map(run,jobs):pass
