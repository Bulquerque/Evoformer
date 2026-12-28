"""New outer benchmark; same frozen Evoformer 3.8.0, no threshold fitting."""
from pathlib import Path
import json, hashlib, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd,rdatasets
from sklearn.model_selection import KFold,GroupKFold
from threadpoolctl import threadpool_limits
from adaptive import run as base
D=Path(__file__).resolve().parent
base.LIMITS=(3.,6.,10.)
TASKS={
 'Schools':('AER','CASchools','math','students teachers calworks lunch computer expenditure income english','county'),
 'Housing':('Ecdat','Housing','price','lotsize bedrooms bathrms stories driveway recroom fullbase gashw airco garagepl prefarea',None),
 'Hitters':('ISLR','Hitters','Salary','AtBat Hits HmRun Runs RBI Walks Years CAtBat CHits CHmRun CRuns CRBI CWalks League Division PutOuts Assists Errors',None),
 'College':('ISLR','College','Grad.Rate','Private Apps Accept Enroll Top10perc Top25perc F.Undergrad P.Undergrad Outstate Room.Board Books Personal PhD Terminal S.F.Ratio perc.alumni Expend',None),
 'Computers':('Ecdat','Computers','price','speed hd ram screen cd multi premium ads trend','trend'),
 'Auto':('ISLR','Auto','mpg','cylinders displacement horsepower weight acceleration year origin','year')}
ARMS=['original','adaptativa','grade']
def load(t):
 p,i,y,features,g=TASKS[t]; cols=features.split()
 raw=rdatasets.data(p,i)
 d=raw[list(dict.fromkeys(cols+[y]+([g] if g else [])))].dropna().reset_index(drop=True)
 if g in ('trend','year'):
  levels=np.sort(d[g].unique()); blocks=np.array_split(levels,4)
  splits=[(np.flatnonzero(d[g].isin(np.concatenate(blocks[:j]))),np.flatnonzero(d[g].isin(blocks[j]))) for j in range(1,4)]
 elif g: splits=list(GroupKFold(3).split(d,groups=d[g]))
 else:splits=list(KFold(3,shuffle=True,random_state=2812).split(d))
 return d,y,cols,splits
def run(job):
 t,f=job; d,y,cols,splits=load(t);tr,te=splits[f]
 train,test=d.iloc[tr],d.iloc[te]
 a=pd.get_dummies(train[cols],dtype=float);b=pd.get_dummies(test[cols],dtype=float).reindex(columns=a.columns,fill_value=0)
 x,xx=a.to_numpy(float),b.to_numpy(float); yy,yyy=train[y].to_numpy(float),test[y].to_numpy(float)
 with threadpool_limits(limits=1):
  for arm in np.random.default_rng(2812+f).permutation(ARMS):
   file=D/'raw'/f'{t}_{f}_{arm}.json'
   if file.exists():continue
   s=base.fit(x,yy,arm,28120+f);rows=[]
   for cap,(i,m) in s.models.items():
    e=m.predict(xx)-yyy;assert np.isfinite(e).all()
    rows.append(dict(task=t,fold=f,arm=arm,budget=cap,train=len(tr),test=len(te),sse=float(e@e),sae=float(abs(e).sum()),mean_sse=float(((yyy-yy.mean())**2).sum()),ready=s.trace[i-1]['elapsed']))
   tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(dict(rows=rows,trace=s.trace,reject=s.reject,spent=s.spent,splitsha=hashlib.sha256(tr.tobytes()+te.tobytes()).hexdigest()),allow_nan=False));tmp.replace(file)
  print(t,f,flush=True)
if __name__=='__main__':
 with ProcessPoolExecutor(4) as p:list(p.map(run,[(t,f) for t in TASKS for f in range(3)]))
