import numpy as np,pandas as pd
from overnight_2812 import run as r

def test_all_outer_folds_are_numeric():
 for t in list(r.EXTRA)+list(r.prior.TASKS):
  d,y,cols,cuts=r.load(t)
  if t=='Taxi':
   assert set(d[y].unique())=={0.,1.}, 'Taxi tip must encode no=0, yes=1'
  for tr,te in cuts:
   train,test=d.iloc[tr],d.iloc[te]
   a=pd.get_dummies(train[cols],dtype=float)
   b=pd.get_dummies(test[cols],dtype=float).reindex(columns=a.columns,fill_value=0)
   for x in [a,b,train[y],test[y]]: assert np.isfinite(x.to_numpy(float)).all()
   assert not set(tr)&set(te)
