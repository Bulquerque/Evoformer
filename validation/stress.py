"""Additional robustness panels, kept separate from the original experiment."""
from .run import NEW, dataset, fixed, search, KFold, threadpool_limits, ProcessPoolExecutor
from sklearn.model_selection import train_test_split
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from pathlib import Path
from time import process_time
import pandas as pd
import numpy as np
import sys

ARMS = ['linear','parallel','shared','extra','restart','evolve','bandit','placebo','guided']
PANELS = ['2026','2027','2028','blocked']


def conventional(x,y,seed):
    train,val = train_test_split(np.arange(len(y)),test_size=.23,random_state=seed)
    models = [make_pipeline(StandardScaler(),Ridge(alpha=a)) for a in (.01,1,10,100)]
    models += [TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(),SVR(C=c)),
               transformer=StandardScaler()) for c in (.1,1,10,100)]
    models += [ExtraTreesRegressor(n_estimators=50,min_samples_leaf=a,random_state=seed,n_jobs=1)
               for a in (1,3,8,16)]
    models += [HistGradientBoostingRegressor(max_iter=60, max_leaf_nodes=a,early_stopping=False,
                                           random_state=seed) for a in (3,7,15,31)]
    losses = [np.mean((m.fit(x[np.sort(train)],y[np.sort(train)]).predict(x[val])-y[val])**2)
              for m in models]
    best = int(np.argmin(losses))
    return models[best].fit(x,y), best


def check(args):
    task,panel,f = args
    x,y = dataset(task)
    if panel=='blocked':
        idx = np.argsort(x[:,0],kind='stable')
        a,b = list(KFold(5).split(idx))[f]
        tr,te = np.sort(idx[a]), np.sort(idx[b])
    else:
        tr,te = list(KFold(5,shuffle=True,random_state=int(panel)).split(x))[f]
    seed = 701+f
    results=[]
    with threadpool_limits(1):
        models = fixed(seed)
        for arm in ['grid']+([] if panel=='2026' else ARMS):
            start = process_time()
            best = -1
            if arm=='grid':
                m,best = conventional(x[tr],y[tr],seed)
            elif arm in models:
                m = models[arm].fit(x[tr],y[tr])
            else:
                m,_ = search(x[tr],y[tr],arm,seed)
            err = m.predict(x[te])-y[te]
            results.append(dict(panel=panel,task=task,fold=f,arm=arm,n=len(te),
                                sse=err@err,sae=abs(err).sum(),cpu=process_time()-start,best=best))
    return results


if __name__=='__main__':
    jobs=[(t,p,f) for p in PANELS for t in NEW for f in range(5)]
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        records=[]
        for group in pool.map(check,jobs):
            records.extend(group)
            print(len(records),flush=True)
        pd.DataFrame(records).to_csv(Path(sys.argv[1]),mode='x',index=False)
