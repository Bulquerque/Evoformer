"""Evoformer single-node forest capacity stress test, TRAIN->OPT only.

The GraphModel leaf is an actual Evoformer graph primitive. No OOS evaluation
or portfolio-weight optimization occurs in this sweep. The portfolio rule
is frozen to the previous v3 Evoformer policy.
"""
from __future__ import annotations
import csv, json, time, argparse
from pathlib import Path
from itertools import product
import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from evoformer.finance import N_ASSETS, build_panel, partition, backtest, metrics
from evoformer.graph import GraphModel, GraphNode, GraphSpec
from examples.quant11_size_sensitivity import FROZEN_POLICY, csvdump


def run(prices='data/quant11_prices.csv',out='results/quant11_leaf_capacity'):
    p=build_panel(prices);tr,_=partition(p,'train');opt,periods=partition(p,'optimizer')
    scaler=StandardScaler().fit(p.X[tr]);X=np.clip(scaler.transform(p.X[tr]),-10,10)
    Xe=np.clip(scaler.transform(p.X[opt]),-10,10);Y=p.Y[tr];Yo=p.Y[opt]
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    ntrees=(16,48,96,160,256);depths=(3,7,12);seeds=(2026,2027)
    rows=[]
    existing=out/'leaf_capacity.csv'
    if existing.exists():
        with open(existing,newline='',encoding='utf8') as f:
            for old in csv.DictReader(f):
                converted={}
                for key,value in old.items():
                    converted[key]=(int(float(value)) if key in ('trees','depth','seed','actual_graph_nodes') else float(value))
                rows.append(converted)
    completed={(r['trees'],r['depth'],r['seed']) for r in rows}
    for k,(n,d,seed) in enumerate(product(ntrees,depths,seeds)):
        if (n,d,seed) in completed:continue
        graph=GraphSpec((GraphNode('forest0','base',kind='forest',params={
            'n_estimators':n,'max_depth':d,'min_samples_leaf':8}),),'forest0')
        preds=[];start=time.perf_counter()
        for i in range(3):
            y=Y[:,i];mean=float(y.mean());std=max(float(y.std()),1e-5)
            with threadpool_limits(limits=1):
                model=GraphModel(graph,random_state=seed+23*i,n_folds=2)
                model.fit(X,(y-mean)/std)
                preds.append(model.predict(Xe)*std+mean)
        pred=np.column_stack(preds); day,_,turn=backtest(p,periods,pred,FROZEN_POLICY)
        m=metrics(day);rmse=np.sqrt(np.mean((pred-Yo)**2,axis=0))
        rec=dict(trees=n,depth=d,seed=seed,actual_graph_nodes=1,seconds=round(time.perf_counter()-start,3),
             rmse_return=float(rmse[0]),rmse_vol=float(rmse[1]),rmse_sharpe=float(rmse[2]),
             optimizer_sharpe=float(m['sharpe']),optimizer_vol=float(m['annual_vol']),
             optimizer_maxdd=float(m['max_dd']),optimizer_cagr=float(m['cagr']),
             turnover=float(sum(q[2] for q in turn)))
        rows.append(rec);csvdump(out/'leaf_capacity.csv',rows)
        print(f'[{k+1}/{len(ntrees)*len(depths)*len(seeds)}] trees={n} depth={d} seed={seed}: opt Sharpe={rec["optimizer_sharpe"]:.3f}, cpu={rec["seconds"]:.2f}s',flush=True)
    by_trees={str(n):{'mean_sharpe':float(np.mean([r['optimizer_sharpe'] for r in rows if r['trees']==n])),
                      'mean_seconds':float(np.mean([r['seconds'] for r in rows if r['trees']==n]))} for n in ntrees}
    by_depth={str(d):{'mean_sharpe':float(np.mean([r['optimizer_sharpe'] for r in rows if r['depth']==d]))} for d in depths}
    summary=dict(n_runs=len(rows),n_target_models=3*len(rows),by_trees=by_trees,by_depth=by_depth,
        caution='Solely retrospective optimizer sensitivity; cannot establish out-of-sample optimal tree count')
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    try:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(9.5,5))
        for d in depths:
            means=[np.mean([r['optimizer_sharpe'] for r in rows if r['depth']==d and r['trees']==n]) for n in ntrees]
            ax.plot(ntrees,means,marker='o',label=f'Profundidade {d}')
        ax.set_title('Capacidade interna do Evoformer: florestas de 1 no')
        ax.set_xlabel('Arvores na unica folha forest');ax.set_ylabel('Sharpe no periodo de otimizacao')
        ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(out/'capacity_tree_count.png',dpi=160);plt.close(fig)
    except Exception as e:print('Plot unavailable:',e)
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prices',default='data/quant11_prices.csv');ap.add_argument('--out',default='results/quant11_leaf_capacity')
    a=ap.parse_args();run(a.prices,a.out)
