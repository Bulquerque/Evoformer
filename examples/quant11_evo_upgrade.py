"""Secondary Evoformer-only tuning on optimizer, not on OOS."""
from __future__ import annotations
import csv,json,time
from pathlib import Path
import numpy as np
from evoformer.finance import build_panel,partition,backtest,metrics,sharpen_ci,ASSETS
from examples.quant11_final_benchmark import fit_predict,CANDIDATE_POLICIES,atomic_json,save_csv

VARIANTS=('default','xgb_niches','local_credit','random_growth','paired_gate','compute_matched')

def run(prices='data/quant11_prices.csv',out='results/quant11_final'):
    o=Path(out);o.mkdir(parents=True,exist_ok=True)
    p=build_panel(prices);train,prtr=partition(p,'train');opt,propt=partition(p,'optimizer')
    report=[];cache={}
    for variant in VARIANTS:
        print('Variant',variant,flush=True)
        pred,meta=fit_predict('Evoformer',p.X[train],p.Y[train],p.X[opt],seed=2026,evoformer_variant=variant)
        scores=[]
        for policy in CANDIDATE_POLICIES:
            daily,_,_=backtest(p,propt,pred,policy);m=metrics(daily)
            scores.append((policy,m))
        policy,mm=max(scores,key=lambda x:x[1]['sharpe'])
        record=dict(variant=variant,policy=list(policy),optimizer_sharpe=mm['sharpe'],
                    optimizer_cagr=mm['cagr'],optimizer_max_dd=mm['max_dd'],
                    optimizer_vol=mm['annual_vol'],total_fit_seconds=meta['time_seconds'],
                    evals=[t.get('search',{}).get('evaluated') for t in meta['targets']])
        report.append(record);cache[variant]=meta
        print('  opt',round(mm['sharpe'],4),'config',policy,flush=True)
        atomic_json(o/'evo_variants_optimizer.json',dict(variants=report,selection_rule='best optimizer net Sharpe only; no OOS scoring',version='v3.0'))
    # Primary gate: compare with default on optimizer, promote only if ≥0.10 Sharpe improvement
    # and no more than 10pp worsened max drawdown. No OOS access before freezing.
    base=report[0]
    viable=[x for x in report if x['optimizer_sharpe']>=base['optimizer_sharpe']+0.10 and
      x['optimizer_max_dd']>=base['optimizer_max_dd']-0.10]
    if viable:
        best=max(viable,key=lambda x:x['optimizer_sharpe'])
    else:best=base
    decision=dict(selection=best,baseline=base,rule='opt Sharpe gain ≥0.10 and maxdd degradation <=10 percentage points versus default; otherwise default',
                  oos_not_used_for_model_selection=True, variants=report)
    atomic_json(o/'evo_variant_frozen.json',decision)
    print('FROZEN',best['variant'],best['policy'],flush=True)
    fin,_=partition(p,'train_opt');test,prtest=partition(p,'test')
    pred,meta=fit_predict('Evoformer',p.X[fin],p.Y[fin],p.X[test],seed=2026,evoformer_variant=best['variant'])
    day,weights,turn=backtest(p,prtest,pred,best['policy']);m=metrics(day)
    m['variant']=best['variant'];m['optimizer_sharpe']=best['optimizer_sharpe'];m['turnover_sum']=sum(t[2] for t in turn)
    true=p.Y[test];m['rmse_ret']=float(np.sqrt(np.mean((pred[:,0]-true[:,0])**2)))
    m['rmse_vol']=float(np.sqrt(np.mean((pred[:,1]-true[:,1])**2)))
    m['rmse_sharpe']=float(np.sqrt(np.mean((pred[:,2]-true[:,2])**2)))
    ew,_,_=backtest(p,prtest,None)
    m['ci_delta_sharpe_vs_ew']=sharpen_ci(day,ew)
    atomic_json(o/'evo_v3_oos.json',dict(result=m,final_architectures=meta,model_selection=decision))
    save_csv(o/'evo_v3_daily.csv',['date','net_return'],day)
    save_csv(o/'evo_v3_weights.csv',['rebalance_date',*ASSETS],weights)
    print('EVO_v3 OOS',m,flush=True)
    return m
if __name__=='__main__':run()
