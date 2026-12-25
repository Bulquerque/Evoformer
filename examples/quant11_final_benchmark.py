"""Frozen three-target Quant11 benchmark, Evoformer versus MLP, RF, XGBoost.

Execute from repository root: python -m examples.quant11_final_benchmark
No web calls, no future features, no OOS tuning. Final Evoformer search uses
chronological grouped holdouts; internal nested OOF of GraphModel may still be
IID within historical development and is documented as a remaining limitation.
"""
from __future__ import annotations
import argparse,csv,json,time,warnings,hashlib,sys
from pathlib import Path
from dataclasses import asdict
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor
from evoformer.finance import (build_panel,partition,backtest,metrics,sharpen_ci,
                             ASSETS, N_ASSETS,TRAIN_END,OPT_END,FINAL_END,COST_RATE)
from evoformer import GrowthConfig,MorphogenesisConfig,morphogenetic_search

TARGETS=('forward_return','forward_annual_vol','forward_annual_sharpe')
CANDIDATE_POLICIES=[(t,alpha,.35) for t in (.035,.07) for alpha in (.55,.85)]


def atomic_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda x:float(x) if isinstance(x,np.floating) else str(x)))


def make_model(name,seed):
    if name=='MLP':
        return MLPRegressor(hidden_layer_sizes=(28,12),activation='relu',alpha=1.0,
            learning_rate_init=.001,max_iter=280,n_iter_no_change=20,early_stopping=True,
            validation_fraction=.18,random_state=seed)
    if name=='RandomForest':
        return RandomForestRegressor(n_estimators=160,min_samples_leaf=8,max_depth=7,
            max_features=.8,n_jobs=1,random_state=seed)
    if name=='XGBoost':
        return XGBRegressor(n_estimators=180,learning_rate=.04,max_depth=2,
            min_child_weight=8,subsample=.85,colsample_bytree=.80,
            reg_lambda=8.,objective='reg:squarederror',tree_method='hist',n_jobs=1,random_state=seed)
    raise ValueError(name)


def fit_predict(name, Xtr, Ytr, Xe, seed, *, tracing=None, evoformer_variant="default", store_dir=None):
    """Separate estimators per target; shared standardized training features."""
    start=time.perf_counter();sp=StandardScaler().fit(Xtr)
    A=np.clip(sp.transform(Xtr),-10,10); B=np.clip(sp.transform(Xe),-10,10)
    outputs=[];models=[];meta=[]
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        for k,label in enumerate(TARGETS):
            mean=float(Ytr[:,k].mean());sd=max(float(Ytr[:,k].std()),1e-5)
            y=(Ytr[:,k]-mean)/sd
            ts=time.perf_counter()
            if name=='Evoformer':
                if evoformer_variant not in ('default','xgb_niches','local_credit','random_growth','paired_gate','compute_matched'):
                    raise ValueError('Unknown Evoformer variant')
                upgraded=evoformer_variant!='default'
                bases=('ridge','tree','extra_tree','hist_boost','xgboost') if evoformer_variant in ('xgb_niches','compute_matched') else ('ridge','tree','extra_tree','hist_boost')
                growth=GrowthConfig(rounds=8 if evoformer_variant=='compute_matched' else (3 if upgraded else 2),
                    proposals_per_round=7 if evoformer_variant=='compute_matched' else (4 if upgraded else 3),
                    max_evaluations=25 if evoformer_variant=='compute_matched' else (9 if upgraded else 5),
                    max_nodes=8 if evoformer_variant=='compute_matched' else (6 if upgraded else 5),
                    max_estimated_fits=40 if evoformer_variant=='compute_matched' else (24 if upgraded else 16),
                    n_folds=2,max_search_seconds=30 if evoformer_variant=='compute_matched' else (20 if upgraded else 14),
                    max_candidate_seconds=6,max_final_seconds=12,
                    random_state=seed+23*k,bases=bases,
                    split_strategy='chronological',time_group_size=N_ASSETS,embargo_groups=1)
                cfg=MorphogenesisConfig(growth=growth,
                    arm='random' if evoformer_variant=='random_growth' else 'guided',
                    cache=True,diversity=True,
                    base_seed_pool=tuple(x for x in ('ridge','tree','extra_tree','xgboost') if x in bases),
                    contextual_override_probability=0,
                    local_search=evoformer_variant=='local_credit',
                    local_probability=.6 if evoformer_variant=='local_credit' else .4,
                    local_site_strategy='credit' if evoformer_variant=='local_credit' else 'correlation',
                    selection_gate='paired_se' if evoformer_variant=='paired_gate' else 'none')
                outcome=morphogenetic_search(A,y,config=cfg)
                m=outcome.model
                p=m.predict(B)
                record=dict(target=label,model='Evoformer v2.5/3.0 Temporal',variant=evoformer_variant,
                    graph=outcome.selected_spec.to_dict(),search=outcome.to_dict(),
                    global_paper_improvements_enabled=False)
            else:
                m=make_model(name,seed+23*k);m.fit(A,y);p=m.predict(B)
                record=dict(target=label,model=name,params=m.get_params())
            outputs.append(p*sd+mean);models.append(m)
            if store_dir is not None:
                import joblib
                store_dir=Path(store_dir);store_dir.mkdir(parents=True,exist_ok=True)
                joblib.dump({'model':m,'scaler':sp,'target_mean':mean,'target_sd':sd,
                             'target_name':label,'model_name':name}, store_dir/(label+'.joblib'),compress=3)
            record['seconds']=round(time.perf_counter()-ts,3)
            record['train_mean']=mean;record['train_sd']=sd
            meta.append(record)
            print(name,label,'fit',round(record['seconds'],2),'s',flush=True)
    return np.column_stack(outputs),dict(time_seconds=round(time.perf_counter()-start,2),targets=meta)


def save_csv(path,headers,rows):
    with open(path,'w',newline='') as f:
        w=csv.writer(f);w.writerow(headers);w.writerows(rows)


def compare(panel,phase, pred,policy):
    inds,months=partition(panel,phase)
    assert len(pred)==len(inds)
    return backtest(panel,months,pred,policy)


def main(out,prices,fast=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    input_hash=hashlib.sha256(Path(prices).read_bytes()).hexdigest()
    panel=build_panel(prices)
    phase_indices={key:partition(panel,key) for key in ('train','optimizer','train_opt','test')}
    assert max(panel.end_dates[phase_indices['train'][1]])<=TRAIN_END
    assert max(panel.end_dates[phase_indices['train_opt'][1]])<=OPT_END
    assert min(panel.start_dates[phase_indices['test'][1]])>=OPT_END
    shape={key:dict(n_samples=len(rows),n_periods=len(periods),
          first=str(panel.start_dates[periods[0]]),last=str(panel.end_dates[periods[-1]]))
          for key,(rows,periods) in phase_indices.items()}
    print('PHASES',shape,flush=True)
    prices_file=str(prices)
    protocol=dict(date_source=prices_file,sha256=input_hash,assets=list(ASSETS),
       feature_columns=list(panel.feature_names),targets=list(TARGETS),phases=shape,
       bps_one_way=COST_RATE*10000,cost_rule='rate * sum(abs(new_weight - drifted_old_weight))',
       rebalance='month-end plus 2022-05-20 and 2024-07-10 boundaries',
       final_fit='train+optimizer labels whose forward windows end by 2024-07-10',
       oos_first='2024-07-11',oos_end=FINAL_END,
       portfolio='long-only, 100% invested, max 35% asset weight before EW blending',
       optimization='4 predeclared forecast-to-weight mappings chosen by optimizer-phase net Sharpe; frozen on OOS',
       rf='zero for comparable intra-study Sharpe (not a risk-free excess return)',
       warnings=['Research benchmark, not investment advice',
                 'FX levels lack carry, financing and spread realism',
                 'Source uses closing prices; distribution/corporate action adjustment and point-in-time provenance unverified',
                 'ML and Evoformer searched/tuned with historical training only; GraphModel nested OOF not causal within train',
                 'Sharpe intervals on short OOS have high uncertainty',
                 'Evoformer computational budgets not matched exactly to baselines',
                 'Original historical Quant11 benchmark uses different procedure and is not directly comparable'])
    atomic_json(out/'protocol.json',protocol)
    baselines={}
    for ph in ('optimizer','test'):
        d,w,turn=backtest(panel,phase_indices[ph][1],None)
        baselines[ph]=dict(day=d,metrics=metrics(d),weights=w,turn=turn)
    results=[];preds={};daily_rows=[];weight_rows=[];arch={};fitlog={};forecast_rows=[]
    for name in ('MLP','RandomForest','XGBoost','Evoformer'):
        # Develop only on pre-optimization fully matured labels.
        idx_tr,_=phase_indices['train'];idx_opt,_=phase_indices['optimizer']
        idx_final,_=phase_indices['train_opt'];idx_test,_=phase_indices['test']
        pred_opt,meta_opt=fit_predict(name,panel.X[idx_tr],panel.Y[idx_tr],panel.X[idx_opt],seed=2026)
        policies=[]
        for policy in CANDIDATE_POLICIES:
            day,weights,turn=compare(panel,'optimizer',pred_opt,policy)
            m=metrics(day)
            policies.append((policy,m['sharpe'],m['max_dd'],m['cagr']))
        best=max(policies,key=lambda x:(x[1],-abs(x[2]),x[3]))
        print(name,'chosen policy',best,'optimizer',flush=True)
        pred_test,meta_final=fit_predict(name,panel.X[idx_final],panel.Y[idx_final],panel.X[idx_test],seed=2026,store_dir=out/'models'/name)
        day,weights,turn=compare(panel,'test',pred_test,best[0])
        m=metrics(day);true=panel.Y[idx_test];err=np.sqrt(np.mean((pred_test-true)**2,axis=0))
        total_turn=sum(x[2] for x in turn)
        r=dict(model=name,**m,turnover_sum=total_turn,forecast_rmse_ret=float(err[0]),
               forecast_rmse_vol=float(err[1]),forecast_rmse_sharpe=float(err[2]),
               select_temperature=best[0][0],select_blend=best[0][1],
               test_cpu_proxy_seconds=meta_final['time_seconds'],
               optimizer_sharpe=best[1])
        results.append(r);preds[name]=pred_test
        forecast_rows.extend([(name,panel.start_dates[phase_indices['test'][1][i//N_ASSETS]],ASSETS[i%N_ASSETS],
               *pred_test[i],*true[i]) for i in range(len(pred_test))])
        fitlog[name]=dict(optimizer_model=meta_opt,final_model=meta_final,
                          optimizer_grid=[dict(policy=p,sharpe=s,max_dd=dd,cagr=c) for p,s,dd,c in policies],
                          chosen_policy=best[0]);arch[name]=meta_final
        daily_rows.extend([(name,d,float(v)) for d,v in day])
        weight_rows.extend([(name,*row) for row in weights])
        atomic_json(out/'fitlog.json',fitlog)
        save_csv(out/'results_partial.csv',list(r.keys()),[[x.get(k) for k in r] for x in results])
        print('RESULT',name,'sharpe',round(m['sharpe'],3),'CAGR',round(m['cagr'],3),flush=True)
    ew_day=baselines['test']['day'];ew_metrics=baselines['test']['metrics']
    results.append(dict(model='Quant11_EqualWeight',**ew_metrics,
                        turnover_sum=sum(x[2] for x in baselines['test']['turn']),
                        forecast_rmse_ret=None,forecast_rmse_vol=None,
                        forecast_rmse_sharpe=None,select_temperature=None,
                        select_blend=None,test_cpu_proxy_seconds=0,
                        optimizer_sharpe=baselines['optimizer']['metrics']['sharpe']))
    daily_rows.extend([('Quant11_EqualWeight',d,float(v)) for d,v in ew_day])
    weight_rows.extend([('Quant11_EqualWeight',*row) for row in baselines['test']['weights']])
    columns=['model','n_days','cagr','annual_vol','sharpe','total_return','max_dd',
             'turnover_sum','forecast_rmse_ret','forecast_rmse_vol','forecast_rmse_sharpe',
             'select_temperature','select_blend','test_cpu_proxy_seconds','optimizer_sharpe']
    save_csv(out/'comparison.csv',columns,[[r.get(k) for k in columns] for r in results])
    save_csv(out/'forecast_oos.csv',['model','rebalance_date','asset','pred_return','pred_vol','pred_sharpe','realized_return','realized_vol','realized_sharpe'],forecast_rows)
    save_csv(out/'daily_returns.csv',['model','date','net_return'],daily_rows)
    save_csv(out/'weights.csv',['model','rebalance_date',*ASSETS],weight_rows)
    ci={}
    for name in ('MLP','RandomForest','XGBoost','Evoformer'):
        arr=np.asarray([(d,v) for mod,d,v in daily_rows if mod==name],object)
        ci[name]=sharpen_ci(arr,ew_day,rep=700)
    atomic_json(out/'bootstrap_delta_sharpe_vs_EW.json',ci)
    summary=dict(comparison=results,bootstrap_ci=ci,protocol=protocol)
    atomic_json(out/'summary.json',summary)
    try:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(11,5.5))
        for name in ('Quant11_EqualWeight','MLP','RandomForest','XGBoost','Evoformer'):
            xx=[(d,v) for mod,d,v in daily_rows if mod==name]
            ax.plot([d for d,v in xx],np.cumprod(1+np.array([v for d,v in xx])),label=name,lw=1.4)
        ax.set_title('Quant11 — equity fora da amostra (após custos)')
        ax.set_ylabel('Capital inicial = 1');ax.legend();ax.grid(alpha=.18)
        ax.xaxis.set_major_locator(plt.MaxNLocator(9));fig.autofmt_xdate(rotation=30)
        fig.tight_layout();fig.savefig(out/'equity_oos.png',dpi=150);plt.close(fig)
    except Exception as e:print('Plot skipped',e,file=sys.stderr)
    print('FINISHED',json.dumps([{k:r[k] for k in ('model','sharpe','cagr','annual_vol','max_dd')} for r in results],indent=2),flush=True)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/quant11_final')
    p.add_argument('--prices',default='data/quant11_prices.csv')
    a=p.parse_args();main(a.out,a.prices)
