"""Quant11 Evoformer sensitivity: size ceilings, evaluation budgets, forest niche and forced effective graph size.

This study uses TRAIN for fitting and OPTIMIZER for reporting. It NEVER reads
OOS labels, balances or forecasts. Fixed portfolio mapping: .035/.85/.35.
The forced-size experiments are hand-designed DAGs, not search winners.
Run with: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -m examples.quant11_size_sensitivity
"""
from __future__ import annotations
import argparse,csv,json,time
from pathlib import Path
from itertools import product
import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from evoformer.finance import ASSETS,N_ASSETS,build_panel,partition,backtest,metrics
from evoformer import GrowthConfig,MorphogenesisConfig,morphogenetic_search
from evoformer.graph import GraphSpec,GraphNode,GraphModel

FROZEN_POLICY = (.035,.85,.35) # Original v3.0 Evoformer optimizer selection
TARGETS=('forward_return','forward_annual_vol','forward_annual_sharpe')
MAX_NODES=(2,3,5,8,12,16,24,32)
BUDGETS=(5,10,20,40)
SEEDS=(2026,2027,2028)
FORCED=(1,2,3,5,8,12,16)


def csvdump(path, rows):
    if not rows:return
    with open(path,'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def graph_size_spec(nodes):
    """Fixed heterogeneous DAG family, same structural budget across targets.

    Size 2 is a residual correction, >=3 a growing parallel mean ensemble;
    architecture changes are not isolated solely to node count. The tested
    size is the actual number of nodes, NOT a cap or learned optimum.
    """
    roots=[('ridge',{'alpha':10.}),('tree',{'max_depth':5,'min_samples_leaf':8}),
           ('extra_tree',{'max_depth':7,'min_samples_leaf':8}),
           ('hist_boost',{'max_iter':45,'max_leaf_nodes':11,'learning_rate':.08}),
           ('forest',{'n_estimators':48,'max_depth':7,'min_samples_leaf':8}),
           ('ridge',{'alpha':.1}),('extra_tree',{'max_depth':4,'min_samples_leaf':12}),
           ('tree',{'max_depth':3,'min_samples_leaf':12}),
           ('forest',{'n_estimators':48,'max_depth':5,'min_samples_leaf':12}),
           ('ridge',{'alpha':50.}),('hist_boost',{'max_iter':28,'max_leaf_nodes':7,'learning_rate':.08}),
           ('extra_tree',{'max_depth':9,'min_samples_leaf':6}),
           ('tree',{'max_depth':6,'min_samples_leaf':10}),
           ('forest',{'n_estimators':64,'max_depth':9,'min_samples_leaf':10}),
           ('ridge',{'alpha':1.})]
    if nodes==1:
        return GraphSpec((GraphNode('p0','base',kind='ridge',params={'alpha':10.}),),'p0')
    if nodes==2:
        return GraphSpec((GraphNode('p0','base',kind='ridge',params={'alpha':10.}),
                 GraphNode('out','residual',parents=('p0',),kind='tree',params={'max_depth':3,'min_samples_leaf':12})),'out')
    assert nodes in FORCED and nodes>=3
    bank=tuple(GraphNode('p'+str(j),'base',kind=roots[j][0],params=roots[j][1]) for j in range(nodes-1))
    return GraphSpec(bank+(GraphNode('out','mean',parents=tuple('p'+str(j) for j in range(nodes-1))),),'out')


def run(prices='data/quant11_prices.csv',out='results/quant11_size_sensitivity',quick=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    panel=build_panel(prices)
    tr,_=partition(panel,'train'); opt,periods=partition(panel,'optimizer')
    assert len(tr)%N_ASSETS==0 and len(opt)%N_ASSETS==0
    sc=StandardScaler().fit(panel.X[tr]); A=np.clip(sc.transform(panel.X[tr]),-10,10)
    B=np.clip(sc.transform(panel.X[opt]),-10,10)
    Y=panel.Y[tr]; yt=panel.Y[opt]
    seeds=SEEDS[:1] if quick else SEEDS
    sizes=MAX_NODES[:4] if quick else MAX_NODES
    budgets=BUDGETS[:2] if quick else BUDGETS
    forced=FORCED[:4] if quick else FORCED
    rows=[]; forecasts={}; specs={}
    plans=[]
    # Search budget/size grid isolates one variable while holding the other fixed.
    for n,seed in product(sizes,seeds):plans.append(('size_cap',n,12,seed,False))
    for evals,seed in product(budgets,seeds):plans.append(('search_budget',12,evals,seed,False))
    for seed in seeds[:2]:
        plans.extend([('forest_off',12,16,seed,False),('forest_on',12,16,seed,True)])
    if quick:plans=plans[:7]+plans[-2:]
    from collections import Counter
    for k,(family,nodes,evals,seed,use_forest) in enumerate(plans):
        b=('ridge','tree','extra_tree','hist_boost','forest') if use_forest else ('ridge','tree','extra_tree','hist_boost')
        conf=GrowthConfig(rounds=6,proposals_per_round=7,max_evaluations=evals,
                          max_nodes=nodes,max_estimated_fits=130,n_folds=2,
                          max_search_seconds=24,max_candidate_seconds=8,max_final_seconds=12,
                          random_state=seed,bases=b,split_strategy='chronological',
                          time_group_size=N_ASSETS,embargo_groups=1)
        mconf=MorphogenesisConfig(growth=conf,arm='guided',cache=True,diversity=True,
                    base_seed_pool=tuple(q for q in ('ridge','tree','extra_tree','forest') if q in b),
                    local_search=False)
        ps=[]; metas=[]; start=time.perf_counter()
        for i in range(3):
            y=Y[:,i];avg=float(y.mean());std=max(float(y.std()),1e-5)
            with threadpool_limits(limits=1):
                x=morphogenetic_search(A,(y-avg)/std,config=mconf)
                pred=np.asarray(x.model.predict(B))*std+avg
            ps.append(pred)
            meta=x.to_dict();graph=x.selected_spec
            metas.append(dict(target=TARGETS[i],actual_nodes=len(graph.nodes),
                actual_edges=sum(len(z.parents) for z in graph.nodes),
                root_kind=graph.nodes[0].kind, selected_graph=graph.to_dict(),
                evaluated=meta.get('evaluated'),stop=meta.get('stop')))
        predictions=np.column_stack(ps)
        days,weights,turn=backtest(panel,periods,predictions,FROZEN_POLICY)
        m=metrics(days)
        err=np.sqrt(np.mean((predictions-yt)**2,axis=0))
        record=dict(family=family,max_nodes=nodes,max_evaluations=evals,seed=seed,
           forest_enabled=use_forest,mean_actual_nodes=np.mean([t['actual_nodes'] for t in metas]),
           max_actual_nodes=max(t['actual_nodes'] for t in metas),
           actual_nodes_per_target='|'.join(str(t['actual_nodes']) for t in metas),
           root_kinds='|'.join(t['root_kind'] for t in metas),
           evals_completed='|'.join(str(t['evaluated']) for t in metas),
           seconds=round(time.perf_counter()-start,3),
           rmse_return=float(err[0]),rmse_vol=float(err[1]),rmse_sharpe=float(err[2]),
           sharpe_opt=float(m['sharpe']),cagr_opt=float(m['cagr']),
           vol_opt=float(m['annual_vol']),maxdd_opt=float(m['max_dd']),
           turnover_opt=float(sum(z[2] for z in turn)))
        rows.append(record);specs[f'{family}_n{nodes}_b{evals}_s{seed}']=metas
        csvdump(out/'search_grid.csv',rows)
        print(f'[{k+1}/{len(plans)}] {family} nodes<={nodes} ev={evals} seed={seed}: actual={record["actual_nodes_per_target"]}, Sharpe={record["sharpe_opt"]:.3f}, time={record["seconds"]}s',flush=True)
    (out/'selected_graphs.json').write_text(json.dumps(specs,indent=2,ensure_ascii=False))
    # Effective size, separately from search capacity: hand-crafted fixed DAGs.
    rows_fixed=[]
    for i,(n,seed) in enumerate(product(forced,seeds[:2])):
        start=time.perf_counter(); graph=graph_size_spec(n)
        ps=[]
        for j in range(3):
            y=Y[:,j];avg=float(y.mean());sd=max(float(y.std()),1e-5)
            with threadpool_limits(limits=1):
                model=GraphModel(graph,random_state=seed+23*j,n_folds=2)
                model.fit(A,(y-avg)/sd)
                ps.append(model.predict(B)*sd+avg)
        pred=np.column_stack(ps);days,_,turn=backtest(panel,periods,pred,FROZEN_POLICY)
        met=metrics(days);err=np.sqrt(np.mean((pred-yt)**2,axis=0))
        rec=dict(actual_nodes=n,seed=seed,seconds=round(time.perf_counter()-start,3),
                 rmse_return=float(err[0]),rmse_vol=float(err[1]),rmse_sharpe=float(err[2]),
                 sharpe_opt=float(met['sharpe']),cagr_opt=float(met['cagr']),
                 vol_opt=float(met['annual_vol']),maxdd_opt=float(met['max_dd']),
                 turnover_opt=float(sum(z[2] for z in turn)),graph_fingerprint=graph.fingerprint())
        rows_fixed.append(rec);csvdump(out/'forced_graph_sizes.csv',rows_fixed)
        print(f'FORCED [{i+1}/{len(forced)*2}] actual={n} seed={seed}: Sharpe={rec["sharpe_opt"]:.3f}, time={rec["seconds"]}s',flush=True)
    # Produce reproducible non-interactive plots, no posthoc OOS evaluation.
    try:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        f,axes=plt.subplots(1,2,figsize=(12,4.5))
        for ax,col,title in [(axes[0],'sharpe_opt','Sharpe no otimizador'),(axes[1],'mean_actual_nodes','Nos efetivamente selecionados')]:
            for typ,label in [('size_cap','Limite de nos (busca)'),('search_budget','Avaliacoes de busca')]:
                rr=[z for z in rows if z['family']==typ]
                kv=sorted(set(z['max_nodes'] if typ=='size_cap' else z['max_evaluations'] for z in rr))
                xx=[np.mean([z[col] for z in rr if (z['max_nodes'] if typ=='size_cap' else z['max_evaluations'])==v]) for v in kv]
                ax.plot(kv,xx,marker='o',label=label)
            ax.set_title(title);ax.set_xlabel('Capacidade ou orcamento');ax.grid(alpha=.2)
        axes[0].legend(fontsize=8);f.tight_layout();f.savefig(out/'sensitivity_search.png',dpi=160);plt.close(f)
        f,axes=plt.subplots(1,2,figsize=(12,4.5))
        for col,ax in [('sharpe_opt',axes[0]),('rmse_return',axes[1])]:
            nums=sorted(set(z['actual_nodes'] for z in rows_fixed))
            means=[np.mean([z[col] for z in rows_fixed if z['actual_nodes']==n]) for n in nums]
            ax.plot(nums,means,marker='o')
            ax.set_title('Sharpe otimizador' if col=='sharpe_opt' else 'RMSE retorno forward');ax.set_xlabel('Nos reais no DAG');ax.grid(alpha=.2)
        f.tight_layout();f.savefig(out/'sensitivity_effective_graph.png',dpi=160);plt.close(f)
    except Exception as e:print('Plot failed:',type(e).__name__,str(e),flush=True)
    summary={
      'protocol':'TRAIN fit, OPTIMIZER evaluation only; no OOS access; 3 targets, 11 assets, fixed policy',
      'n_search_experiments':len(rows), 'n_forced_experiments':len(rows_fixed),
      'n_trained_target_models':3*(len(rows)+len(rows_fixed)),
      'search_cap_means':{str(n):{'sharpe':float(np.mean([r['sharpe_opt'] for r in rows if r['family']=='size_cap' and r['max_nodes']==n])),
                                 'actual_nodes':float(np.mean([r['mean_actual_nodes'] for r in rows if r['family']=='size_cap' and r['max_nodes']==n]))}
                            for n in sizes},
      'forced_means':{str(n):{'sharpe':float(np.mean([r['sharpe_opt'] for r in rows_fixed if r['actual_nodes']==n])),
                              'rmse_return':float(np.mean([r['rmse_return'] for r in rows_fixed if r['actual_nodes']==n]))}
                      for n in forced},
      'forest_opt':{typ:{'sharpe':float(np.mean([r['sharpe_opt'] for r in rows if r['family']==typ])),
                         'actual_nodes':float(np.mean([r['mean_actual_nodes'] for r in rows if r['family']==typ]))}
                     for typ in ('forest_off','forest_on')},
      'limitations':['Only a historical optimizer window; not a fresh out-of-sample result',
             'Changing max_nodes does not force the search to select more nodes',
             'Fixed effective-size DAGs are illustrative manual architectures, not optimized Evoformer',
             'Hyperparameter search across many size points induces multiplicity: no significance claims',
             'Some train-internal ancestor OOF crossfits are IID instead of strictly causal',
             'Fixed future Sharpe labels are highly noisy; paired monthly inference recommended']}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    print('SUMMARY',json.dumps({k:v for k,v in summary.items() if k not in ('forced_means','search_cap_means')},ensure_ascii=False,indent=2),flush=True)
    return summary

if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('--prices',default='data/quant11_prices.csv');pa.add_argument('--out',default='results/quant11_size_sensitivity');pa.add_argument('--quick',action='store_true')
    z=pa.parse_args();run(z.prices,z.out,z.quick)
