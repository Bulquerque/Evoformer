"""Sequential paper-inspired interventions with paired, leakage-separated gates.

Scientific caveats:
  * This is a prototype test bed, not a reproduction of the 40 papers.
  * Screening holdout (within historical development set) is different from
    the final external test; only chosen interventions get final-test scores.
  * Selection is adaptive over the screening holdout. External test MUST NOT
    be used again to choose a second winner.
  * Repeated seeds within a task are NOT independent datasets.
  * Equal full candidate evaluations, NOT equal total CPU.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import csv
import json
import math
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from evoformer import GrowthConfig, MorphogenesisConfig, morphogenetic_search
from examples.benchmark_v2 import make_problem

# All knobs use a clean v2.5 baseline unless specified; names do NOT imply
# that a complete algorithm from the cited paper has been implemented.
BASELINE={}
SINGLES={
 'A06_random_control': {'arm':'random'},
 'A07_archive_off': {'diversity':False},
 'A07_niches_wide': {'min_functional_distance':.15},
 'A08_pareto_parent_proxy': {'pareto_parent_sampling':True},
 'A08_latency_aware': {'objective_latency':.01},
 'A14_complexity_off': {'objective_complexity':0.},
 'A14_complexity_stronger': {'objective_complexity':.02},
 'A20_terrain_control': {'arm':'terrain'},
 'B02_bandit_off': {'use_mutation_bandit':False},
 'B02_contextual_on': {'contextual_override_probability':.3},
 'B02_more_explore': {'exploration_probability':.6},
 'B03_retrain_stability': {'stability_repeats':1,'stability_weight':.2},
 'B04_more_novelty': {'min_functional_distance':.1},
 'B09_local_growth': {'local_search':True,'local_probability':.6},
 'C01_no_cache_correctness': {'cache':False},
 'C03_tail_cvar_proxy': {'tail_risk_weight':.25,'tail_fraction':.2},
 'C05_paired_selection_gate': {'selection_gate':'paired_se','gate_strength':.75},
 'C07_local_credit_proxy': {'local_search':True,'local_site_strategy':'credit'},
}
# Preregistered complementary packages: test against BOTH components, not
# merely against baseline. Neither result permits global claims.
BUNDLES={
 'PAIR_tail_and_gate': ('C03_tail_cvar_proxy','C05_paired_selection_gate'),
 'PAIR_local_and_archive': ('B09_local_growth','A07_niches_wide'),
 'PAIR_bandit_and_explore': ('B02_bandit_off','B02_more_explore'),
 'PAIR_stability_and_gate': ('B03_retrain_stability','C05_paired_selection_gate'),
 'PAIR_local_and_credit': ('B09_local_growth','C07_local_credit_proxy'),
}

def merge_strict(a,b):
    v=dict(a)
    for k, val in b.items():
        if k in v and v[k]!=val: raise ValueError(f'Conflicting bundle knob {k}')
        v[k]=val
    return v

VARIANTS={'baseline':BASELINE, **SINGLES}
for package,(a,b) in BUNDLES.items():VARIANTS[package]=merge_strict(SINGLES[a],SINGLES[b])

TASKS=('linear','piecewise','interactions','smooth','shift','diabetes','engel')

def case_data(task,seed):
    if task in ('linear','piecewise','interactions','smooth','shift'):
        return make_problem(task,seed)
    from examples.benchmark_real_v22 import data
    return data(task,seed)

def metrics(y,p):
    err=(np.asarray(y,dtype=float)-np.asarray(p,dtype=float))**2
    n=max(1,int(math.ceil(.2*len(err))))
    return float(np.sqrt(np.mean(err))),float(np.sqrt(np.mean(np.partition(err,-n)[-n:])))

def run_case(task,seed,variant,stage,evals=7):
    X,y,Xt,yt=case_data(task,seed)
    if stage=='screen':
        # The meta-screening holdout is never passed to the Evoformer search API.
        idx_i,idx_o=train_test_split(np.arange(len(y)),test_size=.25,
                                       random_state=901+seed,shuffle=True)
        Xa,ya=X[idx_i],y[idx_i];Xh,yh=X[idx_o],y[idx_o]
    elif stage=='external':
        Xa,ya=X,y; Xh,yh=Xt,yt
    else:raise ValueError('Invalid stage')
    g=GrowthConfig(rounds=3,proposals_per_round=4,max_evaluations=evals,
           max_nodes=6,max_estimated_fits=30,n_folds=2,max_search_seconds=18,
           random_state=seed,bases=('ridge','tree','extra_tree','hist_boost'))
    cfg=MorphogenesisConfig(growth=g,base_seed_pool=('ridge','tree','extra_tree'),**VARIANTS[variant])
    t=time.perf_counter();c=time.process_time()
    with warnings.catch_warnings(),threadpool_limits(limits=1):
        warnings.simplefilter('ignore',UserWarning)
        result=morphogenetic_search(Xa,ya,config=cfg)
        pred=result.model.predict(Xh)
    rmse,tail=metrics(yh,pred)
    return dict(task=task,seed=seed,stage=stage,variant=variant,rmse=rmse,tail_rmse=tail,
         wall=time.perf_counter()-t,cpu=time.process_time()-c,
         evals=result.evaluated,nodes=len(result.selected_spec.ancestors(result.selected_spec.output).nodes),
         graph_hash=result.selected_spec.fingerprint(),n_train=len(ya),n_holdout=len(yh),status='ok',error='')

def summarized(d,candidate,incumbent='baseline'):
    p=d.pivot_table(index=['task','seed'],columns='variant',values=['rmse','cpu'],aggfunc='first')
    if ('rmse',candidate) not in p or ('rmse',incumbent) not in p:
        return dict(valid=False,reason='missing_pairs')
    try:
        z=(p['rmse',candidate]/p['rmse',incumbent]).replace([np.inf,-np.inf],np.nan).dropna()
        cpu=(p['cpu',candidate]/p['cpu',incumbent]).replace([np.inf,-np.inf],np.nan).dropna()
        if not len(z) or z.index.size!=p.index.size or not np.isfinite(z).all():return dict(valid=False,reason='missing_pairs')
        # Independent unit is DATASET/FAMILY, not train/test seed.
        family=np.log(z).groupby(level='task').mean()
        per_task=dict(zip(family.index,np.exp(family.to_numpy()).round(5).tolist()))
        ratio=float(np.exp(family.mean()))
        cpu_ratio=float(np.exp(np.log(cpu).groupby(level='task').mean().mean()))
        # This gate is intentionally conservative and exploratory; no p-values.
        return dict(valid=True,relative_rmse=ratio,relative_cpu=cpu_ratio,
            n_tasks=len(family),n_pairs=len(z),better_tasks=int((family<0).sum()),
            max_worse_ratio=float(np.exp(family.max())),per_task=per_task,
            accept=bool(ratio<=.99 and int((family<0).sum())>=4 and
                np.exp(family.max())<=1.10 and cpu_ratio<=1.50))
    except (KeyError,ValueError) as e:return dict(valid=False,reason=str(e))

def score(d,mode='screen'):
    d=d[(d.stage==mode)&(d.status=='ok')]
    return {name:summarized(d,name) for name in VARIANTS if name!='baseline'}

def catalog_40(source_path,output):
    records=list(csv.DictReader(open(source_path,encoding='utf-8')))
    if len(records)!=40 or len({r['id'] for r in records})!=40:
        raise RuntimeError('Expected exactly 40 distinct papers')
    tests_by_paper={paper:[k for k in SINGLES if k.startswith(paper+'_')] for paper in {r['id'] for r in records}}
    # Per-paper prerequisite is an explicit singular experiment proposal even
    # when it cannot yet be executed on this code base.
    out=[]
    for r in records:
        trials=tests_by_paper[r['id']]
        out.append({**r,'teste_singular_planejado':r['teste_teorico'],
            'variante_executavel':trials,
            'situacao_v25':('ablation_executavel' if trials else 'aguardando_implementacao_ou_teste_invariante'),
            'reproducao_integral_paper':False})
    Path(output).write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
    return out

def append_row(path,row):
    with open(path,'a',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['task','seed','stage','variant','rmse','tail_rmse','wall','cpu','evals','nodes','graph_hash','n_train','n_holdout','status','error'])
        if f.tell()==0:writer.writeheader()
        writer.writerow(row)

def run(out='results/v25_iterative',seeds=(7,17),tasks=TASKS,evals=7,catalog=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if catalog:catalog_40(catalog,out/'paper_catalog_40.json')
    config={'tasks':list(tasks),'seeds':list(seeds),'evals':evals,
      'single_ablations':SINGLES,'bundles':BUNDLES,'acceptance':{'geometric_gain_at_least':'1%',
        'improved_independent_families_at_least':4,'max_task_deterioration':'10%',
        'max_cpu_ratio':1.50},
      'two_holdouts':'Evoformer internal selection, plus separate screen; final external test sealed until after screen selection',
      'disclaimer':'Only paper-inspired proxies; adaptive screen causes selection optimism; external is touched once; not 40 full papers; no CPU-matched search'}
    (out/'preregistration.json').write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf-8')
    raw=out/'raw.csv'; rows=pd.read_csv(raw).to_dict('records') if raw.exists() else []
    done={(x['task'],int(x['seed']),x['stage'],x['variant']) for x in rows}
    # All ablations are executed on the same development/meta split. External
    # outcomes are unavailable and never used for intervention selection.
    for task in tasks:
      for seed in seeds:
       for variant in VARIANTS:
        key=(task,seed,'screen',variant)
        if key in done:continue
        try: row=run_case(task,seed,variant,'screen',evals)
        except Exception as e:
         row=dict(task=task,seed=seed,stage='screen',variant=variant,rmse=np.nan,
           tail_rmse=np.nan,wall=np.nan,cpu=np.nan,evals=0,nodes=np.nan,
           graph_hash='',n_train=0,n_holdout=0,status='failed',error=f'{type(e).__name__}: {e}'[:300])
        append_row(raw,row);rows.append(row)
       print('SCREEN',task,seed,'done',flush=True)
    d=pd.DataFrame(rows)
    singles={k:summarized(d[d.stage=='screen'],k) for k in SINGLES}
    bundles={k:summarized(d[d.stage=='screen'],k) for k in BUNDLES}
    combo_synergy={}
    for k,(a,b) in BUNDLES.items():
        # Ratios <1 mean the bundle beats the better independent component.
        b0=summarized(d[d.stage=='screen'],k)
        aa=summarized(d[d.stage=='screen'],k,incumbent=a)
        bb=summarized(d[d.stage=='screen'],k,incumbent=b)
        combo_synergy[k]={ 'relative_to_a':aa,'relative_to_b':bb,
           'beats_both_components':bool(aa.get('valid') and bb.get('valid') and
             aa['relative_rmse']<.995 and bb['relative_rmse']<.995)}
    # A strategy that adds a candidate just because it is better than a poor
    # prior ablation is invalid. Here each candidate must improve over clean baseline.
    accepted=[k for k,v in singles.items() if v.get('accept')]
    accepted_bundles=[k for k,v in bundles.items() if v.get('accept') and combo_synergy[k]['beats_both_components']]
    ranking=sorted(accepted+accepted_bundles,key=lambda k:(singles if k in singles else bundles)[k]['relative_rmse'])
    chosen=ranking[0] if ranking else 'baseline'
    # External test is accessed only NOW, for the fixed selection and fixed
    # comparators; no further tuning or second winner selection is allowed.
    final_set=['baseline','A06_random_control'] + ([chosen] if chosen not in ('baseline','A06_random_control') else [])
    for task in tasks:
      for seed in seeds:
       for name in final_set:
        key=(task,seed,'external',name)
        if key in done:continue
        try:row=run_case(task,seed,name,'external',evals)
        except Exception as e:
         row=dict(task=task,seed=seed,stage='external',variant=name,rmse=np.nan,
           tail_rmse=np.nan,wall=np.nan,cpu=np.nan,evals=0,nodes=np.nan,
           graph_hash='',n_train=0,n_holdout=0,status='failed',error=f'{type(e).__name__}: {e}'[:300])
        append_row(raw,row);rows.append(row)
       print('EXTERNAL',task,seed,'done',flush=True)
    d=pd.DataFrame(rows)
    external={k:summarized(d[d.stage=='external'],k) for k in final_set if k!='baseline'}
    report=dict(screening={'singles':singles,'bundles':bundles,'synergy':combo_synergy},
       decision={'accepted_singles':accepted,'accepted_bundles':accepted_bundles,'chosen_before_test':chosen,
                 'screening_tested_variants':len(VARIANTS)},
       external=external,papers_with_runnable_proxy=len({k.split('_')[0] for k in SINGLES}),
       papers_without_v25_singular_performance_run=40-len({k.split('_')[0] for k in SINGLES}),
       note='Descriptive only. External test observed once; do not iterate on it in subsequent versions.')
    (out/'analysis.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    pd.DataFrame([{'variant':k,**{j:v for j,v in s.items() if j!='per_task'}} for k,s in singles.items()]).to_csv(out/'singles_summary.csv',index=False)
    pd.DataFrame([{'variant':k,**{j:v for j,v in s.items() if j!='per_task'}} for k,s in bundles.items()]).to_csv(out/'bundles_summary.csv',index=False)
    print('CHOICE',chosen,'accepted',len(accepted),'bundles',len(accepted_bundles),flush=True)
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='results/v25_iterative')
    ap.add_argument('--tasks',nargs='+',default=list(TASKS),choices=TASKS)
    ap.add_argument('--seeds',nargs='+',type=int,default=[7,17])
    ap.add_argument('--evals',type=int,default=7)
    ap.add_argument('--catalog',default='docs/paper_catalog_40_original.csv')
    args=ap.parse_args()
    run(args.out,tuple(args.seeds),tuple(args.tasks),args.evals,args.catalog)
