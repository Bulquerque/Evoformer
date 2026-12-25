"""One-at-a-time forward additions, tested on meta-screen only.

Baseline-only screens nominate a first change. Subsequent steps must beat
CURRENT incumbent with identical splits and budgets. Preregistered bundles
are an additional interaction diagnostic, not a substitute for forward checks.
An optional independent-seed evaluation happens only after all choices freeze.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd

from examples.iterative_paperlab_v25 import (VARIANTS,SINGLES,
    merge_strict,run_case,summarized,append_row,TASKS)

def forward(folder, *, heldout_seeds=(83,97), maximum_additions=3):
    folder=Path(folder)
    protocol=json.loads((folder/'preregistration.json').read_text())
    tasks=tuple(protocol['tasks']);seeds=tuple(protocol['seeds']);evals=int(protocol['evals'])
    d=pd.read_csv(folder/'raw.csv')
    base_stats={k:summarized(d[d.stage=='screen'],k) for k in SINGLES}
    first=sorted((k for k,v in base_stats.items() if v.get('accept')),
                 key=lambda k:base_stats[k]['relative_rmse'])
    accepted=[]
    if first:
        accepted.append(first[0]);current=first[0];params=dict(SINGLES[current])
    else: current='baseline';params={}
    steps=[{'step':0,'incumbent':current,'chosen':first[0] if first else None,
            'reason':'first intervention meets screen gate' if first else 'no single clears gate'}]
    forward_log=folder/'forward_raw.csv'
    local_rows=(pd.read_csv(forward_log).to_dict('records') if forward_log.exists() else [])
    recorded={(x['task'],int(x['seed']),x['stage'],x['variant']) for x in local_rows}
    # All proposals for a step are evaluated, even if a previous candidate looks
    # good: avoids order-dependent optimistic adoption.
    for depth in range(1,maximum_additions):
        proposals=[]
        for name,settings in SINGLES.items():
            if name in accepted:continue
            try:merged=merge_strict(params,settings)
            except ValueError:continue
            if merged==params:continue
            combo=f'STEP{depth}_{name}'
            VARIANTS[combo]=merged
            proposals.append((combo,name))
        if not proposals:break
        for task in tasks:
          for seed in seeds:
            for combo,paper in proposals:
              if (task,seed,'screen',combo) in recorded: continue
              try:row=run_case(task,seed,combo,'screen',evals)
              except Exception as e:
                row=dict(task=task,seed=seed,stage='screen',variant=combo,rmse=float('nan'),
                 tail_rmse=float('nan'),wall=float('nan'),cpu=float('nan'),evals=0,
                 nodes=float('nan'),graph_hash='',n_train=0,n_holdout=0,
                 status='failed',error=f'{type(e).__name__}: {e}'[:300])
              append_row(forward_log,row);local_rows.append(row)
            print('FORWARD',depth,task,seed,'done',flush=True)
        d2=pd.concat([d[d.stage=='screen'],pd.DataFrame(local_rows)],ignore_index=True)
        scores={combo:summarized(d2[d2.status=='ok'],combo,incumbent=current)
                for combo,_ in proposals}
        improved=[x for x in scores if scores[x].get('accept')]
        candidate=min(improved,key=lambda x:scores[x]['relative_rmse']) if improved else None
        details={combo:{'paper':paper,**scores[combo]} for combo,paper in proposals}
        steps.append({'step':depth,'incumbent_before':current,'candidates':details,
                      'chosen':candidate})
        if candidate is None:break
        chosen_name=next(paper for combo,paper in proposals if combo==candidate)
        accepted.append(chosen_name);current=candidate;params=dict(VARIANTS[current])
    # Fresh seeds do NOT establish independent task families: this is a cautious
    # replication of the previously published families, not a universal proof.
    ext_path=folder/'forward_external_raw.csv'
    external_rows=(pd.read_csv(ext_path).to_dict('records') if ext_path.exists() else [])
    recorded_ext={(x['task'],int(x['seed']),x['stage'],x['variant']) for x in external_rows}
    final_names=['baseline','A06_random_control']
    if current not in final_names:final_names.append(current)
    for task in tasks:
      for seed in heldout_seeds:
        for variant in final_names:
            if (task,seed,'external',variant) in recorded_ext: continue
            try:row=run_case(task,seed,variant,'external',evals)
            except Exception as e:
                row=dict(task=task,seed=seed,stage='external',variant=variant,rmse=float('nan'),
                  tail_rmse=float('nan'),wall=float('nan'),cpu=float('nan'),evals=0,
                  nodes=float('nan'),graph_hash='',n_train=0,n_holdout=0,
                  status='failed',error=f'{type(e).__name__}: {e}'[:300])
            append_row(ext_path,row);external_rows.append(row)
        print('FINAL',task,seed,'done',flush=True)
    de=pd.DataFrame(external_rows)
    result={'accepted_components':accepted,'frozen_final_name':current,
        'frozen_final_config':params,'steps':steps,
        'fresh_seed_external':{v:summarized(de[de.status=='ok'],v) for v in final_names if v!='baseline'},
        'limitations':['Seed changes are not new task families or new real datasets',
           'All forward acceptance used the same meta-screening holdout, subject to adaptive overfit',
           'Previously viewed original external seed results are not used in forward selection',
           'Paper-inspired knobs are not full source-paper implementations',
           'Hard deadline not applied to in-process research comparisons']}
    (folder/'forward_analysis.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print('FROZEN',current,accepted,flush=True)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--folder',default='results/v25_iterative')
    ap.add_argument('--heldout-seeds',nargs='+',type=int,default=[83,97])
    ap.add_argument('--max-additions',type=int,default=3)
    args=ap.parse_args()
    forward(args.folder,heldout_seeds=tuple(args.heldout_seeds),maximum_additions=args.max_additions)
