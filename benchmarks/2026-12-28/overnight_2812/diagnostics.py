"""Descriptive receipt diagnostics. Test outcomes not used to tune any policy."""
import argparse,gzip,json,math
from pathlib import Path
import numpy as np,pandas as pd
ap=argparse.ArgumentParser();ap.add_argument('panel',type=Path);ap.add_argument('output',type=Path);args=ap.parse_args()
args.output.mkdir(parents=True,exist_ok=True)
records=[];trans=[]
for p in sorted((args.panel/'raw').glob('*.json.gz')):
 j=json.loads(gzip.decompress(p.read_bytes()))
 if j['status']!='ok' or not j['rows']:continue
 x=j['rows'][0];t=j['trace'];w=[e for e in t if e['winner_accepted']];decs=[e['decision'] for e in t if isinstance(e.get('decision'),dict)]
 r={k:x[k] for k in ['task','fold','rep','arm']}
 r.update(cpu=j['spent'],events=len(t),accepted=len(w),last_winner=max(e['elapsed'] for e in w),decisions=len(decs),credit=sum(bool(e.get('credit')) for e in decs),gate=sum(bool(e.get('gate')) for e in decs),warmup=sum(bool(e.get('warmup')) for e in decs),diagnostics=sum(bool(e.get('diagnostic_used')) for e in t),context=sum(bool(e.get('contextual_route')) for e in t),reject=len(j['reject']),exceeds_180=j['spent']>180,eligible180=sum(e['elapsed']<=180 for e in t))
 for b in [10.,30.,90.,180.]:
  prior=[e for e in w if e['elapsed']<=b]
  if prior:
   r['last_ready_'+str(int(b))]=prior[-1]['elapsed']
   r['nodes_'+str(int(b))]=prior[-1].get('nodes',np.nan)
 records.append(r)
 z=sorted(j['rows'],key=lambda a:a['budget'])
 for a,b in zip(z,z[1:]):
  if a['sse']<=0:continue
  trans.append(dict(task=x['task'],fold=x['fold'],rep=x['rep'],arm=x['arm'],from_budget=a['budget'],to_budget=b['budget'],rmse_ratio=math.sqrt(b['sse']/a['sse']),same_winner=a['ready']==b['ready']))
d=pd.DataFrame(records);d.to_csv(args.output/'trace_diagnostics.csv',index=False)
if d.empty:raise SystemExit('No valid trajectories')
s=d.groupby('arm').agg(n=('cpu','size'),cpu_median=('cpu','median'),cpu_min=('cpu','min'),cpu_max=('cpu','max'),candidate_median=('events','median'),winner_updates_median=('accepted','median'),last_winner_median=('last_winner','median'),over_180=('exceeds_180','sum'),decisions=('decisions','sum'),credit=('credit','sum'),gate=('gate','sum'),warmup=('warmup','sum'),diagnostic_candidates=('diagnostics','sum'),context_candidates=('context','sum'),errors=('reject','sum')).reset_index()
s.to_csv(args.output/'trace_summary.csv',index=False)
t=pd.DataFrame(trans);t.to_csv(args.output/'budget_transitions.csv',index=False)
if not t.empty:
 # Restrict transitions to cell pairs with all three arms observed.
 ids=['task','fold','rep','from_budget','to_budget'];mask=t.groupby(ids).arm.nunique().eq(3)
 k=t.merge(mask[mask].rename('complete').reset_index(),on=ids)
 k['improved']=k.rmse_ratio<1;k['worse']=k.rmse_ratio>1
 a=k.groupby(['arm','from_budget','to_budget']).agg(paired_cells=('rmse_ratio','size'),improved=('improved','sum'),worse=('worse','sum'),unchanged_winner=('same_winner','sum'),median_ratio=('rmse_ratio','median')).reset_index()
 a.to_csv(args.output/'paired_budget_transitions.csv',index=False)
 print(a.to_string(index=False))
print(s.to_string(index=False))
