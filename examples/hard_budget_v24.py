"""Run under main guard. Demonstrates enforced worker termination and success."""
import json
from pathlib import Path
import numpy as np
from evoformer import GrowthConfig,MorphogenesisConfig
from evoformer.isolation import ResourceLimits
from evoformer.hard_budget import morphogenetic_search_isolated,SearchBudgetExceeded


def run(out='results/v24/hard_budget_demo.json'):
    rng=np.random.default_rng(987)
    X=rng.normal(size=(122,5))
    y=2*X[:,0]-1.5*X[:,1]+rng.normal(0,.1,size=len(X))
    cfg=MorphogenesisConfig(growth=GrowthConfig(
       rounds=2,proposals_per_round=3,max_evaluations=4,
       max_nodes=4,max_estimated_fits=16,n_folds=2,
       max_search_seconds=25,random_state=9,
       bases=('ridge','tree','extra_tree')),
       arm='random',cache=True,base_seed_pool=('ridge','tree'))
    report={}
    for name,seconds in [('enforced_timeout',.015),('successful_search',20.)]:
        try:
            outcome,limits=morphogenetic_search_isolated(
                X,y,config=cfg,
                limits=ResourceLimits(seconds=seconds,rss_mib=1536,poll_seconds=.01))
            report[name]={'status':'ok','metrics':limits.to_dict(),
                          'evaluated':outcome.evaluated,
                          'selected_hash':outcome.selected_spec.fingerprint()}
        except SearchBudgetExceeded as err:
            report[name]={'status':err.status,'message':str(err)}
    path=Path(out);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    print(json.dumps(run(),indent=2))
