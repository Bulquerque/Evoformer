"""Small v2.1 demonstration: internal-graph mutations on a held-out test."""
from pathlib import Path
import json
import numpy as np
from evoformer import GrowthConfig,MorphogenesisConfig,morphogenetic_search


def main():
    rng=np.random.default_rng(1618)
    X=rng.uniform(-2,2,(152,5))
    y=2*X[:,0]+np.sin(X[:,1]*X[:,2]*2.5)+rng.normal(0,.2,len(X))
    cfg=MorphogenesisConfig(
        growth=GrowthConfig(rounds=3,proposals_per_round=4,max_evaluations=7,
                            max_nodes=6,max_estimated_fits=80,n_folds=2,
                            bases=('ridge','tree','extra_tree'),random_state=16),
        arm='guided',cache=True,local_search=True,local_probability=1.,
        base_seed_pool=('ridge','tree'))
    # The search sees only the first 120 rows; the remaining 32 labels are
    # accessed only after selection and final model fit are complete.
    result=morphogenetic_search(X[:120],y[:120],config=cfg)
    rmse=float(np.sqrt(np.mean((result.model.predict(X[120:])-y[120:])**2)))
    folder=Path('results/v21');folder.mkdir(parents=True,exist_ok=True)
    content=result.to_dict();content['external_test_rmse']=rmse
    (folder/'diagnostic_demo.json').write_text(json.dumps(content,indent=2,ensure_ascii=False))
    print('external_test_RMSE',round(rmse,4),
          'evaluations',result.evaluated,
          'diagnostic_events',sum(r['status']=='diagnostic' for r in result.history),
          'local_fit_events',sum(r['status']=='ok' and
                           r.get('target_node') is not None for r in result.history),
          'selected_nodes',len(result.selected_spec.nodes))


if __name__=='__main__':
    main()
