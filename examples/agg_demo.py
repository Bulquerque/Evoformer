"""Run from the repository root: python examples/agg_demo.py"""
from pathlib import Path
import json
import numpy as np
from sklearn.datasets import make_friedman1
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

from evoformer import GrowthConfig, grow_graph


def main():
    X,y=make_friedman1(n_samples=320,n_features=8,noise=1,random_state=3)
    Xtr,Xtest,ytr,ytest=train_test_split(X,y,test_size=.25,random_state=10)
    cfg=GrowthConfig(random_state=10,rounds=2,proposals_per_round=4,
                     max_evaluations=4,max_nodes=5,max_estimated_fits=14,
                     max_search_seconds=15,n_folds=2,pilot_fraction=1.,
                     bases=('ridge','tree','extra_tree','mlp'))
    result=grow_graph(Xtr,ytr,config=cfg,arm='guided')
    rmse=float(np.sqrt(mean_squared_error(ytest,result.model.predict(Xtest))))
    print(f'External RMSE: {rmse:.4f} | nodes={len(result.selected_spec.nodes)}')
    for row in result.rounds:
        print(f"Round {row['round']} | nodes={row['champion_nodes']} | validation={row['champion_validation_rmse']:.4f} | changed={row['improved']}")
    path=Path('results/agg_demo.json');path.parent.mkdir(exist_ok=True,parents=True)
    payload=result.to_dict();payload['external_test_rmse']=rmse
    path.write_text(json.dumps(payload,indent=2),encoding='utf8')
    print('Saved:',path)


if __name__=='__main__':main()
