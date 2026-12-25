from sklearn.datasets import make_regression
from evoformer import GrowthConfig,grow_graph

def main():
    X,y=make_regression(n_samples=110,n_features=4,random_state=9)
    cfg=GrowthConfig(rounds=1,proposals_per_round=2,max_evaluations=2,
                     max_nodes=4,max_estimated_fits=10,isolated=True,start_method='spawn',
                     max_candidate_seconds=9,max_final_seconds=10,random_state=17,
                     pilot_fraction=1.,bases=('ridge','tree'),max_search_seconds=30)
    out=grow_graph(X,y,config=cfg,arm='guided')
    print(out.stopped_reason,'predict_shape',out.model.predict(X[:5]).shape,
          'fits',out.full_evaluations,'final seconds',round(out.final_fit_seconds,3))

if __name__=='__main__':main()
