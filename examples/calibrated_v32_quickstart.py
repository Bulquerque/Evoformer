"""Runnable toy example for the experimental v3.2 calibration path."""
import numpy as np
from evoformer import GrowthConfig, calibrated_morphogenesis_config, morphogenetic_search

rng=np.random.default_rng(20261107)
X=rng.normal(size=(160,8))
y=1.2*X[:,0]+0.8*X[:,1]*X[:,2]+.4*rng.normal(size=160)
growth=GrowthConfig(rounds=6,proposals_per_round=6,max_evaluations=14,
                    max_nodes=6,n_folds=2,max_estimated_fits=60,
                    random_state=23,bases=('ridge','tree','extra_tree'))
cfg=calibrated_morphogenesis_config(growth=growth)
out=morphogenetic_search(X[:120],y[:120],config=cfg)
pred=out.model.predict(X[120:]);rmse=float(np.sqrt(np.mean((pred-y[120:])**2)))
print({'rmse_example':rmse,'evaluations':out.evaluated,
       'calibration_rounds':sum(h.get('status')=='diagnostic_calibration' for h in out.history),
       'selected_graph':out.selected_spec.fingerprint()})
