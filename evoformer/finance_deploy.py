"""Load trusted locally saved Quant11 model artifacts for 3-target predictions.

WARNING: joblib is pickle-based; do not load untrusted model files.
"""
from pathlib import Path
import numpy as np
TARGETS=('forward_return','forward_annual_vol','forward_annual_sharpe')

def forecast_from_saved(model_dir,X):
    import joblib
    model_dir=Path(model_dir)
    X=np.asarray(X,float)
    if X.ndim!=2 or not np.isfinite(X).all():raise ValueError('Expected finite feature matrix')
    predictions=[]
    for name in TARGETS:
        obj=joblib.load(model_dir/(name+'.joblib'))
        if obj['target_name']!=name:raise ValueError('Wrong target artifact')
        Z=np.clip(obj['scaler'].transform(X),-10,10)
        predictions.append(np.asarray(obj['model'].predict(Z),float)*obj['target_sd']+obj['target_mean'])
    return np.column_stack(predictions)
