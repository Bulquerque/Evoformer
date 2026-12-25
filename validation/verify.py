"""Compare a fresh run with the paper, excluding machine-dependent CPU time."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from .analyze import ROOT


def check(folder, stress):
    folder=Path(folder)
    paths=sorted((ROOT/'raw').glob('*.json'))
    if len(paths)!=90 or {p.name for p in paths}!={p.name for p in folder.glob('*.json')}:
        raise ValueError('Incomplete file set')
    for ref in paths:
        x=json.loads(ref.read_text())
        y=json.loads((folder/ref.name).read_text())
        if len(x)!=len(y):
            raise ValueError(ref.name)
        for a,b in zip(x,y):
            for key in ['task','arm','fold','n','graph','evaluated','positive','probes']:
                if a[key]!=b[key]:
                    raise ValueError((ref.name,key,a['arm']))
            for key in ['sse','sae']:
                np.testing.assert_allclose(a[key],b[key],rtol=1e-7)
    def read(path):
        return pd.read_csv(path).drop(columns='cpu').sort_values(['panel','task','fold','arm']).reset_index(drop=True)
    pd.testing.assert_frame_equal(read(ROOT/'stress.csv'),read(stress),rtol=1e-7,atol=1e-10)
    print('Verified 1710 main and 1395 additional evaluations, excluding CPU times.')


if __name__=='__main__':
    check(*sys.argv[1:])
