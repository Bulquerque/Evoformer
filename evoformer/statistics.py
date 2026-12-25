"""Dataset-level paired evidence; independent datasets are the unit of inference.

Repeat seeds are averaged within a dataset before bootstrap, preventing
pseudo-replication from treating seeds as independent scientific tasks.
"""
from __future__ import annotations

import numpy as np


def paired_dataset_summary(dataset_differences: dict[str,list[float]], *,
                           bootstrap=2000, random_state=42):
    """Negative difference means the experimental method performed better.

    Inputs should be comparable normalized losses for each independent dataset.
    Returns descriptive uncertainty; under 10 independent datasets we flag it
    exploratory rather than relying on a fragile significance claim.
    """
    if not dataset_differences or bootstrap < 100:
        raise ValueError('Need nonempty dataset collection and >=100 bootstrap iterations')
    means={}
    for name,values in dataset_differences.items():
        z=np.asarray(values,dtype=float)
        if not name or z.ndim!=1 or not len(z) or not np.isfinite(z).all():
            raise ValueError('Each dataset needs at least one finite paired difference')
        means[str(name)]=float(np.mean(z))
    ds=np.asarray(list(means.values()))
    rng=np.random.default_rng(random_state)
    sample=rng.choice(ds,size=(bootstrap,len(ds)),replace=True).mean(axis=1)
    lo,hi=np.quantile(sample,[.025,.975])
    return {'n_independent_datasets':len(ds),'n_total_seed_pairs':sum(len(v) for v in dataset_differences.values()),
            'average_difference':float(ds.mean()),'per_dataset_mean_difference':means,
            'bootstrap_95_percentile':{'lower':float(lo),'upper':float(hi)},
            'n_improved_datasets':int((ds < 0).sum()),
            'n_worse_datasets':int((ds > 0).sum()),'n_tied_datasets':int((ds == 0).sum()),
            'inference_status':'exploratory_too_few_datasets' if len(ds)<10 else 'descriptive_bootstrap_only',
            'note':'Bootstrap assumes datasets are independent; no causal or SOTA claim.'}


__all__=['paired_dataset_summary']
