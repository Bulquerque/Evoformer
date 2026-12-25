"""Reproducible leak-aware validation for IID, grouped and time-ordered data."""
from dataclasses import dataclass
import hashlib
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, KFold, GroupKFold, TimeSeriesSplit, train_test_split


@dataclass(frozen=True)
class ValidationSpec:
    mode: str = "iid"  # iid, group, time
    fraction: float = .25
    random_state: int = 42
    embargo: int = 0  # number of training rows removed immediately before time validation

    def __post_init__(self):
        if self.mode not in ("iid", "group", "time"):
            raise ValueError("mode must be iid/group/time")
        if not 0.1 <= self.fraction <= .5 or self.embargo < 0:
            raise ValueError("Invalid holdout fraction or embargo")


def holdout_indices(n: int, spec: ValidationSpec, groups=None):
    if n < 16:
        raise ValueError("At least 16 rows required")
    ix = np.arange(n)
    if spec.mode == "iid":
        tr, va = train_test_split(ix, test_size=spec.fraction, random_state=spec.random_state)
    elif spec.mode == "group":
        groups = _validated_groups(n, groups)
        if len(np.unique(groups)) < 3:
            raise ValueError("Need >=3 groups for grouped holdout")
        tr, va = next(GroupShuffleSplit(n_splits=1, test_size=spec.fraction,
                                        random_state=spec.random_state).split(ix, groups=groups))
    else:
        nv = max(1, int(np.ceil(n*spec.fraction)))
        start = n - nv
        tr, va = ix[:start-spec.embargo], ix[start:]
    if len(tr) < 6 or len(va) < 2:
        raise ValueError("Split is too small after embargo/groups")
    if spec.mode == "group" and np.intersect1d(groups[tr], groups[va]).size:
        raise AssertionError("Group leakage")
    if spec.mode == "time" and tr.max() + spec.embargo >= va.min():
        raise AssertionError("Chronological embargo violated")
    return np.asarray(tr), np.asarray(va)


def crossval_indices(n: int, spec: ValidationSpec, n_splits=3, groups=None):
    ix = np.arange(n)
    if spec.mode == "iid":
        splits = KFold(n_splits=n_splits, shuffle=True, random_state=spec.random_state).split(ix)
    elif spec.mode == "group":
        groups = _validated_groups(n, groups)
        if len(np.unique(groups)) < n_splits:
            raise ValueError("Insufficient groups for cross-validation")
        splits = GroupKFold(n_splits=n_splits).split(ix, groups=groups)
    else:
        splits = TimeSeriesSplit(n_splits=n_splits, gap=spec.embargo).split(ix)
    return [(np.asarray(tr), np.asarray(va)) for tr,va in splits]


def split_digest(train_ix, valid_ix):
    return hashlib.sha256(np.asarray(train_ix, dtype='<i8').tobytes()+b'|'+np.asarray(valid_ix, dtype='<i8').tobytes()).hexdigest()


def _validated_groups(n, groups):
    if groups is None:
        raise ValueError("groups required for group validation")
    g = np.asarray(groups)
    if g.shape != (n,):
        raise ValueError("groups must be aligned with rows")
    return g
