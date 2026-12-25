"""Budgeted three-objective architecture search with optional topology surrogate.

Objectives (all minimized): holdout RMSE, measured fit+predict wall time,
Python allocation peak MiB (tracemalloc; *not* total native RSS/GPU memory).
No external test data is accessed by this module. Research prototype.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
import tracemalloc
from typing import Any, Literal

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import train_test_split, GroupShuffleSplit

from .runtime import RuntimeNode, derive_seed
from .specs import Base, Wrap, Spec, estimated_fits, node_count, depth, fingerprint
from .graph import GraphSpec, GraphModel, estimated_graph_fits
from .topology import encode_topology, TopologySearchConfig, propose_architectures


def _signature(spec):
    return spec.fingerprint() if isinstance(spec, GraphSpec) else fingerprint(spec)


def _geometry(spec, n_rows, n_cols):
    if not isinstance(spec, GraphSpec):
        return encode_topology(spec, n_samples=n_rows, n_features=n_cols)
    from .catalog import BASE_CATALOG
    counts = {"base": 0, "feature": 0, "mean": 0, "stack": 0, "attention": 0}
    edges = []
    kindbins = np.zeros(24)
    for node in spec.nodes:
        counts[node.op] += 1
        kind = node.kind or node.op
        idx = int.from_bytes(__import__('hashlib').blake2b(kind.encode(), digest_size=4).digest(), 'little') % len(kindbins)
        kindbins[idx] += 1
        edges.append(len(node.parents))
    # Fixed dimension regardless of graph node counts
    return np.array([np.log1p(n_rows), np.log1p(n_cols), len(spec.nodes),
                     sum(edges), max(edges, default=0), np.mean(edges),
                     len(set(n.kind for n in spec.nodes if n.op == 'base')),
                     *[counts[k] for k in counts], *kindbins], dtype=float)


def pareto_indices(metrics: list[dict], keys=("rmse", "seconds", "python_peak_mib")) -> list[int]:
    """Weak Pareto dominance with strict improvement in at least one axis."""
    if not metrics:
        return []
    data = np.array([[float(r[k]) for k in keys] for r in metrics])
    if not np.isfinite(data).all():
        raise ValueError("Pareto metrics must be finite")
    return [i for i in range(len(data)) if not any(
        np.all(data[j] <= data[i]) and np.any(data[j] < data[i])
        for j in range(len(data)) if j != i)]


def _knee(metrics, weights=(0.72, 0.20, 0.08)):
    """Select knee from nondominated points after min-max normalization."""
    ids = pareto_indices(metrics)
    values = np.asarray([[metrics[i][k] for k in ("rmse", "seconds", "python_peak_mib")] for i in ids])
    low, high = values.min(axis=0), values.max(axis=0)
    norm = (values - low) / np.maximum(high - low, 1e-9)
    # Stable tie break: smaller error, then less latency, then smaller index.
    i = min(range(len(ids)), key=lambda j: (float(norm[j] @ weights),
                                            float(values[j, 0]), float(values[j, 1]), ids[j]))
    return ids[i]


@dataclass(frozen=True)
class ParetoConfig:
    evaluations: int = 10
    warmup: int = 5
    holdout_fraction: float = .25
    split: Literal['random', 'time', 'group'] = 'random'
    random_state: int = 42
    exploration: float = .15
    max_surrogate_fraction: float = .25
    max_train_seconds: float = 180.
    max_estimated_fits: int = 150
    n_folds: int = 3
    weights: tuple[float, float, float] = (.72, .20, .08)

    def __post_init__(self):
        if not 2 <= self.warmup < self.evaluations:
            raise ValueError('Require 2 <= warmup < evaluations')
        if not 0.05 <= self.holdout_fraction < .5:
            raise ValueError('Invalid holdout fraction')
        if self.split not in ('random','time','group'):
            raise ValueError('Invalid split')
        if self.max_train_seconds <= 0 or self.max_estimated_fits < 1 or self.n_folds < 2:
            raise ValueError('Invalid limits')
        if not 0 <= self.max_surrogate_fraction <= 1 or self.exploration < 0:
            raise ValueError('Invalid predictor controls')
        if len(self.weights) != 3 or any(w < 0 for w in self.weights) or sum(self.weights) <= 0:
            raise ValueError('Invalid objective weights')


@dataclass
class ParetoOutcome:
    arm: str
    selected_spec: Any
    model: Any
    frontier: list[dict]
    history: list[dict]
    predictor_seconds: float
    elapsed_seconds: float
    final_refit_seconds: float
    n_failed: int

    def to_dict(self):
        return {'arm': self.arm, 'selected_spec': self.selected_spec.to_dict(),
                'frontier': self.frontier, 'history': self.history,
                'predictor_seconds': self.predictor_seconds,
                'elapsed_seconds': self.elapsed_seconds,
                'final_refit_seconds': self.final_refit_seconds,
                'n_failed': self.n_failed,
                'memory_note': 'python_peak_mib measures tracemalloc Python allocations, NOT total native RSS/GPU memory.'}


def _new_model(spec, seed, n_folds):
    return GraphModel(spec, random_state=seed, n_folds=n_folds) if isinstance(spec, GraphSpec) else RuntimeNode(spec, seed)


def _split_indices(n, cfg, groups):
    idx = np.arange(n)
    if cfg.split == 'time':
        pivot = int(np.floor(n * (1-cfg.holdout_fraction)))
        return idx[:pivot], idx[pivot:]
    if cfg.split == 'group':
        if groups is None:
            raise ValueError('group split needs group IDs')
        return next(GroupShuffleSplit(n_splits=1, test_size=cfg.holdout_fraction,
                                      random_state=cfg.random_state).split(idx, groups=groups))
    return train_test_split(idx, test_size=cfg.holdout_fraction,
                            random_state=cfg.random_state, shuffle=True)


def search_pareto(X, y, *, arm: Literal['random','surrogate'], config: ParetoConfig,
                  candidates: tuple | None = None, groups=None) -> ParetoOutcome:
    """Same frozen candidate list and warmup for paired random vs surrogate studies.

    This is a holdout-level prototype, not nested CV; the holdout is subject to
    adaptive-search overfitting. Final test evaluation must occur externally.
    """
    if arm not in ('random','surrogate'):
        raise ValueError('arm must be random or surrogate')
    X, y = np.asarray(X, float), np.asarray(y, float)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) < 40:
        raise ValueError('Need >=40 aligned rows of numeric features and targets')
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('All model inputs must be finite')
    if groups is not None and np.asarray(groups).shape != (len(y),):
        raise ValueError('Invalid group IDs')
    if candidates is None:
        search_cfg = TopologySearchConfig(pool_size=max(30,config.evaluations+5),
                evaluations=config.evaluations, warmup=config.warmup,
                random_state=config.random_state)
        candidates = propose_architectures(search_cfg)
    candidates = tuple(candidates)
    if len(candidates) < config.evaluations or len({_signature(x) for x in candidates}) != len(candidates):
        raise ValueError('Need a unique frozen candidate pool >= evaluation budget')
    if not all(isinstance(s, (Base, Wrap, GraphSpec)) for s in candidates):
        raise TypeError('Invalid candidate type')
    tr, va = _split_indices(len(y), config, groups)
    Xtr, Xt, yt, yv = X[tr], X[va], y[tr], y[va]
    geom = [_geometry(spec, len(tr), X.shape[1]) for spec in candidates]
    # Pad heterogeneous grammar encodings to a fixed width, type-indicator included.
    width = max(map(len, geom))
    geometry = np.zeros((len(geom), width+1))
    for i, row in enumerate(geom):
        geometry[i, :len(row)] = row
        geometry[i, -1] = int(isinstance(candidates[i], GraphSpec))
    rng = np.random.default_rng(derive_seed(config.random_state, 'pareto-permutation'))
    order = list(map(int, rng.permutation(len(candidates))))
    seen, history, good = set(), [], []
    pred_seconds = 0.
    tic = time.perf_counter()
    for step in range(config.evaluations):
        available = [i for i in order if i not in seen]
        if not available:
            break
        choice = available[0]
        if arm == 'surrogate' and step >= config.warmup and len(good) >= 4:
            elapsed = time.perf_counter()-tic
            # Abort predictor when it stops being computationally cheap relative to all search work.
            if pred_seconds <= config.max_surrogate_fraction * max(elapsed, 1e-9):
                t0 = time.perf_counter()
                idx = np.array([r['index'] for r in good], dtype=int)
                errs = np.array([r['rmse'] for r in good])
                costs = np.array([r['seconds'] for r in good])
                m = ExtraTreesRegressor(n_estimators=16, max_depth=5, random_state=derive_seed(config.random_state,'pareto-surrogate',step),n_jobs=1)
                m.fit(geometry[idx], errs)
                remaining = np.asarray(available)
                trees = np.array([t.predict(geometry[remaining]) for t in m.estimators_])
                mu, sd = trees.mean(axis=0), trees.std(axis=0)
                # Constrained cheap-cost proxy: fitted model on log of observed training duration.
                c = ExtraTreesRegressor(n_estimators=12, max_depth=4,
                                        random_state=derive_seed(config.random_state,'pareto-cost',step),n_jobs=1)
                c.fit(geometry[idx], np.log1p(costs))
                cost_hat = np.expm1(c.predict(geometry[remaining]))
                cost_scale = max(float(np.median(costs)), 1e-9)
                # Penalize predicted slow fits; allow uncertainty-based exploration.
                acquisition = mu - config.exploration * sd + 0.02 * np.median(errs) * cost_hat / cost_scale
                choice = int(remaining[np.argmin(acquisition + remaining*1e-12)])
                pred_seconds += time.perf_counter()-t0
        seen.add(choice)
        spec = candidates[choice]
        record = {'index': choice, 'fingerprint': _signature(spec), 'step': step}
        if (estimated_graph_fits(spec, config.n_folds) if isinstance(spec, GraphSpec) else estimated_fits(spec)) > config.max_estimated_fits:
            record.update({'status': 'skipped', 'reason': 'estimated_fits_limit'})
            history.append(record)
            continue
        try:
            # Refits use deterministic seeds per candidate independent of search arm/order.
            seed = derive_seed(config.random_state, 'pareto-model', _signature(spec))
            model = _new_model(spec, seed, config.n_folds)
            tracemalloc.start()
            tracemalloc.reset_peak()
            t0 = time.perf_counter()
            if isinstance(spec, GraphSpec):
                model.fit(Xtr, yt, groups=None if groups is None else np.asarray(groups)[tr])
            else:
                model.fit(Xtr, yt)
            pred = np.asarray(model.predict(Xt), float)
            seconds = time.perf_counter()-t0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            if pred.shape != yv.shape or not np.isfinite(pred).all():
                raise ValueError('Model output invalid')
            record.update({'status': 'ok', 'rmse': float(np.sqrt(np.mean((pred-yv)**2))),
                           'seconds': seconds, 'python_peak_mib': peak/2**20,
                           'kind': 'dag' if isinstance(spec, GraphSpec) else 'tree'})
            good.append(record)
        except Exception as exc:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            record.update({'status': 'failed', 'error': type(exc).__name__, 'reason': str(exc)[:220]})
        history.append(record)
        if time.perf_counter() - tic > config.max_train_seconds:
            break  # soft budget: individual fits aren't preemptible
    if not good:
        raise RuntimeError('No architecture completed successfully')
    front_ids = pareto_indices(good)
    frontier = [dict(good[i]) for i in front_ids]
    selected = good[_knee(good, config.weights)]
    chosen_spec = candidates[selected['index']]
    t0 = time.perf_counter()
    final = _new_model(chosen_spec, derive_seed(config.random_state,'pareto-final',_signature(chosen_spec)), config.n_folds)
    if isinstance(chosen_spec, GraphSpec):
        final.fit(X, y, groups=groups)
    else:
        final.fit(X, y)
    final_seconds = time.perf_counter()-t0
    return ParetoOutcome(arm, chosen_spec, final, frontier, history, pred_seconds,
                         time.perf_counter()-tic, final_seconds,
                         sum(r['status']=='failed' for r in history))
